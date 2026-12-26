"""
The verbs of a constant-pH simulation: ``step()`` is dynamics, ``titrate()`` is one sweep, and
``run()`` alternates them, a sweep whenever the step count reaches a multiple of
``titrationInterval``.
"""
import inspect
import io
import os
import pathlib
import warnings

import numpy as np
import pytest
import openmm as mm
from openmm import Platform, unit

from protonica.cphsimulation import CpHSimulation
from protonica.integrator import createCpHMDIntegrator
from protonica.moves import MoveSet
from protonica.ncmc import NCMCEngine
from protonica.tests.test_cphsimulation import _LINE, _as4_pieces
from protonica.titration import TitrationManager
from protonica.referenceenergies import ReferenceEnergies

REFERENCE = Platform.getPlatformByName("Reference")


def _simulation(titrationInterval=5, pH=7.0, seed=21, **settings):
    """The three-particle AS4 simulation (the site's two atoms and a water) with a short switch,
    single-site moves and a seed, positioned and given velocities."""
    system, top, site = _as4_pieces()
    settings.setdefault("referenceEnergies", ReferenceEnergies())
    sim = CpHSimulation(top, system, createCpHMDIntegrator(), [site], platform=REFERENCE,
                        moveSet=MoveSet(pairProbability=0.0), pH=pH, seed=seed,
                        engine=NCMCEngine(perturbationSteps=2, propagationSteps=2),
                        titrationInterval=titrationInterval, **settings)
    sim.setReferenceEnergy("AS4", 0.0)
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
                                          (True, TypeError), (None, TypeError), (-5.0, ValueError),
                                          (float("inf"), TypeError), (float("nan"), TypeError)])
def test_run_refuses_what_is_not_a_number_of_steps(steps, error):
    sim = _simulation()
    with pytest.raises(error, match="steps"):
        sim.run(steps)
    assert sim.currentStep == 0 and sim.titration.numAttempts == 0
    sim.run(np.int64(5))                                   # any whole number is taken
    assert sim.currentStep == 5
    # The steps are refused before the pH is asked for: what is wrong with the call comes first.
    with pytest.raises(error, match="steps"):
        _simulation(pH=None).run(steps)


def test_a_whole_number_written_as_a_float_is_a_number_of_steps():
    # run(1e6) is what one writes, and OpenMM's step() takes it: so do run() and the intervals.
    sim = _simulation(titrationInterval=5.0)
    assert sim.titrationInterval == 5 and type(sim.titrationInterval) is int
    sweeps = _sweepSteps(sim)
    sim.run(1e1)
    sim.run(np.float64(5.0))
    assert sweeps == [5, 10, 15] and sim.currentStep == 15 and type(sim.currentStep) is int
    sim.titrationInterval = 3e0
    assert sim.titrationInterval == 3 and type(sim.titrationInterval) is int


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
    # ... and so does one that loads the state file, which holds the step count too.
    third = _simulation(titrationInterval=5, seed=23)
    third.loadState(str(state))
    assert (third.currentStep, third.protonation.getStateVector(), _positions(third)) == final

    # With an interval they are also written on the way, after a sweep, whenever that much time
    # has passed since the last writing, and once more at the end if a block ran since.
    del written[:]
    sim.runForClockTime(6.5 * unit.second, checkpointFile=str(checkpoint), checkpointInterval=2 * unit.second)
    assert written == [25, 35, 45, 50] and sim.currentStep == 50
    # The run that ends as an interval is up writes its files once, not twice.
    del written[:]
    sim.runForClockTime(4 * unit.second, checkpointFile=str(checkpoint), checkpointInterval=2 * unit.second)
    assert written == [60, 70] and sim.currentStep == 70
    # The next writing counts from the one before it and not from when that was due: 1.5 seconds are
    # over at the second reading, and again two readings later.
    del written[:]
    sim.runForClockTime(6.5 * unit.second, checkpointFile=str(checkpoint), checkpointInterval=1.5 * unit.second)
    assert written == [80, 90, 100, 105] and sim.currentStep == 105
    # No file named, none written; no time, none written either.
    del written[:]
    sim.runForClockTime(1.5 * unit.second, checkpointInterval=1 * unit.second)
    sim.runForClockTime(0, checkpointFile=str(checkpoint))
    assert written == [] and sim.currentStep == 115
    # A bare interval is in hours, as the time is.
    sim.runForClockTime(6.5 * unit.second, checkpointFile=str(checkpoint), checkpointInterval=2 / 3600)
    assert written == [125, 135, 145, 150] and sim.currentStep == 150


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
                        moveSet=MoveSet(pairProbability=0.0), referenceEnergies=ReferenceEnergies())
    assert sim.titrationInterval == 500
    assert _simulation(titrationInterval=np.int64(250)).titrationInterval == 250


@pytest.mark.parametrize("interval, error", [(0, ValueError), (-5, ValueError), (2.5, TypeError),
                                             (float("inf"), TypeError), ("500", TypeError),
                                             (True, TypeError), (None, TypeError)])
def test_an_interval_that_is_no_number_of_steps_is_refused_before_the_system_is_touched(interval, error):
    system, top, site = _as4_pieces()
    untouched = mm.XmlSerializer.serialize(system)
    # A number below one is told what to call for sweeps with no dynamics between them.
    with pytest.raises(error, match="titrationInterval has to be"
                       + (r".*call titrate\(\)" if error is ValueError else "")):
        CpHSimulation(top, system, createCpHMDIntegrator(), [site], platform=REFERENCE,
                      moveSet=MoveSet(pairProbability=0.0), titrationInterval=interval)
    assert mm.XmlSerializer.serialize(system) == untouched
    # Assigned, it is checked the same way, and what stood stays.
    sim = _simulation(titrationInterval=5)
    with pytest.raises(error, match="titrationInterval has to be"):
        sim.titrationInterval = interval
    assert sim.titrationInterval == 5


def test_an_interval_of_one_step_is_a_sweep_after_every_step():
    sim = _simulation(titrationInterval=1)
    sweeps = _sweepSteps(sim)
    sim.run(3)
    assert sweeps == [1, 2, 3]


@pytest.mark.parametrize("name", ["titrationinterval", "titration_interval", "TitrationInterval",
                                  "TITRATION_INTERVAL"])
def test_an_interval_assigned_under_a_misspelt_name_is_refused(name):
    # Assigned under another spelling it would be an attribute nobody reads, and the run would go
    # on at the old interval without a word.
    sim = _simulation(titrationInterval=5)
    with pytest.raises(AttributeError, match=f"simulation.titrationInterval, not as simulation.{name}"):
        setattr(sim, name, 7)
    assert sim.titrationInterval == 5 and not hasattr(sim, name)
    sim._titrationInterval_of_my_own = 7                   # a private name is the caller's business
    sim._titration_interval = 7                            # also one that is the interval's but for its case
    assert sim.titrationInterval == 5

    class Mine(CpHSimulation):                             # and so is a name that a subclass has made its own
        titration_interval = None
        PH = None

    sim.__class__ = Mine
    sim.titration_interval, sim.PH = 9, 3.0
    assert (sim.titration_interval, sim.PH, sim.titrationInterval, sim.pH) == (9, 3.0, 5, 7.0)
    with pytest.raises(AttributeError, match="not as simulation.Titration_Interval"):
        sim.Titration_Interval = 9


# ---------------------------------------------------------------------------
# What every verb that titrates does first: the Context is given the simulation's states
# ---------------------------------------------------------------------------

_VERBS = {"titrate": lambda sim: sim.titrate(), "run": lambda sim: sim.run(5),
          "runForClockTime": lambda sim: sim.runForClockTime(0.5 * unit.second)}


def _firstSight(sim):
    """Note, from now on, the states the Context holds whenever a reporter is asked for its next
    report (the first time is before the first step) and whenever a sweep starts."""
    seen = []

    class Asking:
        def describeNextReport(self, simulation):
            seen.append(("asked", simulation.currentStep, simulation.protonation.getContextStateVector()))
            return (1000, False, False, False, False, None)

        def report(self, simulation, state):
            pass

    sim.reporters.append(Asking())
    sweep = sim.titration.runNCMCStage

    def sweeping(*args, **kwargs):
        seen.append(("sweep", sim.currentStep, sim.protonation.getContextStateVector()))
        return sweep(*args, **kwargs)

    sim.titration.runNCMCStage = sweeping
    return seen


@pytest.mark.parametrize("verb", ["titrate", "run", "runForClockTime"])
def test_a_state_set_by_hand_reaches_the_context_before_anything_runs(verb, monkeypatch):
    _tickingClock(monkeypatch)
    sim = _simulation(titrationInterval=5)
    sim.titrationSites[0].currentState = 1                 # the bookkeeping alone: the Context holds 0
    assert sim.protonation.getContextStateVector() == [0]
    seen = _firstSight(sim)
    with warnings.catch_warnings():
        warnings.simplefilter("error")                     # the simulation's own edit: nothing to warn of
        _VERBS[verb](sim)
    # The first step, and for titrate() the sweep, already find the state that was set.
    assert seen[0] == ("sweep" if verb == "titrate" else "asked", 0, [1])


@pytest.mark.parametrize("verb", ["titrate", "run", "runForClockTime"])
def test_states_put_into_the_context_by_another_hand_are_overwritten_with_a_warning(verb, monkeypatch):
    _tickingClock(monkeypatch)
    sim = _simulation(titrationInterval=5)
    sim.protonation.setStateVector([1])
    other = sim.context.getState(getPositions=True, getVelocities=True, getParameters=True)
    sim.protonation.setStateVector([0])
    sim.context.setState(other)                            # straight into the Context
    assert sim.protonation.getStatesSetOutside() == [1] and sim.protonation.getStateVector() == [0]
    seen = _firstSight(sim)
    with pytest.warns(UserWarning, match="did not put there") as caught:
        _VERBS[verb](sim)
    told = [warning for warning in caught if "did not put there" in str(warning.message)]
    # Once, by the verb that was called, at the line that called it.
    assert len(told) == 1 and f" {verb} continues from the simulation's own states, [0]" in str(told[0].message)
    assert told[0].filename == __file__ and told[0].lineno == _VERBS[verb].__code__.co_firstlineno
    assert seen[0][1:] == (0, [0])                         # the simulation's own states, before anything ran
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _VERBS[verb](sim)                                  # the two agree again: silent


# ---------------------------------------------------------------------------
# runForClockTime(): the clock and the files
# ---------------------------------------------------------------------------

def test_run_for_clock_time_reads_the_clock_after_a_sweep_and_not_before_it(monkeypatch):
    from protonica import cphsimulation
    sim = _simulation(titrationInterval=5)
    sweeps = _sweepSteps(sim)
    made = []                                              # the sweeps made at every reading of the clock

    def clock():
        made.append(len(sweeps))
        return float(len(made) - 1)

    monkeypatch.setattr(cphsimulation, "_monotonic", clock)
    sim.runForClockTime(2.5 * unit.second)
    # Once before the first block, then once a block with its sweep made: the time a sweep takes
    # counts for the block it ends, and a run stops after the sweep that went past the time.
    assert made == [0, 1, 2, 3]


def test_run_for_clock_time_takes_a_path_and_an_open_file(monkeypatch, tmp_path):
    _tickingClock(monkeypatch)
    sim = _simulation(titrationInterval=5)
    checkpoint, state = tmp_path / "run.chk", tmp_path / "run.xml"
    assert isinstance(checkpoint, pathlib.Path)            # which saveCheckpoint() itself does not take
    sim.runForClockTime(1.5 * unit.second, checkpoint, state)
    assert sim.currentStep == 10 and checkpoint.stat().st_size > 0 and 'stepCount="10"' in state.read_text()
    with open(tmp_path / "open.chk", "wb") as binary, open(tmp_path / "open.xml", "w") as text:
        sim.runForClockTime(0.5 * unit.second, binary, text)
    assert (tmp_path / "open.chk").stat().st_size > 0 and 'stepCount="15"' in (tmp_path / "open.xml").read_text()


@pytest.mark.parametrize("which, file", [("checkpointFile", io.BytesIO()), ("stateFile", io.StringIO())])
def test_an_open_file_is_not_taken_for_several_writings(monkeypatch, which, file):
    # They would stand one behind the other in it, and what is loaded from it is the first.
    _tickingClock(monkeypatch)
    sim = _simulation(titrationInterval=5)
    with pytest.raises(ValueError, match=f"checkpointInterval= needs {which} by its name, not as an open file"):
        sim.runForClockTime(1.5 * unit.second, **{which: file}, checkpointInterval=0.5 * unit.second)
    assert sim.currentStep == 0 and file.tell() == 0


@pytest.mark.parametrize("which", ["checkpointFile", "stateFile"])
def test_run_for_clock_time_refuses_a_file_it_could_not_write_before_it_runs(monkeypatch, tmp_path, which):
    # OpenMM meets such a file at the first writing, which here is the end of the run: the time the
    # job was given would be spent and nothing left to continue from.
    _tickingClock(monkeypatch)
    sim = _simulation(titrationInterval=5)
    with pytest.raises(FileNotFoundError, match=f"{which} is .*no_such_directory.* does not exist"):
        sim.runForClockTime(1.5 * unit.second, **{which: tmp_path / "no_such_directory" / "run.out"})
    with pytest.raises(TypeError, match=f"{which} has to be a file name or an open file, not 3"):
        sim.runForClockTime(1.5 * unit.second, **{which: 3})
    locked = tmp_path / "locked"
    locked.mkdir()
    locked.chmod(0o500)
    try:
        if not os.access(locked, os.W_OK):                 # the superuser writes anywhere
            with pytest.raises(PermissionError, match=f"{which} is .*locked.* cannot be written to"):
                sim.runForClockTime(1.5 * unit.second, **{which: str(locked / "run.out")})
    finally:
        locked.chmod(0o700)
    assert sim.currentStep == 0 and sim.titration.numAttempts == 0
    # With no time to run for nothing is written, but what was named is looked at all the same.
    with pytest.raises(FileNotFoundError, match=which):
        sim.runForClockTime(0, **{which: str(tmp_path / "no_such_directory" / "run.out")})


def test_run_for_clock_time_refuses_an_open_file_that_could_not_take_what_is_saved(monkeypatch, tmp_path):
    # saveCheckpoint() writes bytes and saveState() text. A file that is closed, opened for reading
    # or of the other kind has write() all the same, and would be found out at the end of the run.
    import io
    _tickingClock(monkeypatch)
    sim = _simulation(titrationInterval=5)
    (tmp_path / "there").write_bytes(b"")
    closed = {"checkpointFile": open(tmp_path / "closed.chk", "wb"), "stateFile": open(tmp_path / "closed.xml", "w")}
    for handle in closed.values():
        handle.close()
    with open(tmp_path / "there", "rb") as readBytes, open(tmp_path / "there") as readText, \
            open(tmp_path / "text.out", "w") as text, open(tmp_path / "bytes.out", "wb") as binary:
        cases = [("checkpointFile", readBytes, ValueError, "checkpointFile cannot be written to"),
                 ("checkpointFile", closed["checkpointFile"], ValueError, "checkpointFile cannot be written to"),
                 ("checkpointFile", text, TypeError, "checkpointFile has to be a file that takes bytes"),
                 ("checkpointFile", io.StringIO(), TypeError, "checkpointFile has to be a file that takes bytes"),
                 ("stateFile", readText, ValueError, "stateFile cannot be written to"),
                 ("stateFile", closed["stateFile"], ValueError, "stateFile cannot be written to"),
                 ("stateFile", binary, TypeError, "stateFile has to be a file that takes text"),
                 ("stateFile", io.BytesIO(), TypeError, "stateFile has to be a file that takes text")]
        for which, handle, error, message in cases:
            with pytest.raises(error, match=message):
                sim.runForClockTime(1.5 * unit.second, **{which: handle})
        # One file object for both is one of the two kinds, and refused for the other.
        with pytest.raises(TypeError, match="stateFile has to be a file that takes text"):
            sim.runForClockTime(1.5 * unit.second, binary, binary)
        # A file that fails as it is written to, where others say that they cannot be.
        class Broken:
            def write(self, data):
                raise OSError(5, "Input/output error")

        for which in ("checkpointFile", "stateFile"):
            with pytest.raises(ValueError, match=f"{which} cannot be written to .*Input/output error"):
                sim.runForClockTime(1.5 * unit.second, **{which: Broken()})
    assert sim.currentStep == 0 and sim.titration.numAttempts == 0
    assert (tmp_path / "text.out").read_text() == "" and (tmp_path / "bytes.out").read_bytes() == b""
    # What is asked of a file is to write nothing: one that can take the data is left as it was.
    binary, text = io.BytesIO(b"kept"), io.StringIO("kept")
    binary.seek(4), text.seek(4)
    sim.runForClockTime(1.5 * unit.second, binary, text)
    assert binary.getvalue().startswith(b"kept") and len(binary.getvalue()) > 4
    assert text.getvalue().startswith("kept<?xml") and 'stepCount="10"' in text.getvalue()


def test_run_for_clock_time_refuses_a_name_that_is_no_file_and_one_file_for_both(monkeypatch, tmp_path):
    _tickingClock(monkeypatch)
    sim = _simulation(titrationInterval=5)
    (tmp_path / "folder").mkdir()
    for which in ("checkpointFile", "stateFile"):
        with pytest.raises(IsADirectoryError, match=f"{which} is .*folder', which is a directory"):
            sim.runForClockTime(1.5 * unit.second, **{which: tmp_path / "folder"})
        for nameless in ("", str(tmp_path / "folder") + os.sep):
            with pytest.raises(ValueError, match=f"{which} is .*, which names no file"):
                sim.runForClockTime(1.5 * unit.second, **{which: nameless})
    # The state is written after the checkpoint, and would replace it.
    for other in (tmp_path / "run.out", tmp_path / "folder" / ".." / "run.out"):
        with pytest.raises(ValueError, match="checkpointFile and stateFile are the same file"):
            sim.runForClockTime(1.5 * unit.second, tmp_path / "run.out", other)
    assert sim.currentStep == 0 and sorted(path.name for path in tmp_path.iterdir()) == ["folder"]
    # A bare name is a file in the working directory.
    monkeypatch.chdir(tmp_path)
    sim.runForClockTime(1.5 * unit.second, "bare.chk", "bare.xml")
    assert (tmp_path / "bare.chk").stat().st_size > 0 and 'stepCount="10"' in (tmp_path / "bare.xml").read_text()


def test_run_for_clock_time_tells_one_place_to_save_to_from_two(monkeypatch, tmp_path):
    # A named file is written under a temporary name and renamed into place. That replaces the
    # entry of its directory, a symbolic link included, and not the file that was there.
    _tickingClock(monkeypatch)
    sim = _simulation(titrationInterval=5)
    folder = tmp_path / "folder"
    folder.mkdir()
    (tmp_path / "linked").symlink_to(folder, target_is_directory=True)
    # One entry, reached through a link to its directory.
    with pytest.raises(ValueError, match="checkpointFile and stateFile are the same file, "):
        sim.runForClockTime(1.5 * unit.second, folder / "run.out", tmp_path / "linked" / "run.out")
    # A name and that file opened, either way round, and two open files on one file: the renaming
    # would leave the open file without a name, and two writers on one file garble it.
    with open(folder / "held.out", "wb") as binary, open(folder / "held.out", "w") as text:
        for files in ((binary, folder / "held.out"), (folder / "held.out", text), (binary, text)):
            with pytest.raises(ValueError, match="are the same file .*what is saved to one would be lost"):
                sim.runForClockTime(1.5 * unit.second, *files)
    assert sim.currentStep == 0 and sorted(p.name for p in folder.iterdir()) == ["held.out"]

    # Two links to one file are two places: each is replaced by what is saved to it.
    target = folder / "target"
    target.write_text("kept")
    first, second = folder / "first", folder / "second"
    first.symlink_to(target)
    second.symlink_to(target)
    sim.runForClockTime(1.5 * unit.second, first, second)
    assert not first.is_symlink() and first.stat().st_size > 0
    assert not second.is_symlink() and 'stepCount="10"' in second.read_text()
    assert target.read_text() == "kept"
    # So are a name and a link to it ...
    third = folder / "third"
    third.symlink_to(first)
    sim.runForClockTime(1.5 * unit.second, first, third)
    assert first.stat().st_size > 0 and not third.is_symlink() and 'stepCount="20"' in third.read_text()
    # ... and an open file with a name that is a link to it.
    held, link = folder / "open.xml", folder / "link"
    with open(held, "w") as text:
        link.symlink_to(held)
        sim.runForClockTime(1.5 * unit.second, link, text)
    assert not link.is_symlink() and link.stat().st_size > 0 and 'stepCount="30"' in held.read_text()
    # What has no file behind it is a place of its own.
    import io
    with open(folder / "beside.chk", "wb") as binary:
        sim.runForClockTime(1.5 * unit.second, binary, io.StringIO())

    # An open file is the file it is open on, whatever name it was opened by: through a link, or
    # by a name that the file has since lost.
    real, alias = folder / "real.out", folder / "alias.out"
    alias.symlink_to(real)
    with open(alias, "wb") as binary:
        with pytest.raises(ValueError, match="are the same file .*what is saved to one would be lost"):
            sim.runForClockTime(1.5 * unit.second, binary, real)
    with open(folder / "first.name", "w") as text:
        os.rename(folder / "first.name", folder / "second.name")
        with pytest.raises(ValueError, match="are the same file .*what is saved to one would be lost"):
            sim.runForClockTime(1.5 * unit.second, folder / "second.name", text)

    # What can be written to and is no file at all, without so much as fileno(), is a place too.
    class Sink:
        def __init__(self):
            self.written = []

        def write(self, data):
            self.written.append(data)

    sinks = Sink(), Sink()
    sim.runForClockTime(1.5 * unit.second, sinks[0], folder / "beside.sink")
    sim.runForClockTime(1.5 * unit.second, folder / "beside.sink", sinks[1])
    sim.runForClockTime(1.5 * unit.second, *sinks)
    assert [len(sink.written) for sink in sinks] == [4, 4]         # the question, and what was saved
    assert sinks[0].written[0] == b"" and len(sinks[0].written[3]) > 0 and "<?xml" in sinks[1].written[3]

    # '..' behind a link to a directory is the directory above what the link points to, and not
    # the one the link is in: read as the operating system reads it, these two are one place ...
    deep = tmp_path / "deep" / "inner"
    deep.mkdir(parents=True)
    (tmp_path / "into").symlink_to(deep, target_is_directory=True)
    through = str(tmp_path / "into") + os.sep + os.pardir + os.sep + "run.out"
    with pytest.raises(ValueError, match="checkpointFile and stateFile are the same file, "):
        sim.runForClockTime(1.5 * unit.second, through, tmp_path / "deep" / "run.out")
    # ... and these two are two.
    before = sim.currentStep
    sim.runForClockTime(1.5 * unit.second, through, tmp_path / "run.out")
    assert (tmp_path / "deep" / "run.out").stat().st_size > 0
    assert f'stepCount="{before + 10}"' in (tmp_path / "run.out").read_text()
    # A directory that is there only when read so is found, and one that is not is not.
    (tmp_path / "deep" / "side").mkdir()
    sim.runForClockTime(1.5 * unit.second, str(tmp_path / "into") + "/../side/run.chk")
    assert (tmp_path / "deep" / "side" / "run.chk").stat().st_size > 0
    (tmp_path / "beside").mkdir()                          # beside the link, not beside what it points to
    with pytest.raises(FileNotFoundError, match="deep.beside' does not exist"):
        sim.runForClockTime(1.5 * unit.second, str(tmp_path / "into") + "/../beside/run.chk")


def test_run_for_clock_time_asks_the_file_system_what_a_name_cannot_tell(monkeypatch, tmp_path):
    # The file is written under a temporary name beside it, '<file>.0.tmp', and renamed. Whether
    # that can be done is asked by doing it, before the run and not after.
    import errno
    _tickingClock(monkeypatch)
    sim = _simulation(titrationInterval=5)
    for which in ("checkpointFile", "stateFile"):
        # A name that the file system takes, and not with '.0.tmp' behind it.
        with pytest.raises(OSError, match=f"{which} is .*which cannot be written beside") as refused:
            sim.runForClockTime(1.5 * unit.second, **{which: tmp_path / ("n" * 252)})
        assert refused.value.errno == errno.ENAMETOOLONG
        with pytest.raises(ValueError, match=f"{which} is .*which names no file .*null"):
            sim.runForClockTime(1.5 * unit.second, **{which: str(tmp_path / "nul\0name")})
        with pytest.raises(ValueError, match=f"{which} is .*which names no file .*null"):
            sim.runForClockTime(1.5 * unit.second, **{which: str(tmp_path / "nul\0folder" / "name")})
        # A directory that may be written to and not entered.
        closed = tmp_path / f"closed_{which}"
        closed.mkdir()
        closed.chmod(0o200)
        try:
            if not os.access(closed, os.X_OK):             # the superuser enters anywhere
                with pytest.raises(PermissionError, match=f"{which} is .*closed.* cannot be written to"):
                    sim.runForClockTime(1.5 * unit.second, **{which: str(closed / "run.out")})
        finally:
            closed.chmod(0o700)
    assert sim.currentStep == 0 and sim.titration.numAttempts == 0
    # Nothing is left of the asking, and a temporary file that an earlier run left is in nobody's way.
    assert sorted(p.name for p in tmp_path.iterdir()) == ["closed_checkpointFile", "closed_stateFile"]
    (tmp_path / "run.chk.0.tmp").write_bytes(b"left over")
    remove, removed = os.remove, []

    def watched(name, **options):
        removed.append(name)
        return remove(name, **options)

    with monkeypatch.context() as patched:
        patched.setattr(os, "remove", watched)
        patched.chdir(tmp_path / "closed_stateFile")       # anywhere but where the file is to be
        sim.runForClockTime(1.5 * unit.second, tmp_path / "run.chk")
    # It was asked under the next name that was free, and beside the file, not where the process is.
    assert removed[:1] == [str(tmp_path / "run.chk.1.tmp")]
    assert sorted(p.name for p in tmp_path.iterdir() if p.name.startswith("run")) == ["run.chk", "run.chk.0.tmp"]
    assert (tmp_path / "run.chk").stat().st_size > 0 and (tmp_path / "run.chk.0.tmp").read_bytes() == b"left over"


def test_run_for_clock_time_leaves_nothing_of_a_question_that_was_interrupted(monkeypatch, tmp_path):
    # The file system is asked by making a file beside the one to save to and removing it again.
    # An interrupt between the two would leave it, at every run that is stopped in that instant.
    _tickingClock(monkeypatch)
    sim = _simulation(titrationInterval=5)
    remove, asked = os.remove, []

    def interrupted_once(name, **options):
        asked.append(name)
        if len(asked) == 1:
            raise KeyboardInterrupt
        return remove(name, **options)

    with monkeypatch.context() as patched:
        patched.setattr(os, "remove", interrupted_once)
        with pytest.raises(KeyboardInterrupt):
            sim.runForClockTime(1.5 * unit.second, tmp_path / "run.chk")
    assert asked == [str(tmp_path / "run.chk.0.tmp")] * 2 and list(tmp_path.iterdir()) == []

    # ... and so would one that comes when the file has just been made, before a word is said of it.
    from protonica import cphsimulation
    made = []

    def made_and_interrupted(name, mode="r", *args, **kwargs):
        handle = open(name, mode, *args, **kwargs)
        if "x" in mode:
            made.append(name)
            handle.close()
            raise KeyboardInterrupt
        return handle

    with monkeypatch.context() as patched:
        patched.setattr(cphsimulation, "open", made_and_interrupted, raising=False)
        with pytest.raises(KeyboardInterrupt):
            sim.runForClockTime(1.5 * unit.second, tmp_path / "run.chk")
    assert made == [str(tmp_path / "run.chk.0.tmp")] and list(tmp_path.iterdir()) == []

    # A temporary file that another made in the same instant is not this call's to remove: it is
    # found by the opening and not by the look before it, and the call goes on to the next name.
    (tmp_path / "run.chk.0.tmp").write_bytes(b"another's")
    lexists, looked = os.path.lexists, []

    def unseen(name):
        looked.append(name)
        return False if str(name).endswith(".0.tmp") else lexists(name)

    with monkeypatch.context() as patched:
        patched.setattr(os.path, "lexists", unseen)
        sim.runForClockTime(1.5 * unit.second, tmp_path / "run.chk")
    assert looked[:2] == [str(tmp_path / "run.chk.0.tmp"), str(tmp_path / "run.chk.1.tmp")]
    assert (tmp_path / "run.chk.0.tmp").read_bytes() == b"another's" and (tmp_path / "run.chk").stat().st_size > 0

    # Nor is one that stands under the next name, when the interrupt comes while it is looked at:
    # a name is this call's from the look that found it free, and not before.
    (tmp_path / "run.chk.1.tmp").write_bytes(b"another's too")

    def unseen_and_interrupted(name):
        looked.append(name)
        if str(name).endswith(".1.tmp"):
            raise KeyboardInterrupt
        return False

    del looked[:]
    with monkeypatch.context() as patched:
        patched.setattr(os.path, "lexists", unseen_and_interrupted)
        with pytest.raises(KeyboardInterrupt):
            sim.runForClockTime(1.5 * unit.second, tmp_path / "run.chk")
    assert len(looked) == 2 and (tmp_path / "run.chk.0.tmp").read_bytes() == b"another's"
    assert (tmp_path / "run.chk.1.tmp").read_bytes() == b"another's too"


# ---------------------------------------------------------------------------
# What the verbs replaced
# ---------------------------------------------------------------------------

def test_the_old_driver_and_its_log_are_gone():
    # A clean break before the first release: no aliases. A simulation is driven by step(),
    # titrate(), run() and runForClockTime(), and its states are written by a reporter.
    sim = _simulation()
    for name in ("runCpHMD", "openProtonationLog", "recordProtonationState", "closeProtonationLog",
                 "protonationLog", "__enter__", "__exit__"):
        assert not hasattr(sim, name) and not hasattr(CpHSimulation, name), name
    assert list(inspect.signature(TitrationManager.runNCMCStage).parameters) == ["self"]
    with pytest.raises(TypeError, match="unexpected keyword argument 'record'"):
        sim.titration.runNCMCStage(record=False)
    with pytest.raises(TypeError):
        with sim:                                          # it was a context manager, to close that log
            pass

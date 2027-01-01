"""
The verbs of a constant-pH simulation.

``step()`` runs dynamics and ``titrate()`` makes one sweep. ``run()`` alternates them, with a sweep
whenever the step count reaches a multiple of ``titrationInterval``.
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
    """Return the three-particle AS4 simulation: the two atoms of the site and a water.

    It has a short switch, single-site moves and a seed, and positions and velocities are set."""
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
    """Record the step count of every sweep that ``sim`` makes from now on."""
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

def test_run_sweeps_at_multiples_of_interval_only():
    sim = _simulation(titrationInterval=5)
    sweeps = _sweepSteps(sim)
    sim.run(15)
    assert sweeps == [5, 10, 15] and sim.currentStep == 15
    # A second call keeps the same intervals, without a second sweep at step 15.
    sim.run(10)
    assert sweeps == [5, 10, 15, 20, 25] and sim.currentStep == 25


def test_sweeps_follow_step_count_not_run_calls():
    sim = _simulation(titrationInterval=5)
    sweeps = _sweepSteps(sim)
    sim.run(12)                                   # stops between two multiples
    assert sweeps == [5, 10] and sim.currentStep == 12
    sim.run(4)                                    # passes 15 on the way to 16
    assert sweeps == [5, 10, 15] and sim.currentStep == 16
    sim.step(3)                                   # only dynamics, so no sweep at any step
    assert sweeps == [5, 10, 15] and sim.currentStep == 19
    sim.run(1)                                    # ends on a multiple, so the sweep at step 20 is made
    assert sweeps == [5, 10, 15, 20]
    sim.run(0)
    assert sweeps == [5, 10, 15, 20] and sim.currentStep == 20
    # Another interval, counted from the current step.
    sim.titrationInterval = 3
    sim.run(5)
    assert sweeps == [5, 10, 15, 20, 21, 24] and sim.currentStep == 25


def test_run_matches_explicit_step_and_titrate_loop():
    # With an interval of b, run(a * b) equals step(b) and titrate() repeated a times. The dynamics
    # and the sweeps are the same and in the same order. One simulation is built and run before the
    # next one is built. On the Reference platform a new Context seeds the one generator that all
    # Contexts share.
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

    # One call gives the same result as six.
    once = _simulation(titrationInterval=5)
    once.run(30)
    assert (_positions(once), once.currentStep, once.titration.numAttempts, once.titration.numSwitches) == result_loop


def test_reporters_write_before_sweep_of_same_step():
    class Recorder:
        """Record the step and the states at every step where a report is due."""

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
    # The record of a step contains the states that the dynamics up to that step ran in. These are
    # the states left by the sweep of the previous step, or for the first record the starting
    # states.
    assert [step for step, _ in recorder.seen] == list(range(5, 65, 5))
    assert [state for _, state in recorder.seen] == [0] + after[:-1]
    assert len(set(after)) == 2                            # the site did change its state during the run


@pytest.mark.parametrize("steps, error", [(-1, ValueError), (2.5, TypeError), ("10", TypeError),
                                          (True, TypeError), (None, TypeError), (-5.0, ValueError),
                                          (float("inf"), TypeError), (float("nan"), TypeError)])
def test_run_refuses_invalid_step_count(steps, error):
    sim = _simulation()
    with pytest.raises(error, match="steps"):
        sim.run(steps)
    assert sim.currentStep == 0 and sim.titration.numAttempts == 0
    sim.run(np.int64(5))                                   # any integer is accepted
    assert sim.currentStep == 5
    # The steps are checked before the pH, so that the error of the call itself is reported first.
    with pytest.raises(error, match="steps"):
        _simulation(pH=None).run(steps)


def test_integral_float_is_accepted_as_step_count():
    # Users write run(1e6), and the step() of OpenMM accepts it. run() and the intervals accept it
    # too.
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

def test_titrate_is_one_sweep_without_advancing_time():
    sim = _simulation()
    sim.step(7)
    sweeps = _sweepSteps(sim)
    time = sim.context.getState().getTime()
    assert sim.titrate() is None
    assert sweeps == [7] and sim.currentStep == 7 and sim.context.getState().getTime() == time
    # Sweeps without dynamics between them. A single site with two states makes at most one attempt
    # in each.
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
def test_titrating_methods_require_ph(verb, monkeypatch):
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
    """Replace the clock of runForClockTime() by one that advances ``tick`` seconds at every
    reading.

    The readings are 0, 1, 2, ... ticks, so a run of a given duration takes a given number of
    readings."""
    from protonica import cphsimulation
    readings = []

    def clock():
        readings.append(tick * len(readings))
        return readings[-1]

    monkeypatch.setattr(cphsimulation, "_monotonic", clock)
    return readings


def test_run_for_clock_time_runs_whole_blocks_until_time_is_up(monkeypatch):
    readings = _tickingClock(monkeypatch)
    sim = _simulation(titrationInterval=5)
    sweeps = _sweepSteps(sim)
    # The clock is read once before the first block and once after every sweep. With one second
    # between readings, 3.5 seconds have passed at the fourth reading after the start.
    sim.runForClockTime(3.5 * unit.second)
    assert sweeps == [5, 10, 15, 20] and sim.currentStep == 20
    assert readings == [0.0, 1.0, 2.0, 3.0, 4.0]
    # A bare number is in hours, as in OpenMM. The intervals are counted from the current step.
    sim.runForClockTime(1.5 / 3600)
    assert sweeps == [5, 10, 15, 20, 25, 30] and sim.currentStep == 30
    # From a step between two multiples the run first goes to the next multiple, and it ends on one.
    sim.step(2)
    sim.runForClockTime(0.5 * unit.second)
    assert sweeps[-1] == 35 and sim.currentStep == 35
    # With zero time, nothing runs.
    sim.runForClockTime(0)
    sim.runForClockTime(0 * unit.minute)
    assert sweeps[-1] == 35 and sim.currentStep == 35


def test_run_for_clock_time_matches_run(monkeypatch):
    # The dynamics and sweeps are the same as with run() over the same number of steps. One
    # simulation is built and run before the next one is built (see above).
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


def test_run_for_clock_time_writes_restartable_files(monkeypatch, tmp_path):
    _tickingClock(monkeypatch)
    checkpoint, state = tmp_path / "run.chk", tmp_path / "run.xml"
    sim = _simulation(titrationInterval=5)
    written = []
    save = sim.saveCheckpoint
    sim.saveCheckpoint = lambda file: (written.append(sim.currentStep), save(file))[1]
    # Without an interval the files are written once, when the run ends after its last sweep.
    sim.runForClockTime(2.5 * unit.second, str(checkpoint), str(state))
    assert written == [15] and checkpoint.exists() and state.exists()
    final = (sim.currentStep, sim.protonation.getStateVector(), _positions(sim))

    # A new simulation loads the checkpoint with the step count, the states and the positions.
    other = _simulation(titrationInterval=5, seed=22)
    other.loadCheckpoint(str(checkpoint))
    assert (other.currentStep, other.protonation.getStateVector(), _positions(other)) == final
    sweeps = _sweepSteps(other)
    other.run(10)
    assert sweeps == [20, 25]                              # the same intervals as the earlier run
    # The same holds for loading the state file, which also contains the step count.
    third = _simulation(titrationInterval=5, seed=23)
    third.loadState(str(state))
    assert (third.currentStep, third.protonation.getStateVector(), _positions(third)) == final

    # With an interval the files are also written during the run. This happens after a sweep, once
    # that much time has passed since the last writing. They are written once more at the end if a
    # block ran since then.
    del written[:]
    sim.runForClockTime(6.5 * unit.second, checkpointFile=str(checkpoint), checkpointInterval=2 * unit.second)
    assert written == [25, 35, 45, 50] and sim.currentStep == 50
    # If the run ends just as an interval is over, the files are written only once.
    del written[:]
    sim.runForClockTime(4 * unit.second, checkpointFile=str(checkpoint), checkpointInterval=2 * unit.second)
    assert written == [60, 70] and sim.currentStep == 70
    # The next writing is timed from the previous writing, not from when that one was due. The 1.5
    # seconds are over at the second reading, and again two readings later.
    del written[:]
    sim.runForClockTime(6.5 * unit.second, checkpointFile=str(checkpoint), checkpointInterval=1.5 * unit.second)
    assert written == [80, 90, 100, 105] and sim.currentStep == 105
    # No files are written without a file name, and none with zero time.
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
def test_run_for_clock_time_refuses_invalid_times(monkeypatch, arguments, error):
    _tickingClock(monkeypatch)
    sim = _simulation(titrationInterval=5)
    with pytest.raises(error, match="checkpointInterval" if "checkpointInterval" in arguments else "time"):
        sim.runForClockTime(**arguments)
    assert sim.currentStep == 0 and sim.titration.numAttempts == 0


def test_run_for_clock_time_uses_real_clock():
    # With the real clock, a run of 0.05 seconds ends after a sweep, on a multiple of the interval.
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

def test_titration_interval_defaults_to_500_steps():
    system, top, site = _as4_pieces()
    sim = CpHSimulation(top, system, createCpHMDIntegrator(), [site], platform=REFERENCE,
                        moveSet=MoveSet(pairProbability=0.0), referenceEnergies=ReferenceEnergies())
    assert sim.titrationInterval == 500
    assert _simulation(titrationInterval=np.int64(250)).titrationInterval == 250


@pytest.mark.parametrize("interval, error", [(0, ValueError), (-5, ValueError), (2.5, TypeError),
                                             (float("inf"), TypeError), ("500", TypeError),
                                             (True, TypeError), (None, TypeError)])
def test_invalid_interval_is_refused_and_system_unchanged(interval, error):
    system, top, site = _as4_pieces()
    untouched = mm.XmlSerializer.serialize(system)
    # The error for a number below one says what to call for sweeps without dynamics between them.
    with pytest.raises(error, match="titrationInterval must be"
                       + (r".*call titrate\(\)" if error is ValueError else "")):
        CpHSimulation(top, system, createCpHMDIntegrator(), [site], platform=REFERENCE,
                      moveSet=MoveSet(pairProbability=0.0), titrationInterval=interval)
    assert mm.XmlSerializer.serialize(system) == untouched
    # An assigned value is checked in the same way, and the old value is kept.
    sim = _simulation(titrationInterval=5)
    with pytest.raises(error, match="titrationInterval must be"):
        sim.titrationInterval = interval
    assert sim.titrationInterval == 5


def test_interval_of_one_sweeps_after_every_step():
    sim = _simulation(titrationInterval=1)
    sweeps = _sweepSteps(sim)
    sim.run(3)
    assert sweeps == [1, 2, 3]


@pytest.mark.parametrize("name", ["titrationinterval", "titration_interval", "TitrationInterval",
                                  "TITRATION_INTERVAL"])
def test_misspelled_interval_assignment_is_refused(name):
    # A misspelled name would create a new attribute that nothing reads. The run would silently
    # continue at the old interval.
    sim = _simulation(titrationInterval=5)
    with pytest.raises(AttributeError, match=rf"simulation\.titrationInterval, not with simulation\.{name}"):
        setattr(sim, name, 7)
    assert sim.titrationInterval == 5 and not hasattr(sim, name)
    sim._titrationInterval_of_my_own = 7                   # private names are up to the user
    sim._titration_interval = 7                            # also one that differs from the interval only in case
    assert sim.titrationInterval == 5

    class Mine(CpHSimulation):                             # as is a name that a subclass defines itself
        titration_interval = None
        PH = None

    sim.__class__ = Mine
    sim.titration_interval, sim.PH = 9, 3.0
    assert (sim.titration_interval, sim.PH, sim.titrationInterval, sim.pH) == (9, 3.0, 5, 7.0)
    with pytest.raises(AttributeError, match=r"not with simulation\.Titration_Interval"):
        sim.Titration_Interval = 9


# ---------------------------------------------------------------------------
# Every verb that titrates first writes the simulation's states into the Context
# ---------------------------------------------------------------------------

_VERBS = {"titrate": lambda sim: sim.titrate(), "run": lambda sim: sim.run(5),
          "runForClockTime": lambda sim: sim.runForClockTime(0.5 * unit.second)}


def _firstSight(sim):
    """Record the states of the Context from now on.

    They are recorded whenever a reporter is asked for its next report, the first time before the
    first step, and whenever a sweep starts."""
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
def test_manually_set_state_reaches_context_before_run(verb, monkeypatch):
    _tickingClock(monkeypatch)
    sim = _simulation(titrationInterval=5)
    sim.titrationSites[0].currentState = 1                 # only the bookkeeping, the Context still has 0
    assert sim.protonation.getContextStateVector() == [0]
    seen = _firstSight(sim)
    with warnings.catch_warnings():
        warnings.simplefilter("error")                     # the simulation's own change must not warn
        _VERBS[verb](sim)
    # The first step, and for titrate() the sweep, already see the state that was set.
    assert seen[0] == ("sweep" if verb == "titrate" else "asked", 0, [1])


@pytest.mark.parametrize("verb", ["titrate", "run", "runForClockTime"])
def test_externally_set_states_are_overwritten_with_warning(verb, monkeypatch):
    _tickingClock(monkeypatch)
    sim = _simulation(titrationInterval=5)
    sim.protonation.setStateVector([1])
    other = sim.context.getState(getPositions=True, getVelocities=True, getParameters=True)
    sim.protonation.setStateVector([0])
    sim.context.setState(other)                            # straight into the Context
    assert sim.protonation.getStatesSetOutside() == [1] and sim.protonation.getStateVector() == [0]
    seen = _firstSight(sim)
    with pytest.warns(UserWarning, match="did not set") as caught:
        _VERBS[verb](sim)
    told = [warning for warning in caught if "did not set" in str(warning.message)]
    # There is one warning, from the verb that was called, pointing to the line of the call.
    assert len(told) == 1 and f" {verb} continues with the states of the simulation, [0]" in str(told[0].message)
    assert told[0].filename == __file__ and told[0].lineno == _VERBS[verb].__code__.co_firstlineno
    assert seen[0][1:] == (0, [0])                         # the states of the simulation, before anything ran
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _VERBS[verb](sim)                                  # both agree again, so no warning


# ---------------------------------------------------------------------------
# runForClockTime(): the clock and the files
# ---------------------------------------------------------------------------

def test_run_for_clock_time_checks_clock_after_sweep(monkeypatch):
    from protonica import cphsimulation
    sim = _simulation(titrationInterval=5)
    sweeps = _sweepSteps(sim)
    made = []                                              # number of sweeps at every clock reading

    def clock():
        made.append(len(sweeps))
        return float(len(made) - 1)

    monkeypatch.setattr(cphsimulation, "_monotonic", clock)
    sim.runForClockTime(2.5 * unit.second)
    # The clock is read once before the first block and then once per block, after its sweep. The
    # time of a sweep therefore counts for its block, and a run stops after the sweep that exceeds
    # the time.
    assert made == [0, 1, 2, 3]


def test_run_for_clock_time_takes_a_path_and_an_open_file(monkeypatch, tmp_path):
    _tickingClock(monkeypatch)
    sim = _simulation(titrationInterval=5)
    checkpoint, state = tmp_path / "run.chk", tmp_path / "run.xml"
    assert isinstance(checkpoint, pathlib.Path)            # which saveCheckpoint() does not accept
    sim.runForClockTime(1.5 * unit.second, checkpoint, state)
    assert sim.currentStep == 10 and checkpoint.stat().st_size > 0 and 'stepCount="10"' in state.read_text()
    with open(tmp_path / "open.chk", "wb") as binary, open(tmp_path / "open.xml", "w") as text:
        sim.runForClockTime(0.5 * unit.second, binary, text)
    assert (tmp_path / "open.chk").stat().st_size > 0 and 'stepCount="15"' in (tmp_path / "open.xml").read_text()


@pytest.mark.parametrize("which, file", [("checkpointFile", io.BytesIO()), ("stateFile", io.StringIO())])
def test_checkpoint_interval_refuses_open_file(monkeypatch, which, file):
    # Repeated writings would be appended to the open file, and loading it would give the first one.
    _tickingClock(monkeypatch)
    sim = _simulation(titrationInterval=5)
    with pytest.raises(ValueError, match=f"checkpointInterval=, {which} must be a file name and not an open file"):
        sim.runForClockTime(1.5 * unit.second, **{which: file}, checkpointInterval=0.5 * unit.second)
    assert sim.currentStep == 0 and file.tell() == 0


@pytest.mark.parametrize("which", ["checkpointFile", "stateFile"])
def test_run_for_clock_time_refuses_unwritable_file_up_front(monkeypatch, tmp_path, which):
    # OpenMM only finds such a file at the first writing, which here is the end of the run. The job
    # time would be used up with nothing to continue from.
    _tickingClock(monkeypatch)
    sim = _simulation(titrationInterval=5)
    with pytest.raises(FileNotFoundError, match=f"{which} is .*no_such_directory.* does not exist"):
        sim.runForClockTime(1.5 * unit.second, **{which: tmp_path / "no_such_directory" / "run.out"})
    with pytest.raises(TypeError, match=f"{which} must be a file name or an open file, not 3"):
        sim.runForClockTime(1.5 * unit.second, **{which: 3})
    locked = tmp_path / "locked"
    locked.mkdir()
    locked.chmod(0o500)
    try:
        if not os.access(locked, os.W_OK):                 # the superuser can write anywhere
            with pytest.raises(PermissionError, match=f"{which} is.*locked.*is not writable"):
                sim.runForClockTime(1.5 * unit.second, **{which: str(locked / "run.out")})
    finally:
        locked.chmod(0o700)
    assert sim.currentStep == 0 and sim.titration.numAttempts == 0
    # With zero time nothing is written, but the files that were named are still checked.
    with pytest.raises(FileNotFoundError, match=which):
        sim.runForClockTime(0, **{which: str(tmp_path / "no_such_directory" / "run.out")})


def test_run_for_clock_time_refuses_unsuitable_open_file(monkeypatch, tmp_path):
    # saveCheckpoint() writes bytes and saveState() writes text. A closed file, a file opened for
    # reading and a file of the wrong type all have write(). The problem would only show at the end
    # of the run.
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
                 ("checkpointFile", text, TypeError, "checkpointFile must be a file that accepts bytes"),
                 ("checkpointFile", io.StringIO(), TypeError, "checkpointFile must be a file that accepts bytes"),
                 ("stateFile", readText, ValueError, "stateFile cannot be written to"),
                 ("stateFile", closed["stateFile"], ValueError, "stateFile cannot be written to"),
                 ("stateFile", binary, TypeError, "stateFile must be a file that accepts text"),
                 ("stateFile", io.BytesIO(), TypeError, "stateFile must be a file that accepts text")]
        for which, handle, error, message in cases:
            with pytest.raises(error, match=message):
                sim.runForClockTime(1.5 * unit.second, **{which: handle})
        # One file object for both is of only one type and is refused for the other.
        with pytest.raises(TypeError, match="stateFile must be a file that accepts text"):
            sim.runForClockTime(1.5 * unit.second, binary, binary)
        # A file that raises an error when written to, where others report that they are not
        # writable.
        class Broken:
            def write(self, data):
                raise OSError(5, "Input/output error")

        for which in ("checkpointFile", "stateFile"):
            with pytest.raises(ValueError, match=f"{which} cannot be written to .*Input/output error"):
                sim.runForClockTime(1.5 * unit.second, **{which: Broken()})
    assert sim.currentStep == 0 and sim.titration.numAttempts == 0
    assert (tmp_path / "text.out").read_text() == "" and (tmp_path / "bytes.out").read_bytes() == b""
    # The check writes nothing into a file, so a file that can take the data is left unchanged.
    binary, text = io.BytesIO(b"kept"), io.StringIO("kept")
    binary.seek(4), text.seek(4)
    sim.runForClockTime(1.5 * unit.second, binary, text)
    assert binary.getvalue().startswith(b"kept") and len(binary.getvalue()) > 4
    assert text.getvalue().startswith("kept<?xml") and 'stepCount="10"' in text.getvalue()


def test_run_for_clock_time_refuses_directory_or_shared_file(monkeypatch, tmp_path):
    _tickingClock(monkeypatch)
    sim = _simulation(titrationInterval=5)
    (tmp_path / "folder").mkdir()
    for which in ("checkpointFile", "stateFile"):
        with pytest.raises(IsADirectoryError, match=f"{which} is .*folder', which is a directory"):
            sim.runForClockTime(1.5 * unit.second, **{which: tmp_path / "folder"})
        for nameless in ("", str(tmp_path / "folder") + os.sep):
            with pytest.raises(ValueError, match=f"{which} is.*, which is not a valid file"):
                sim.runForClockTime(1.5 * unit.second, **{which: nameless})
    # The state is written after the checkpoint and would replace it.
    for other in (tmp_path / "run.out", tmp_path / "folder" / ".." / "run.out"):
        with pytest.raises(ValueError, match="checkpointFile and stateFile are the same file"):
            sim.runForClockTime(1.5 * unit.second, tmp_path / "run.out", other)
    assert sim.currentStep == 0 and sorted(path.name for path in tmp_path.iterdir()) == ["folder"]
    # A bare name is a file in the working directory.
    monkeypatch.chdir(tmp_path)
    sim.runForClockTime(1.5 * unit.second, "bare.chk", "bare.xml")
    assert (tmp_path / "bare.chk").stat().st_size > 0 and 'stepCount="10"' in (tmp_path / "bare.xml").read_text()


def test_run_for_clock_time_detects_same_target_file(monkeypatch, tmp_path):
    # A named file is written under a temporary name and then renamed. This replaces the directory
    # entry, also if it is a symbolic link, and not the file it pointed to.
    _tickingClock(monkeypatch)
    sim = _simulation(titrationInterval=5)
    folder = tmp_path / "folder"
    folder.mkdir()
    (tmp_path / "linked").symlink_to(folder, target_is_directory=True)
    # The same directory entry, reached through a link to its directory.
    with pytest.raises(ValueError, match="checkpointFile and stateFile are the same file, "):
        sim.runForClockTime(1.5 * unit.second, folder / "run.out", tmp_path / "linked" / "run.out")
    # A name together with the same file opened, in either order, or two open handles on one file
    # must be refused. The renaming would leave the open file without a name, and two writers on one
    # file corrupt it.
    with open(folder / "held.out", "wb") as binary, open(folder / "held.out", "w") as text:
        for files in ((binary, folder / "held.out"), (folder / "held.out", text), (binary, text)):
            with pytest.raises(ValueError, match="are the same file.*One would overwrite"):
                sim.runForClockTime(1.5 * unit.second, *files)
    assert sim.currentStep == 0 and sorted(p.name for p in folder.iterdir()) == ["held.out"]

    # Two links to one file are two separate paths. Each is replaced by what is saved to it.
    target = folder / "target"
    target.write_text("kept")
    first, second = folder / "first", folder / "second"
    first.symlink_to(target)
    second.symlink_to(target)
    sim.runForClockTime(1.5 * unit.second, first, second)
    assert not first.is_symlink() and first.stat().st_size > 0
    assert not second.is_symlink() and 'stepCount="10"' in second.read_text()
    assert target.read_text() == "kept"
    # The same holds for a name and a link to it,
    third = folder / "third"
    third.symlink_to(first)
    sim.runForClockTime(1.5 * unit.second, first, third)
    assert first.stat().st_size > 0 and not third.is_symlink() and 'stepCount="20"' in third.read_text()
    # and for an open file together with a name that is a link to it.
    held, link = folder / "open.xml", folder / "link"
    with open(held, "w") as text:
        link.symlink_to(held)
        sim.runForClockTime(1.5 * unit.second, link, text)
    assert not link.is_symlink() and link.stat().st_size > 0 and 'stepCount="30"' in held.read_text()
    # An object without a file behind it counts as a separate target.
    import io
    with open(folder / "beside.chk", "wb") as binary:
        sim.runForClockTime(1.5 * unit.second, binary, io.StringIO())

    # An open file is identified by the file it is open on, not by the name used to open it. That
    # may have been a link, or a name that the file has since lost.
    real, alias = folder / "real.out", folder / "alias.out"
    alias.symlink_to(real)
    with open(alias, "wb") as binary:
        with pytest.raises(ValueError, match="are the same file.*One would overwrite"):
            sim.runForClockTime(1.5 * unit.second, binary, real)
    with open(folder / "first.name", "w") as text:
        os.rename(folder / "first.name", folder / "second.name")
        with pytest.raises(ValueError, match="are the same file.*One would overwrite"):
            sim.runForClockTime(1.5 * unit.second, folder / "second.name", text)

    # A writable object that is not a file, without even fileno(), also counts as a separate target.
    class Sink:
        def __init__(self):
            self.written = []

        def write(self, data):
            self.written.append(data)

    sinks = Sink(), Sink()
    sim.runForClockTime(1.5 * unit.second, sinks[0], folder / "beside.sink")
    sim.runForClockTime(1.5 * unit.second, folder / "beside.sink", sinks[1])
    sim.runForClockTime(1.5 * unit.second, *sinks)
    assert [len(sink.written) for sink in sinks] == [4, 4]         # the check and the saved data
    assert sinks[0].written[0] == b"" and len(sinks[0].written[3]) > 0 and "<?xml" in sinks[1].written[3]

    # A '..' after a link to a directory refers to the parent of the link's target, not of the
    # link's directory. Resolved like the operating system does, these two paths are the same file.
    deep = tmp_path / "deep" / "inner"
    deep.mkdir(parents=True)
    (tmp_path / "into").symlink_to(deep, target_is_directory=True)
    through = str(tmp_path / "into") + os.sep + os.pardir + os.sep + "run.out"
    with pytest.raises(ValueError, match="checkpointFile and stateFile are the same file, "):
        sim.runForClockTime(1.5 * unit.second, through, tmp_path / "deep" / "run.out")
    # These two paths are different files.
    before = sim.currentStep
    sim.runForClockTime(1.5 * unit.second, through, tmp_path / "run.out")
    assert (tmp_path / "deep" / "run.out").stat().st_size > 0
    assert f'stepCount="{before + 10}"' in (tmp_path / "run.out").read_text()
    # A directory that only exists when resolved this way is found, and one that does not exist is
    # not.
    (tmp_path / "deep" / "side").mkdir()
    sim.runForClockTime(1.5 * unit.second, str(tmp_path / "into") + "/../side/run.chk")
    assert (tmp_path / "deep" / "side" / "run.chk").stat().st_size > 0
    (tmp_path / "beside").mkdir()                          # beside the link, not beside what it points to
    with pytest.raises(FileNotFoundError, match="deep.beside' does not exist"):
        sim.runForClockTime(1.5 * unit.second, str(tmp_path / "into") + "/../beside/run.chk")


def test_run_for_clock_time_tests_writability_on_disk(monkeypatch, tmp_path):
    # The file is written under a temporary name next to it, '<file>.0.tmp', and then renamed.
    # Whether this is possible is tested by doing it, before the run.
    import errno
    _tickingClock(monkeypatch)
    sim = _simulation(titrationInterval=5)
    for which in ("checkpointFile", "stateFile"):
        # A name that the file system accepts, but not with '.0.tmp' appended.
        with pytest.raises(OSError, match=f"{which} is.*but the temporary file next to it cannot be written") as refused:
            sim.runForClockTime(1.5 * unit.second, **{which: tmp_path / ("n" * 252)})
        assert refused.value.errno == errno.ENAMETOOLONG
        with pytest.raises(ValueError, match=f"{which} is.*which is not a valid file.*null"):
            sim.runForClockTime(1.5 * unit.second, **{which: str(tmp_path / "nul\0name")})
        with pytest.raises(ValueError, match=f"{which} is.*which is not a valid file.*null"):
            sim.runForClockTime(1.5 * unit.second, **{which: str(tmp_path / "nul\0folder" / "name")})
        # A directory with write permission but no permission to enter it.
        closed = tmp_path / f"closed_{which}"
        closed.mkdir()
        closed.chmod(0o200)
        try:
            if not os.access(closed, os.X_OK):             # the superuser can enter any directory
                with pytest.raises(PermissionError, match=f"{which} is .*closed.* is not writable"):
                    sim.runForClockTime(1.5 * unit.second, **{which: str(closed / "run.out")})
        finally:
            closed.chmod(0o700)
    assert sim.currentStep == 0 and sim.titration.numAttempts == 0
    # The test leaves no files behind, and a temporary file from an earlier run does not get in the
    # way.
    assert sorted(p.name for p in tmp_path.iterdir()) == ["closed_checkpointFile", "closed_stateFile"]
    (tmp_path / "run.chk.0.tmp").write_bytes(b"left over")
    remove, removed = os.remove, []

    def watched(name, **options):
        removed.append(name)
        return remove(name, **options)

    with monkeypatch.context() as patched:
        patched.setattr(os, "remove", watched)
        patched.chdir(tmp_path / "closed_stateFile")       # a directory other than that of the file
        sim.runForClockTime(1.5 * unit.second, tmp_path / "run.chk")
    # The test used the next free name, next to the file and not in the current directory.
    assert removed[:1] == [str(tmp_path / "run.chk.1.tmp")]
    assert sorted(p.name for p in tmp_path.iterdir() if p.name.startswith("run")) == ["run.chk", "run.chk.0.tmp"]
    assert (tmp_path / "run.chk").stat().st_size > 0 and (tmp_path / "run.chk.0.tmp").read_bytes() == b"left over"


def test_interrupted_writability_check_leaves_no_file(monkeypatch, tmp_path):
    # The file system is tested by creating a file next to the target and removing it again. An
    # interrupt between the two steps must not leave that file behind.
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

    # The same holds for an interrupt right after the file has been created, before this is
    # recorded.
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

    # A temporary file that another process created at the same moment must not be removed. Here it
    # is detected when opening and not by the earlier check, and the call moves on to the next name.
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

    # A file with the next name must also be kept if the interrupt comes while the name is checked.
    # A name belongs to this call only after the check has found it free.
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

def test_old_driver_and_log_are_removed():
    # A clean break before the first release, without aliases. A simulation is run with step(),
    # titrate(), run() and runForClockTime(), and a reporter writes its states.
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

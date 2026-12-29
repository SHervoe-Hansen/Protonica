"""
Tests that run each example script briefly.

Users start from these scripts, so they are run as a user runs them, in a folder with their input
files. Only their numbers of steps are reduced, and each piece of text that is replaced for this has
to occur exactly once in the script. The pages that show a script, or edit it with ``sed``, are
checked against the current script.
"""
import json
import math
import os
import re
import shlex
import shutil
import subprocess
import sys
import threading
import time
import types
import warnings

import numpy as np
import pytest

from protonica import DATA_DIR, replica_exchange
from protonica.__main__ import main
from protonica.io import loadLog
from protonica.replica_exchange import loadExchangeLog
from protonica.tests.test_replica_exchange import _ThreadComm

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
_COMPOUND = os.path.join("model_compound_titration", "titrate_model_compound.py")
_HEWL = os.path.join("anniversary_hewl", "run_hewl.py")
_ANALYSIS = os.path.join("anniversary_hewl", "analyze_hewl.py")
_REMD = os.path.join("protein_ph_remd", "run_ph_remd.py")

pytestmark = pytest.mark.skipif(not os.path.isdir(os.path.join(_ROOT, "examples")),
                                reason="the examples come with the repository, not with the installed package")


def _text(*path):
    with open(os.path.join(_ROOT, *path), encoding="utf-8") as handle:
        return handle.read()


def _shortened(script, folder, replaced):
    """Copy an example and its input files into ``folder``, with some of its text replaced. Return
    the path of the copy."""
    source = os.path.join(_ROOT, "examples", script)
    text = _text("examples", script)
    for old, new in replaced.items():
        assert text.count(old) == 1, f"{script} holds {old!r} {text.count(old)} times"
        text = text.replace(old, new)
    for name in os.listdir(os.path.dirname(source)):
        if name.endswith(".pdb"):
            shutil.copy(os.path.join(os.path.dirname(source), name), folder)
    copy = os.path.join(folder, os.path.basename(script))
    with open(copy, "w", encoding="utf-8") as handle:
        handle.write(text)
    return copy


def _run(script, folder, *arguments, **environment):
    """Run a script in its own process in ``folder`` and return what it prints."""
    path = os.pathsep.join(filter(None, [_ROOT, os.environ.get("PYTHONPATH")]))
    done = subprocess.run([sys.executable, script, *arguments], cwd=folder, capture_output=True, text=True,
                          timeout=1800, env={**os.environ, "PYTHONPATH": path, **environment})
    assert done.returncode == 0, done.stdout + done.stderr
    return done.stdout


# ---------------------------------------------------------------------------
# Single scripts
# ---------------------------------------------------------------------------

@pytest.mark.slow
@pytest.mark.parametrize("residue", ["ASP", "HIS"])
def test_model_compound_script_runs(tmp_path, residue):
    script = _shortened(_COMPOUND, tmp_path, {
        'residue = "ASP"': f'residue = "{residue}"',
        "titrationInterval=1000)": "titrationInterval=5, engine=NCMCEngine(perturbationSteps=2, propagationSteps=2))",
        "step(50_000)": "step(10)", "run(20_000)": "run(10)", "run(500_000)": "run(200)",
        'ProtonationReporter("states.pro", 1000)': 'ProtonationReporter("states.pro", 5)'})
    printed = _run(script, tmp_path)
    log = loadLog(str(tmp_path / "states.pro"))
    assert [record["step"] for record in log["records"]] == [*range(25, 225, 5)]
    assert {record["pH"] for record in log["records"]} == {4.0}
    assert re.search(rf"^{residue} at pH 4: [01]\.\d\d \+/- \S+ protonated$", printed, re.M), printed


@pytest.mark.slow
def test_lysozyme_script_and_analysis_run(tmp_path):
    script = _shortened(_HEWL, tmp_path, {
        "titrationInterval = 1000 ": "titrationInterval = 2 ",
        "relaxationSteps = 50_000 ": "relaxationSteps = 2 ",
        "equilibrationSweeps = 20 ": "equilibrationSweeps = 1 ",
        "productionSweeps = 2000 ": "productionSweeps = int(environ['SWEEPS']) ",
        "padding=1.2*nanometers": "padding=0.6*nanometers",
        "state=restart if continued": "engine=NCMCEngine(perturbationSteps=2, propagationSteps=2), state=restart if continued",
        "minimizeEnergy()": "minimizeEnergy(maxIterations=50)",
        "StateDataReporter(stdout, 10*": "StateDataReporter(stdout, 2*"})
    printed = _run(script, tmp_path, PH="3.5", SWEEPS="4")
    assert "Lysozyme at pH 3.5: " in printed and "18 titratable sites" in printed and "from step 0" in printed
    assert printed.count("\n") >= 1 + 1 + 2                    # the system, the header and lines of the reporter
    log = loadLog(str(tmp_path / "protonation_data_pH_3.5.pro"))
    assert [record["step"] for record in log["records"]] == [6, 8, 10, 12]
    assert {record["pH"] for record in log["records"]} == {3.5}

    # Running the same script again continues where the first job ended, in the same box, and keeps
    # what the first job logged.
    printed = _run(script, tmp_path, PH="3.5", SWEEPS="6")
    assert "18 titratable sites" in printed and "from step 12" in printed
    continued = loadLog(str(tmp_path / "protonation_data_pH_3.5.pro"))
    assert [record["step"] for record in continued["records"]] == [6, 8, 10, 12, 14, 16]
    assert continued["records"][:4] == log["records"]

    # A damaged log is moved away, as its error message says. A run that is long enough has nothing
    # left to do.
    (tmp_path / "protonation_data_pH_3.5.pro").rename(tmp_path / "protonation_data_pH_3.5_first.pro")
    assert "from step 16" in _run(script, tmp_path, PH="3.5", SWEEPS="5")

    # The analysis looks for this log name.
    printed = _run(os.path.join(_ROOT, "examples", _ANALYSIS), tmp_path)
    assert "1 logs, pH 3.5, 18 sites" in printed
    assert (tmp_path / "hewl_titration.csv").exists() and (tmp_path / "hewl_pka.json").exists()


# ---------------------------------------------------------------------------
# The replica exchange, with threads as ranks
# ---------------------------------------------------------------------------

class _World:
    """``MPI.COMM_WORLD`` for a script that runs on threads. It is the communicator of the calling
    thread."""

    def __init__(self, size):
        shared = _ThreadComm._Shared(size, timeout=900)
        self._comms = {f"rank {rank}": _ThreadComm(shared, rank) for rank in range(size)}

    def __getattr__(self, name):
        return getattr(self._comms[threading.current_thread().name], name)

    def Split_type(self, kind):
        assert kind == "shared"
        return self                                            # every rank is on this node


def _run_on_ranks(script, size, monkeypatch):
    """Run a script on ``size`` threads that act as MPI ranks. Return the exceptions that they
    raise."""
    mpi = types.ModuleType("mpi4py")
    mpi.MPI = types.SimpleNamespace(COMM_WORLD=_World(size), COMM_TYPE_SHARED="shared",
                                    Get_processor_name=lambda: "thisnode")
    monkeypatch.setitem(sys.modules, "mpi4py", mpi)
    with open(script, encoding="utf-8") as handle:
        code = compile(handle.read(), script, "exec")
    raised = {}

    def main_of_rank(rank):
        try:
            exec(code, {"__name__": "__main__"})
        except BaseException as error:                         # including SystemExit
            raised[rank] = error

    threads = [threading.Thread(target=main_of_rank, args=(rank,), name=f"rank {rank}") for rank in range(size)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    return raised


def _commands(text):
    """Return the ``protonica`` commands in a text as lists of arguments."""
    lines = re.findall(r"^ *protonica (.+)$", text, re.M)
    return [shlex.split(line, comments=True) for line in lines]


@pytest.mark.slow
@pytest.mark.parametrize("engine", [
    "engine=NCMCEngine(perturbationSteps=2, propagationSteps=2), ",
    "engine=HybridGBEngine(relaxationSteps=2), moveSet=MoveSet(pairProbability=0.25), "        # as the page on this engine says
], ids=["ncmc", "hybrid"])
def test_replica_exchange_script_runs_and_restarts(tmp_path, monkeypatch, capsys, engine):
    script = _shortened(_REMD, tmp_path, {
        "ladder = [1, 2, 3, 4, 5, 6, 7, 8] ": "ladder = [3, 4] ",
        "jobTime = 12*hours ": "jobTime = 20*hours ",
        "equilibrationTime = 10*nanoseconds ": "equilibrationTime = 0.01*picoseconds ",
        "titrationInterval = 5000 ": "titrationInterval = 2 ",
        "frameInterval = 5000 ": "frameInterval = 4 ",
        "gpusPerNode = None ": "gpusPerNode = 2 ",
        "from protonica import *\n": "from protonica import *\nfrom protonica.hybrid import HybridGBEngine\n",
        "platform=platform, platformProperties=properties)": f"{engine}platform=platform, platformProperties=properties)",
        "minimizeEnergy()": "minimizeEnergy(maxIterations=50)"})
    monkeypatch.chdir(tmp_path)
    readings = {}

    def clock():
        """Return a time five hours after the previous reading.

        The script reads the clock when it starts and when the exchange begins. Replica 0 reads it
        at the start of the exchange and after every round."""
        name = threading.current_thread().name
        readings[name] = readings.get(name, 0) + 5
        return 3600.0 * readings[name]

    monkeypatch.setattr(time, "monotonic", clock)
    monkeypatch.setattr(replica_exchange, "_monotonic", clock)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="OpenMM finds no GPU")
        warnings.filterwarnings("ignore", message=".*share.*GPU")
        assert _run_on_ranks(script, 2, monkeypatch) == {}

        # The first job runs 5 steps of equilibration, then rounds at even steps for the rest of the
        # 20 hours.
        log = loadExchangeLog("exchange.log")
        assert log.steps.tolist() == [5, 6, 8, 10] and log.rounds.tolist() == [0, 1, 2, 3]
        for rank in range(2):
            assert [r["step"] for r in loadLog(f"job1_replica_{rank}.pro")["records"]] == [6, 8, 10]
            assert [r["step"] for r in loadLog(f"job1_replica_{rank}.frames.pro")["records"]] == [8]
        printed = capsys.readouterr().out
        assert printed.count("] job 1: 1") == 2 and "10 titratable sites" in printed
        assert printed.count("] job 1 ends at step 10, at pH ") == 2

        # Running the script again continues from there and writes its own files.
        first = {name: (tmp_path / name).read_bytes() for name in os.listdir(tmp_path) if name.startswith("job1_")}
        assert _run_on_ranks(script, 2, monkeypatch) == {}
    log = loadExchangeLog("exchange.log")
    assert log.steps.tolist() == [5, *range(6, 18, 2)] and log.rounds.tolist() == [*range(7)]
    for rank in range(2):
        records = loadLog(f"job2_replica_{rank}.pro")["records"]
        assert [r["step"] for r in records] == [12, 14, 16]
        assert records[0]["pH"] == log.ladder[log.pHIndex[3, rank]]
    assert first == {name: (tmp_path / name).read_bytes() for name in first}

    # The commands in the description of the script accept these files.
    commands = _commands(_text("examples", _REMD).split('"""')[1])
    assert [command[0] for command in commands] == ["analyze", "exchanges", "demux"]
    for command in commands:
        assert main(command) in (None, 0)
    assert "6 rounds of swaps" in capsys.readouterr().out
    assert (tmp_path / "hewl_pka.json").exists() and (tmp_path / "job1_pH_3.0.xtc").exists()


def test_replica_exchange_script_refuses_wrong_launch(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    # A launch that is accepted stops right there, because what follows would run for days.
    after = {"platform, properties = replicaPlatform() ": "raise AssertionError('not refused') "}
    script = _shortened(_REMD, tmp_path, after)
    raised = _run_on_ranks(script, 2, monkeypatch)
    assert [str(raised[rank]) for rank in range(2)] == 2 * [
        "Launch one MPI rank per pH value: mpirun -n 8 python -m mpi4py run_ph_remd.py"]
    script = _shortened(_REMD, tmp_path, {
        "ladder = [1, 2, 3, 4, 5, 6, 7, 8] ": "ladder = [3, 4] ",
        "gpusPerNode = None ": "gpusPerNode = 1 ", **after})
    raised = _run_on_ranks(script, 2, monkeypatch)
    assert [str(raised[rank]) for rank in range(2)] == 2 * [
        "2 ranks on this node (thisnode), but gpusPerNode = 1. Start 1 ranks per node"]
    assert all(isinstance(error, SystemExit) for error in raised.values())
    assert sorted(os.listdir(tmp_path)) == ["3LZT.pdb", "run_ph_remd.py"]


# ---------------------------------------------------------------------------
# What the pages say about the scripts
# ---------------------------------------------------------------------------

def test_model_compound_script_pka_values_match_data():
    script = _text("examples", _COMPOUND)
    residues = re.search(r"^residue = .*# *(.+)$", script, re.M).group(1).split()
    values = re.search(r"^pH = .*# pKa: *(.+)$", script, re.M).group(1).split()
    with open(DATA_DIR / "pKa.json", encoding="utf-8") as handle:
        table = json.load(handle)["residues"]
    names = {"ASP": "AS4", "GLU": "GL4", "HIS": "HIP"}
    # Histidine can lose its proton at two sites, so it is half protonated at the combined pKa of
    # both.
    macroscopic = [-math.log10(sum(10.0 ** -pKa for pKa in table[names.get(residue, residue)].values()))
                   for residue in residues]
    assert len(residues) == 6 and np.allclose(macroscopic, [float(value) for value in values], atol=0.05)
    assert float(re.search(r"^pH = (\S+)", script, re.M).group(1)) == float(values[residues.index("ASP")])


def test_readme_quickstart_matches_model_compound_script():
    shown = re.findall(r"^```python\n(.*?)^```$", _text("README.md"), re.M | re.S)
    script = _text("examples", _COMPOUND)
    assert shown[0] == script[script.index("from openmm import *"):]
    # The documentation page shows 92 characters per line. The rest of a longer line is hidden.
    assert max(len(line) for line in shown[0].splitlines()) <= 92


def test_replica_readme_commands_match_script():
    readme = _commands(_text("examples", "protein_ph_remd", "README.md"))
    script = _commands(_text("examples", _REMD).split('"""')[1])
    assert len(readme) == 3 and sorted(readme) == sorted(script)


@pytest.mark.slow
def test_crooks_example_of_guide_runs(tmp_path, monkeypatch, capsys):
    # Only the size of the box and the numbers of steps are reduced.
    code = re.search(r"```python\n(.*?)```", _text("docs", "guide", "testing-the-switch.md"), re.S)[1]
    for whole, reduced in {
            "import DATA_DIR, CpHForceField": "import DATA_DIR, CpHForceField, NCMCEngine",
            "pressure=1.0*bar)": "pressure=1.0*bar, padding=0.9, nonbondedCutoff=0.7,\n    engine=NCMCEngine(perturbationSteps=2, propagationSteps=2))",
            "step(50000)": "step(1000)",
            "crooksTest(simulation, protonated, deprotonated)":
                "crooksTest(simulation, protonated, deprotonated, chains=2, numSamples=2, sampleInterval=2, equilibrationSteps=2)"}.items():
        assert code.count(whole) == 1, whole
        code = code.replace(whole, reduced)
    monkeypatch.chdir(tmp_path)
    names = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        exec(code, names)
    assert "Crooks' theorem, 4 forward and 4 reverse switches" in capsys.readouterr().out
    # The restraint holds the right angles near their targets.
    simulation, hold = names["simulation"], names["hold"]
    atoms = list(simulation.topology.atoms())
    x = simulation.context.getState(getPositions=True).getPositions(asNumpy=True)._value
    held = {}
    for k in range(hold.getNumTorsions()):
        *four, (target,) = hold.getTorsionParameters(k)
        a, b, c = np.diff(x[four], axis=0)
        angle = math.atan2(np.linalg.norm(b) * a.dot(np.cross(b, c)), np.cross(a, b).dot(np.cross(b, c)))
        held[" ".join(atoms[i].name for i in four)] = round(math.degrees(target))
        assert abs(math.degrees(math.remainder(angle - target, 2 * math.pi))) < 45.0
    assert held == {"C N CA C": -75, "N CA C N": 145, "N CA CB SG": -65}


@pytest.mark.parametrize("page", ["miyabi-g.md", "squid.md"])
def test_machine_page_edits_match_replica_script(page):
    # The test jobs on these pages shorten the script with sed, which gives no message if a line is
    # not found.
    page, script = _text("docs", "supercomputers", page), _text("examples", _REMD)
    edits = re.findall(r"-e 's/\^(\w+) = \.\*/(.+?)/'", page)
    assert len(edits) >= 2
    for name, line in edits:
        line = line.replace(r"\/", "/")                        # as sed reads it
        assert len(re.findall(rf"^{name} = .*", script, re.M)) == 1, name
        assert line.startswith(f"{name} = ")
        script = re.sub(rf"^{name} = .*", line, script, flags=re.M)
    settings = {}
    block = script[script.index("# ===="):]
    exec("from openmm.unit import *\n" + block[:block.index("\ncomm = ")].replace("monotonic()", "0"), settings)
    assert settings["equilibrationTime"] < settings["jobTime"]
    # Other names from the script that a page mentions must also exist.
    for name in re.findall(r"`(ladder|jobTime|gpusPerNode|equilibrationTime|titrationInterval)\b", page):
        assert re.search(rf"^{name} = ", script, re.M), name
    assert not re.search(r"PH_LADDER|GPUS_PER_NODE|_NS\b|protonation_data_replica", page)

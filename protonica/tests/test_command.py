"""
Tests for the ``protonica`` command. Its first word selects the module whose ``main()`` is run, and
a file that cannot be used gives an error of one line. The tests of the modules cover what the
commands do with valid files.
"""
import importlib
import pathlib
import re
import subprocess
import sys
import warnings

import pytest

import protonica
from protonica.__main__ import _COMMANDS, main

ROOT = pathlib.Path(protonica.__file__).resolve().parent.parent
_EXCHANGE_LOG = ("# Protonica pH replica exchange log, version 1\n# ladder: 3.0 4.0\n# seed: 3\n"
                 "0 0 0.0000 0 1\n1 5 0.0100 1 0\n")


def _run(*argv):
    return subprocess.run([sys.executable, *argv], cwd=ROOT, capture_output=True, text=True)


@pytest.mark.parametrize("name, module", [("analyze", "analysis"), ("demux", "demux"), ("exchanges", "replica_exchange"),
                                          ("calibrate", "calibration")])
def test_first_argument_selects_command(monkeypatch, name, module):
    calls = []
    monkeypatch.setattr(importlib.import_module(f"protonica.{module}"), "main",
                        lambda argv, prog: calls.append((argv, prog)) or 7)
    assert main([name, "--help", "a.pro", name]) == 7                     # the exit code is handed on
    assert main([name, "-h"]) == 7                                       # the help of the command, not of the package
    monkeypatch.setattr(sys, "argv", ["protonica", name, "b.pro"])
    assert main() == 7
    assert calls == [(["--help", "a.pro", name], f"protonica {name}"), (["-h"], f"protonica {name}"),
                     (["b.pro"], f"protonica {name}")]


def test_help_lists_commands_without_loading_openmm():
    run = _run("-c", "import sys\n"
                     "from protonica.__main__ import main\n"
                     "try:\n"
                     "    main(['--help'])\n"
                     "except SystemExit as stop:\n"
                     "    assert not stop.code and not {'openmm', 'numpy'} & set(sys.modules)\n"
                     "else:\n"
                     "    raise AssertionError\n")
    assert run.returncode == 0, run.stderr
    assert run.stdout.startswith("usage: protonica ")
    for name in _COMMANDS:
        assert re.search(rf"^    {name}\s+\w", run.stdout, re.M), run.stdout          # Python 3.11 breaks the line after a long name


def test_missing_or_unknown_command_is_an_error(capsys):
    assert main([]) == 2
    printed = capsys.readouterr()
    assert printed.out == "" and "protonica <command> --help" in printed.err and "exchanges" in printed.err
    for argv, message in ((["analyse", "a.pro"], "invalid choice: 'analyse'"),
                          (["--", "analyze"], "invalid choice: '--'" if sys.version_info < (3, 12) else "the command must come first")):
        with pytest.raises(SystemExit) as stop:
            main(argv)
        assert stop.value.code == 2 and message in capsys.readouterr().err
    with pytest.raises(SystemExit) as stop:
        main(["--version"])
    assert not stop.value.code and capsys.readouterr().out == f"protonica {protonica.__version__}\n"


def test_command_runs_as_python_module(tmp_path):
    log = tmp_path / "exchange.log"
    log.write_text(_EXCHANGE_LOG)
    run = _run("-m", "protonica", "exchanges", str(log))
    assert run.returncode == 0 and "2 replicas, pH 3, 4, 1 round of swaps" in run.stdout, run.stderr
    run = _run("-m", "protonica", "exchanges", str(tmp_path / "none.log"))
    assert run.returncode == 1 and run.stderr.startswith("error: ") and run.stderr.count("\n") == 1
    # The usage line can be typed as shown, also if the script is not on the path.
    assert _run("-m", "protonica", "exchanges", "--help").stdout.startswith("usage: python -m protonica exchanges ")
    # The modules still work as commands on their own.
    for name, (module, _) in _COMMANDS.items():
        assert _run("-m", f"protonica.{module}", "--help").stdout.startswith(f"usage: python -m protonica.{module} ")


@pytest.mark.parametrize("name", list(_COMMANDS))
@pytest.mark.parametrize("what", ["missing", "empty", "text", "directory"])
def test_unusable_file_gives_one_line_error(tmp_path, capsys, name, what):
    path = tmp_path / "replica_0.pro"
    if what == "directory":
        path.mkdir()
    elif what != "missing":
        path.write_text("" if what == "empty" else "no log at all\n")
    assert main([name, str(path)]) == 1
    printed = capsys.readouterr()
    assert printed.err.startswith("error: ") and printed.err.count("\n") == 1 and "replica_0.pro" in printed.err
    assert printed.out == ""


def test_command_warning_is_printed_as_sentence(monkeypatch, capsys):
    # The file and line where a warning was raised, and the source of that line, do not help the
    # user at the terminal.
    def warns(argv, prog):
        print(warnings.formatwarning("The windows are too short.", UserWarning, "deep/inside.py", 12, "value, other = inside(**settings)"), file=sys.stderr, end="")
        if argv:
            raise ZeroDivisionError
        return 0
    monkeypatch.setattr(importlib.import_module("protonica.calibration"), "main", warns)
    usual = warnings.formatwarning
    assert main(["calibrate"]) == 0 and capsys.readouterr().err == "warning: The windows are too short.\n"
    with pytest.raises(ZeroDivisionError):
        main(["calibrate", "x"])
    assert warnings.formatwarning is usual                           # for callers of the command from Python


def test_installed_script_points_to_main():
    (module, function), = re.findall(r'"protonica = ([\w.]+):(\w+)"', (ROOT / "setup.py").read_text())
    assert getattr(importlib.import_module(module), function) is main


def test_documented_commands_exist():
    """Check that the documentation runs only commands that exist.

    The check covers its shell blocks and the docstrings of the examples and of the package."""
    pages = [ROOT / "README.md", *(ROOT / "docs").rglob("*.md"), *(ROOT / "examples").rglob("*.md"),
             *(ROOT / "examples").rglob("*.py"), *(ROOT / "protonica").glob("*.py"),
             *(ROOT / "protonica" / "calibration").glob("*.py")]
    named = set()
    for page in pages:
        text = page.read_text(encoding="utf-8")
        named.update(re.findall(r"^ *protonica ([a-z]+) ", text, re.M))
        if ROOT / "protonica" not in page.parents:
            assert "python -m protonica." not in text, page
    assert named == set(_COMMANDS)

"""Warnings that point to the line of the user's script (protonica._warnings).

Python can do this by itself from 3.12 on. The module also does it for 3.11."""
import os
import sys
import warnings

import pytest

from protonica import _warnings


def _call(filename, body, **names):
    """Run a function as if it were in a file with the given name."""
    exec(compile(f"def call():\n    {body}\n", filename, "exec"), names)
    return names["call"]


@pytest.mark.parametrize("itself", [pytest.param(True, marks=pytest.mark.skipif(sys.version_info < (3, 12), reason="from Python 3.12 on")), False])
def test_warning_points_to_line_in_script(monkeypatch, itself):
    import openmm
    monkeypatch.setattr(_warnings, "_PASSES_OVER", itself)
    inside, opened = (os.path.join(os.path.dirname(module.__file__), "called.py") for module in (_warnings, openmm))
    # the script runs a file of OpenMM, which calls a file of Protonica that gives the warning
    gives = _call(inside, "warn('Mind the gap.')", warn=_warnings.warnTheScript)
    calls = _call(opened, "inner()", inner=gives)
    script = _call("/home/somebody/script.py", "pass; outer()", outer=calls)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        script()
        _call("/home/somebody/script.py", "warn('Again.', RuntimeWarning)", warn=_warnings.warnTheScript)()
    assert [(one.filename, one.lineno, one.category, str(one.message)) for one in caught] == [
        ("/home/somebody/script.py", 2, UserWarning, "Mind the gap."), ("/home/somebody/script.py", 2, RuntimeWarning, "Again.")]


@pytest.mark.parametrize("itself", [pytest.param(True, marks=pytest.mark.skipif(sys.version_info < (3, 12), reason="from Python 3.12 on")), False])
def test_log_reading_warns_without_openmm(monkeypatch, itself):
    monkeypatch.setattr(_warnings, "_PASSES_OVER", itself)
    monkeypatch.delitem(sys.modules, "openmm", raising=False)
    with pytest.warns(UserWarning, match="Mind") as caught:
        _call("/home/somebody/script.py", "warn('Mind the gap.')", warn=_warnings.warnTheScript)()
    assert caught[0].filename == "/home/somebody/script.py"

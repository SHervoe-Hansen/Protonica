"""Warnings that point at the line of the script (protonica._warnings), as Python can by itself from 3.12 on and as it is done for 3.11."""
import os
import sys
import warnings

import pytest

from protonica import _warnings


def _call(filename, body, **names):
    """Run a function of a file of that name."""
    exec(compile(f"def call():\n    {body}\n", filename, "exec"), names)
    return names["call"]


@pytest.mark.parametrize("itself", [pytest.param(True, marks=pytest.mark.skipif(sys.version_info < (3, 12), reason="from Python 3.12 on")), False])
def test_a_warning_points_at_the_line_of_the_script(monkeypatch, itself):
    import openmm
    monkeypatch.setattr(_warnings, "_PASSES_OVER", itself)
    inside, opened = (os.path.join(os.path.dirname(module.__file__), "called.py") for module in (_warnings, openmm))
    # the script runs a file of OpenMM's, which calls one of Protonica's, which warns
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
def test_a_log_is_read_without_openmm_and_warns_all_the_same(monkeypatch, itself):
    monkeypatch.setattr(_warnings, "_PASSES_OVER", itself)
    monkeypatch.delitem(sys.modules, "openmm", raising=False)
    with pytest.warns(UserWarning, match="Mind") as caught:
        _call("/home/somebody/script.py", "warn('Mind the gap.')", warn=_warnings.warnTheScript)()
    assert caught[0].filename == "/home/somebody/script.py"

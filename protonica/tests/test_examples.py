"""
Smoke tests for the runnable examples in ``examples/``.

The example scripts build real simulations at module scope, so importing one would run a whole
titration; these tests therefore guard them WITHOUT executing them. ``py_compile`` catches syntax
errors, and an AST pass checks that every name each example imports from ``protonica`` still exists,
so a renamed or moved public symbol is caught here rather than only when a user runs the script.
(Deeper drift, such as a changed keyword argument used mid-script, is covered by the slow
end-to-end tests that exercise the same public API.)
"""
import ast
import importlib
import os
import py_compile

import pytest

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
_EXAMPLES = [
    os.path.join(_ROOT, "examples", "model_compound_titration", "titrate_model_compound.py"),
    os.path.join(_ROOT, "examples", "protein_ph_remd", "run_ph_remd.py"),
    os.path.join(_ROOT, "examples", "anniversary_hewl", "run_hewl.py"),
    os.path.join(_ROOT, "examples", "anniversary_hewl", "analyze_hewl.py"),
]


@pytest.mark.parametrize("path", _EXAMPLES, ids=os.path.basename)
def test_example_byte_compiles(path, tmp_path):
    # Syntax check only (no import): the scripts run a titration at import time.
    py_compile.compile(path, cfile=str(tmp_path / "example.pyc"), doraise=True)


@pytest.mark.parametrize("path", _EXAMPLES, ids=os.path.basename)
def test_example_protonica_imports_resolve(path):
    with open(path, encoding="utf-8") as handle:
        tree = ast.parse(handle.read(), filename=path)
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            if node.module and node.module.split(".")[0] == "protonica":
                module = importlib.import_module(node.module)
                for alias in node.names:
                    assert hasattr(module, alias.name), \
                        f"{node.module}.{alias.name} no longer exists (used in {os.path.basename(path)})"
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] == "protonica":
                    importlib.import_module(alias.name)

"""
Check that every name read by the Python files of the repository is defined somewhere.

The scripts under ``examples/`` run for hours, and no test runs them from start to end. A later line
may still read a variable that a change removed. That is a ``NameError`` in the middle of such a
run. The symbol table of a file finds such a name without running the file.
"""
import ast
import builtins
import importlib
import os
import subprocess
import symtable

import pytest

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

pytestmark = pytest.mark.skipif(not os.path.isdir(os.path.join(_ROOT, "examples")), reason="this is about the repository, not about the installed package")

_OF_A_MODULE = {"__file__", "__name__", "__doc__", "__path__", "__spec__", "__package__", "__annotations__",
                "__conditional_annotations__"}


def _star_imported(source, filename):
    """Return the names that the ``from ... import *`` lines of ``source`` import, as Python does."""
    names = set()
    for node in ast.walk(ast.parse(source, filename)):
        if isinstance(node, ast.ImportFrom) and node.names[0].name == "*":
            module = importlib.import_module(node.module)
            names.update(getattr(module, "__all__", [name for name in vars(module) if name[0] != "_"]))
    return names


def undefined_names(source, filename="<source>"):
    """Return ``(function, name)`` for every undefined name of ``source``.

    These are the names that are looked up in the module and are neither defined there nor builtins."""
    module = symtable.symtable(source, filename, "exec")
    defined = _OF_A_MODULE | {symbol.get_name() for symbol in module.get_symbols()
                              if symbol.is_assigned() or symbol.is_imported() or symbol.is_namespace()}
    defined |= _star_imported(source, filename)
    tables = [module]
    for table in tables:                                     # the list grows while it is traversed
        tables.extend(table.get_children())
        if table is not module:                              # a ``global x; x = ...`` inside a function
            defined |= {symbol.get_name() for symbol in table.get_symbols()
                        if symbol.is_declared_global() and symbol.is_assigned()}
    return [(table.get_name(), symbol.get_name()) for table in tables for symbol in table.get_symbols()
            if symbol.is_referenced() and (table is module or symbol.is_global())
            and symbol.get_name() not in defined and not hasattr(builtins, symbol.get_name())]


def _python_files():
    """Return the files tracked by git, or all files if the tree is an export without git.

    An untracked script in ``dev/`` belongs to whoever keeps it there."""
    try:
        listed = subprocess.run(["git", "ls-files", "*.py"], cwd=_ROOT, capture_output=True, text=True,
                                check=True).stdout.splitlines()
    except (OSError, subprocess.CalledProcessError):
        listed = []
    if not listed:
        listed = [os.path.relpath(os.path.join(folder, name), _ROOT)
                  for folder, _, names in os.walk(_ROOT) for name in names if name.endswith(".py")]
    return sorted(path for path in listed if os.path.isfile(os.path.join(_ROOT, path)))


def test_check_finds_undefined_name():
    source = (
        "import os\n"
        "LIMIT = 3\n"
        "def run(args):\n"
        "    total = [LIMIT + len(args) for _ in range(2)]\n"
        "    def inner():\n"
        "        return total, os.sep, gone\n"
        "    class Kept:\n"
        "        value = also_gone\n"
        "    return inner, Kept, __file__\n"
        "def count():\n"
        "    global seen\n"
        "    seen = 1\n"
        "print(seen, run, missing)\n")
    assert sorted(undefined_names(source)) == [("Kept", "also_gone"), ("inner", "gone"), ("top", "missing")]


def test_check_resolves_star_imports():
    source = (
        "from openmm import *\n"
        "from protonica import *\n"
        "def run():\n"
        "    return CpHSimulation, DATA_DIR, replica_exchange, kelvin\n"
        "print(run, Platform, _openmm)\n")
    # A star import brings no name that starts with an underscore, and from protonica only the names
    # in its __all__.
    assert sorted(undefined_names(source)) == [("run", "kelvin"), ("run", "replica_exchange"), ("top", "_openmm")]


def test_every_name_read_in_a_file_is_defined():
    files = _python_files()
    for expected in ("protonica/titration.py", "tools/ff19sb/make_ff19sb_constph.py",
                     "examples/anniversary_hewl/run_hewl.py"):
        assert expected in files
    undefined = []
    for path in files:
        with open(os.path.join(_ROOT, path), encoding="utf-8") as handle:
            undefined += [f"{path}: {name!r}, read in {where}"
                          for where, name in undefined_names(handle.read(), path)]
    if undefined:
        pytest.fail("names that nothing defines:\n" + "\n".join(undefined))

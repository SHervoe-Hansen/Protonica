"""
Every name that the repository's Python files read is one that something defines.

The scripts under ``examples/`` run for hours, and no test runs them from end to end. A variable that a
change took away and a later line still reads is a ``NameError`` in the middle of such a run. (It happened.)
The symbol table of a file knows such a name without running the file.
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
    """The names that the ``from ... import *`` lines of ``source`` bring, as Python brings them."""
    names = set()
    for node in ast.walk(ast.parse(source, filename)):
        if isinstance(node, ast.ImportFrom) and node.names[0].name == "*":
            module = importlib.import_module(node.module)
            names.update(getattr(module, "__all__", [name for name in vars(module) if name[0] != "_"]))
    return names


def undefined_names(source, filename="<source>"):
    """``(function, name)`` for every name of ``source`` that is looked up in the module and is
    neither one of the module's own nor a builtin."""
    module = symtable.symtable(source, filename, "exec")
    defined = _OF_A_MODULE | {symbol.get_name() for symbol in module.get_symbols()
                              if symbol.is_assigned() or symbol.is_imported() or symbol.is_namespace()}
    defined |= _star_imported(source, filename)
    tables = [module]
    for table in tables:                                     # (grows while it is walked)
        tables.extend(table.get_children())
        if table is not module:                              # `global x; x = ...` in a function
            defined |= {symbol.get_name() for symbol in table.get_symbols()
                        if symbol.is_declared_global() and symbol.is_assigned()}
    return [(table.get_name(), symbol.get_name()) for table in tables for symbol in table.get_symbols()
            if symbol.is_referenced() and (table is module or symbol.is_global())
            and symbol.get_name() not in defined and not hasattr(builtins, symbol.get_name())]


def _python_files():
    """The files git tracks, or all there are where the tree is an export without git. (A script
    that somebody keeps in ``dev/`` without tracking it is that person's own.)"""
    try:
        listed = subprocess.run(["git", "ls-files", "*.py"], cwd=_ROOT, capture_output=True, text=True,
                                check=True).stdout.splitlines()
    except (OSError, subprocess.CalledProcessError):
        listed = []
    if not listed:
        listed = [os.path.relpath(os.path.join(folder, name), _ROOT)
                  for folder, _, names in os.walk(_ROOT) for name in names if name.endswith(".py")]
    return sorted(path for path in listed if os.path.isfile(os.path.join(_ROOT, path)))


def test_the_check_sees_a_name_that_nothing_defines():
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


def test_the_check_knows_what_a_star_import_brings():
    source = (
        "from openmm import *\n"
        "from protonica import *\n"
        "def run():\n"
        "    return CpHSimulation, DATA_DIR, replica_exchange, kelvin\n"
        "print(run, Platform, _openmm)\n")
    # Python brings no name that starts with an underscore, and of protonica only what its __all__ lists.
    assert sorted(undefined_names(source)) == [("run", "kelvin"), ("run", "replica_exchange"), ("top", "_openmm")]


def test_every_name_a_file_reads_is_defined():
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

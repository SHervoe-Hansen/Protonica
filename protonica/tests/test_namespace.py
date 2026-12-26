"""
The top level of the package: the names a script imports from ``protonica``, by name or with a star, which
are loaded when they are asked for.
"""
import ast
import importlib
import pathlib
import re
import subprocess
import sys

import openmm
import openmm.app
import openmm.unit
import pytest

import protonica

ROOT = pathlib.Path(protonica.__file__).resolve().parent.parent


def test_a_star_gives_what_a_script_needs():
    names = {}
    exec("from protonica import *", names)
    del names["__builtins__"]
    # (Not the version, and not the hybrid engine, which is legacy.)
    assert sorted(names) == [
        "CpHForceField", "CpHModeller", "CpHSimulation", "DATA_DIR", "FrameLogReporter", "InherentPKaPrescreen",
        "MoveSet", "NCMCEngine", "PHReplicaExchange", "ProtonationReporter", "ReferenceEnergies", "TitrationCurves",
        "replicaPlatform"]


@pytest.mark.parametrize("name", [name for name in protonica.__all__ if name != "DATA_DIR"])
def test_a_name_is_what_its_module_defines(name):
    module = importlib.import_module(f"protonica.{protonica._MODULES[name]}")
    assert getattr(protonica, name) is getattr(module, name)
    assert getattr(protonica, name).__module__ == module.__name__


def test_the_lists_of_names_agree():
    """What a star gives, the modules that the names are loaded from, and what an editor reads."""
    assert sorted(protonica.__all__) == sorted([*protonica._MODULES, "DATA_DIR"])
    (block,) = [node for node in ast.parse(pathlib.Path(protonica.__file__).read_text()).body if isinstance(node, ast.If)]
    assert {alias.name: node.module for node in block.body for alias in node.names} == protonica._MODULES


@pytest.mark.parametrize("module", [openmm, openmm.app, openmm.unit], ids=lambda module: module.__name__)
def test_a_star_replaces_no_name_of_openmm(module):
    assert not set(protonica.__all__) & set(dir(module))


def test_the_package_alone_loads_neither_openmm_nor_numpy():
    script = ("import sys, protonica\n"
              "assert {'CpHSimulation', '__version__'} <= set(dir(protonica))\n"
              "assert protonica.DATA_DIR.is_dir() and protonica.__version__\n"
              "assert not {'openmm', 'numpy'} & set(sys.modules)\n"
              "protonica.CpHSimulation\n"
              "assert 'openmm' in sys.modules and 'CpHSimulation' in vars(protonica)\n"
              "print(protonica.__file__)\n")
    run = subprocess.run([sys.executable, "-c", script], cwd=ROOT, capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    assert run.stdout.strip() == protonica.__file__


@pytest.mark.parametrize("missing, told", [("openmm", "Protonica needs OpenMM, .*mamba install"),
                                           ("protonica.modeller", "import of protonica.modeller halted")])
def test_a_missing_openmm_is_told_with_how_to_install_it(missing, told):
    # pip does not install it with the package. (None stands for a module that cannot be imported.)
    script = f"import sys\nsys.modules[{missing!r}] = None\nimport protonica\nfrom protonica import *\n"
    run = subprocess.run([sys.executable, "-c", script], cwd=ROOT, capture_output=True, text=True)
    assert run.returncode == 1 and re.match(f"ModuleNotFoundError: {told}", run.stderr.splitlines()[-1]), run.stderr


def test_a_name_that_is_not_there_is_told_as_of_any_module():
    with pytest.raises(AttributeError, match="module 'protonica' has no attribute 'Simulation'"):
        protonica.Simulation
    with pytest.raises(ImportError, match="cannot import name 'HybridGBEngine' from 'protonica'"):
        from protonica import HybridGBEngine  # noqa: F401
    from protonica import hybrid                    # a module is imported from it as before
    assert hybrid.HybridGBEngine.__module__ == "protonica.hybrid"

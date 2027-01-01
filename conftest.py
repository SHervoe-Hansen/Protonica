"""
Start every test with the same random numbers.

Two things use Python's random number generator, which has a different seed in every process.
``Modeller.addHydrogens`` starts each hydrogen at a random position next to its atom. A move also
draws its random numbers from this generator if it is not given another one. This file sets the same
seed before each fixture and each test. A test therefore sees the same numbers every time, alone or
after other tests, and a test that fails will fail again.

A test that needs many random draws sets the seed itself before each draw, and it names the seed
when it fails (see ``test_hydrogen_placement.py``). A simulation has its own generator, so give it a
``seed=``.

The file is in the root folder and not next to the tests. Before a fixture that is used for the
whole session, pytest calls only the hooks in the root folder.
"""
import random

import pytest


@pytest.hookimpl(tryfirst=True)
def pytest_fixture_setup():
    random.seed(0)


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_call():
    random.seed(0)

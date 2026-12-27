"""
Every test starts from the same random numbers.

``Modeller.addHydrogens`` starts a hydrogen at a random place beside its atom, and a move that is given no generator draws a
random one: both from Python's own generator, which starts somewhere else in every process. Here it starts from the same number
before each fixture and each test, so that a test sees the same numbers whenever it runs, alone or after others, and one that
fails fails again. A test that has to see many draws seeds the generator itself, once for each, and names the seed when it
fails (``test_hydrogen_placement.py``). A simulation has a generator of its own: give it a ``seed=``.

(The file is here and not beside the tests because pytest asks only this one before a fixture of the whole session.)
"""
import random

import pytest


@pytest.hookimpl(tryfirst=True)
def pytest_fixture_setup():
    random.seed(0)


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_call():
    random.seed(0)

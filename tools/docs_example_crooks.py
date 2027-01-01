"""
Draw the figures for the guide page on testing the switch, and print the numbers that it quotes.

The figures are docs/_static/crooks-example.png and docs/_static/crooks-too-early.png. The system is
taken from the tests. It is a charge that changes in a harmonic well next to a fixed charge. Its
free energy is known exactly, because it can be calculated as an integral. Run the script with::

    PYTHONPATH=. python tools/docs_example_crooks.py
"""
from pathlib import Path

from protonica.calibration import crooksTest, scanSwitch
from protonica.ncmc import NCMCEngine
from protonica.tests.test_calibration_switching import _chargeInAWell, _exact

STATIC = Path(__file__).resolve().parent.parent / "docs" / "_static"
SAMPLING = {"chains": 8, "numSamples": 200, "sampleInterval": 100, "equilibrationSteps": 1000}

print(f"exact: {_exact():.2f} kJ/mol")
for name, title, sampling in (("crooks-example.png", "A charge in a well, from equilibrium", SAMPLING),
                              ("crooks-too-early.png", "The same switch, begun too early", {**SAMPLING, "sampleInterval": 1, "equilibrationSteps": 0})):
    works = crooksTest(_chargeInAWell(10), 0, 1, **sampling)
    works.printReport()
    works.plot(str(STATIC / name), title)
engines = {f"{2 * steps} steps": NCMCEngine(perturbationSteps=steps, propagationSteps=2) for steps in (5, 20, 80)}
scanSwitch(lambda engine: _chargeInAWell(engine.perturbationSteps), engines, 0, 1, **{**SAMPLING, "numSamples": 25}, titrationInterval=50)

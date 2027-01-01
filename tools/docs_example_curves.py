"""
Draw the figure of the user guide that shows the output of TitrationCurves.plot().

The figure is docs/_static/titration-curves-example.png. Its records are made up. For each site and
pH, they come from a two-state Markov chain. The equilibrium of this chain is a Hill curve with the
pKa and the Hill coefficient that are given below. Run the script again when plot() changes::

    PYTHONPATH=. python tools/docs_example_curves.py
"""
import random
import tempfile
from pathlib import Path

from protonica import TitrationCurves
from protonica.io import PROTONATION_LOG_FORMAT, CpHMDLogWriter

# Name, number, pKa, Hill coefficient, protonated states and deprotonated states of each site.
SITES = [("AS4", 12, 3.4, 0.9, [1, 2, 3, 4], [0]), ("GL4", 27, 5.2, 0.8, [1, 2, 3, 4], [0]),
         ("HIP", 41, 6.3, 1.0, [0], [1, 2]), ("TYR", 63, 10.2, 1.0, [0], [1])]
PH_VALUES = range(1, 10)
RECORDS, ACCEPTED = 1500, 0.15                      # records per pH, and acceptance rate at the pKa

random.seed(12)
with tempfile.TemporaryDirectory() as folder:
    header = {"format": PROTONATION_LOG_FORMAT, "system_name": "made up", "temperature_K": 298.15, "ionic_strength_M": 0.0,
              "residues": {str(k): {"name": name, "chain": "A", "resSeq": number, "possible_states": sorted(up + down)}
                           for k, (name, number, _, _, up, down) in enumerate(SITES)}}
    for pH in PH_VALUES:
        fractions = [1 / (1 + 10 ** (n * (pH - pKa))) for _, _, pKa, n, _, _ in SITES]
        protonated = [random.random() < f for f in fractions]
        with CpHMDLogWriter.create(f"{folder}/{pH}.pro", header, sync=False) as log:
            for record in range(1, RECORDS + 1):
                for k, f in enumerate(fractions):
                    leave = (1 - f if protonated[k] else f) * 2 * ACCEPTED
                    if random.random() < leave:
                        protonated[k] = not protonated[k]
                states = [random.choice(up if p else down) for p, (*_, up, down) in zip(protonated, SITES)]
                log.append(step=1000 * record, time=2.0 * record, pH=float(pH), states=states)
    curves = TitrationCurves.fromLogs(f"{folder}/*.pro")
curves.printTable()
picture = Path(__file__).resolve().parent.parent / "docs" / "_static" / "titration-curves-example.png"
curves.plot(str(picture), title="Titration curves (made-up records)", columns=2)
print(f"wrote {picture}")

# Model-compound titration

*A Protonica example ([more examples](../README.md)).*

The shortest constant-pH script: one residue between two caps (`ACE-<residue>-NME`) in a box of water, at its
pKa. There it holds its proton half of the time, so the protonated fraction that the script prints at its end
should be about one half.

```bash
python titrate_model_compound.py
```

Set the residue (`ASP`, `CYS`, `GLU`, `HIS`, `LYS` or `TYR`) and the pH at the top of
[`titrate_model_compound.py`](titrate_model_compound.py). The rest is an OpenMM script, to be read from top to
bottom: the structure with its hydrogens and water, the system, the integrator, the simulation, and a reporter
that records the protonation states in `states.pro`.

A run this short scatters around one half. The reference energies that come with Protonica were validated to
within 0.02 pKa with much longer ones. (Histidine can lose its proton at two places, and is half protonated at the
pKa of both together, 6.4.) To put a table of your own to this test, all compounds at once and with the errors,
take `protonica.calibration.validateReferenceEnergies()`.

For a titration curve, run it at several pH values, with a log of its own for each, and fit them all with one
command: `protonica analyze "states_pH_*.pro"`.

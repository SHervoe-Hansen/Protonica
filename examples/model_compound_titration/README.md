# Model-compound titration

*A Protonica example ([more examples](../README.md)).*

This is the shortest constant-pH calculation in Protonica. It titrates a single capped model compound
(`ACE-<residue>-NME`) at the pH where the residue is half protonated (its model-compound pKa; for
histidine the macroscopic pKa of its two channels), where the calibrated reference energies supplied
with the package give a protonated fraction of about one half.

Choose the residue (`ASP`, `CYS`, `GLU`, `HIS`, `LYS` or `TYR`) and the engine (`ncmc` or `hybrid`)
at the top of [`titrate_model_compound.py`](titrate_model_compound.py), and run it:

```bash
python titrate_model_compound.py
```

The script builds the solvated model compound in a single call to `build_solvated_model_compound`,
relaxing its density at 1 bar as the reference energies were calibrated, writes the sampled protonation
states to `protonation_data_ACE-<residue>-NME.pro`, and prints the protonated fraction with its block
error (via `protonica.analysis`). Short runs scatter around one half; the shipped values were validated
to within 0.02 pKa with much longer ones.

# Model-compound titration

*A Protonica example ([more examples](../README.md)).*

This is the shortest constant-pH calculation in Protonica. It titrates a single capped model compound
(`ACE-<residue>-NME`) at a pH equal to the residue's model-compound pKa, at which the calibrated
ΔG_ref supplied with the package gives a protonated population of roughly one half.

Select the residue by editing the `residue` variable at the top of
[`titrate_model_compound.py`](titrate_model_compound.py) into one of `ASP`, `CYS`, `GLU`, `HIS`, `LYS`,
or `TYR`, and run it:

```bash
python titrate_model_compound.py
```

The script builds the solvated model compound in a single call to `build_solvated_model_compound`, and
writes the sampled protonation states to `protonation_data_ACE-<residue>-NME.pro`.

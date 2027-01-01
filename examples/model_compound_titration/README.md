# Model-compound titration

*A Protonica example ([more examples](../README.md)).*

This is the shortest constant-pH script. It simulates one residue between two caps (`ACE-<residue>-NME`) in a
box of water, at the pKa of the residue. At this pH, the residue has its proton half of the time. The protonated
fraction that the script prints at the end should therefore be about one half.

```bash
python titrate_model_compound.py
```

Set the residue (`ASP`, `CYS`, `GLU`, `HIS`, `LYS` or `TYR`) and the pH at the top of
[`titrate_model_compound.py`](titrate_model_compound.py). The rest is an OpenMM script that you can read from
top to bottom. It builds the structure with its hydrogens and water, then the system, the integrator and the
simulation. A reporter records the protonation states in `states.pro`.

The result of such a short run scatters around one half. With much longer runs, the reference energies of
amber10, which this script uses, were validated to within 0.05 pKa units. Histidine can lose its proton at two
places. It is half protonated at pH 6.4, which is the pKa of both places together.

If you have a table of your own, you can test it in the same way with
`protonica.calibration.validateReferenceEnergies()`. This function titrates all compounds in one call and also
gives the errors.

To get a titration curve, run the script at several pH values and write a separate log for each of them. One
command then fits them all: `protonica analyze "states_pH_*.pro"`.

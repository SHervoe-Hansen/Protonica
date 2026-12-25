# HEWL titration

*Protonica's 2026 anniversary system, the first year ([the tradition](../README.md)).*

Hen egg-white lysozyme (PDB `4LYT`) is a long-standing test case for constant-pH methods: it carries
19 titratable side chains whose experimental pKa are well characterized. The scripts in this folder
titrate the entire protein as a series of independent simulations spanning pH 0–10, and recover the
per-residue pKa from the resulting protonation logs.

## The flow

The calculation proceeds in two steps: run the protein at each pH, then extract the pKa from the
resulting logs. The reference energies (`dG_ref`) that set each residue's intrinsic pKa are supplied
with Protonica, already calibrated for the amber10/TIP3P force field used here, so the titration is
quantitative without a separate calibration step; substituting your own calibration is described in
the notes below.

**1. Run HEWL at each pH.** One independent simulation is run per pH value. Set the pH near the top of
`run_hewl.py` (or supply it through the `$PH` environment variable) and run the script in this folder, where
it finds the structure; each run writes its sampled protonation states to `protonation_data_pH_<pH>.pro`:

```bash
# a single pH: edit `pH` at the top of run_hewl.py, or set $PH
python run_hewl.py
PH=3.0 python run_hewl.py

# the whole pH 0..10 sweep, sequentially (local)
for PH in $(seq 0 10); do PH=$PH python run_hewl.py; done
```

On a cluster, one pH can be run per node or GPU by mapping the job's task index to `$PH` in the submit
script.

**2. Analyze.** Titration curves and fitted pKa for all 18 sites:

```bash
python analyze_hewl.py            # add --results-dir <dir> if you ran step 1 elsewhere
```

→ `hewl_titration.csv`, `hewl_pka.json`, and `hewl_titration_curves.png` (the plot needs
`matplotlib`; the CSV and JSON are always written), together with a pKa table set against the
experimental reference.

## Notes

- The reference energies are supplied with Protonica, calibrated for the amber10/TIP3P force field
  (`protonica/data/reference_energies/amber10_tip3p/charge_accumulation.json`), so the recovered pKa are
  quantitative with no additional setup. To substitute your own, whether from a longer calibration or
  for a different force field or water model, generate a table with `dev/calibration/run_calibration.py` and
  pass it to the simulation in `run_hewl.py`: `CpHSimulation(..., referenceEnergies="reference_energies.json")`.
- The 18 titratable sites (7 Asp, 2 Glu, 1 His, 5 Lys, 3 Tyr) are located automatically; the eight
  disulfide-bonded cysteines are excluded, and so is Lys1, at the N-terminus, whose side chain Protonica
  has no states for (it stays charged, as do the termini, which are not treated as titratable). The
  logs shipped here (`protonation_data_pH_*.pro`, `hewl-pH*.o*`) predate that exclusion: they titrate
  Lys1 as a 19th site with the in-chain lysine's states, which left it with a charge of +1.43 or +0.43
  instead of +2 or +1. Rerun the example to reproduce it with the current code.
- `4LYT_cphmd.pdb` uses the AMBER constant-pH residue names (`AS4`, `GL4`, `HIP`). OpenMM's `PDBFile` does not
  know the first two and leaves such residues without bonds; `CpHModeller` gives them theirs. A structure with
  the usual names (`ASP`, `GLU`, `HIS`) works as well: `addTitratableHydrogens` renames what it titrates.
- The experimental reference pKa in `REFERENCE_PKA` (`analyze_hewl.py`) are approximate literature
  values from NMR titration studies, and should be confirmed against your preferred source.
- Because all 18 sites are attempted every sweep, a converged run is computationally demanding
  (several GPU-hours per pH). Look at the acceptance rate reported at the end of a run, and adjust the
  sweep and MD-step counts at the top of `run_hewl.py` (`productionSweeps`, `equilibrationSweeps`,
  `titrationInterval`) accordingly.

## Files

| file | what |
|------|------|
| `4LYT_cphmd.pdb`     | the HEWL structure (AMBER constant-pH residue names) |
| `run_hewl.py`        | constant-pH MD at one pH → protonation log (`.pro`) |
| `analyze_hewl.py`    | titration curves + Hill-fit pKa across the pH sweep |

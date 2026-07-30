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
`run_hewl.py` (or supply it through the `$PH` environment variable) and run the script; each run
writes its sampled protonation states to `protonation_data_pH_<pH>.pro`:

```bash
# a single pH: edit `pH` at the top of run_hewl.py, or set $PH
python run_hewl.py
PH=3.0 python run_hewl.py

# the whole pH 0..10 sweep, sequentially (local)
for PH in $(seq 0 10); do PH=$PH python run_hewl.py; done
```

On a cluster, one pH can be run per node or GPU by mapping the job's task index to `$PH` in the submit
script.

**2. Analyze.** Titration curves and fitted pKa for all 19 sites:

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
  for a different force field or water model, generate a `reference_energies.json` with
  `dev/run_calibration.py` and place it next to `run_hewl.py`, where it overrides the shipped values
  (the script reports which set it used).
- The 19 titratable sites (7 Asp, 2 Glu, 1 His, 6 Lys, 3 Tyr) are located automatically; the eight
  disulfide-bonded cysteines are excluded, and the N- and C-termini are not yet treated as titratable.
- `4LYT_cphmd.pdb` uses the AMBER constant-pH residue names. On loading, `run_hewl.py` renames
  `AS4→ASP` and `GL4→GLU` so that OpenMM can bond the chain; the builder then restores the original
  names and adds the titratable protons.
- The experimental reference pKa in `REFERENCE_PKA` (`analyze_hewl.py`) are approximate literature
  values from NMR titration studies, and should be confirmed against your preferred source.
- Because all 19 sites are attempted every sweep, a converged run is computationally demanding
  (several GPU-hours per pH). Monitor the acceptance rate reported during the run, and adjust the
  sweep and MD-step counts at the top of `run_hewl.py` (`production_sweeps`, `equilibration_sweeps`,
  `md_steps_per_sweep`) accordingly.

## Files

| file | what |
|------|------|
| `4LYT_cphmd.pdb`     | the HEWL structure (AMBER constant-pH residue names) |
| `run_hewl.py`        | constant-pH MD at one pH → protonation log (`.pro`) |
| `analyze_hewl.py`    | titration curves + Hill-fit pKa across the pH sweep |

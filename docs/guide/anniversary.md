# Anniversary systems

The folder `examples/` contains the *anniversary systems* of Protonica. Every year, on the birthday of the
project, a new system is simulated with the latest code. This tests new features and shows what can be improved.
Each system has its own folder `examples/anniversary_<system>/`, with its scripts and a README.

## Year one (2026): HEWL titration

Hen egg-white lysozyme (HEWL, PDB `4LYT`) is a classic test system for constant-pH methods. It has 19 titratable
side chains, and their experimental pKa values are well characterized. The example titrates 18 of them from pH 0
to 10 in independent simulations and determines their pKa values. The remaining one, Lys1 at the N-terminus,
stays charged, because Protonica has no protonation states for the side chain of a residue at a chain end.

The bundled reference energies $\Delta G_\text{ref}$ are calibrated for the force field used here,
amber10/TIP3P, so you do not need a calibration of your own. {doc}`calibration` describes how to calibrate
another force field. The example has two steps:

1. **Run** one independent simulation for each pH, in the folder of the example. Set the `pH` at the top of the
   script or with the environment variable `$PH`. Each run writes `protonation_data_pH_<pH>.pro`:

   ```bash
   cd examples/anniversary_hewl
   PH=7 python run_hewl.py
   ```

   If a job was stopped, run the script again. It continues where the job stopped.

2. **Analyze** the results. The script fits a Hill titration curve for each site and compares the pKa values
   with experiment:

   ```bash
   python analyze_hewl.py
   ```

   This writes `hewl_titration.csv`, `hewl_pka.json`, and `hewl_titration_curves.png`.

The pH of the curves is about 0.7 lower than that of the runs. The analysis corrects the pH for the part of the
box that the protein takes up. {ref}`protein-box-offset` explains why this is necessary.

All details are in `examples/anniversary_hewl/README.md`.

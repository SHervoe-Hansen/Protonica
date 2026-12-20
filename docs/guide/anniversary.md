# Anniversary systems

The `examples/` tree holds Protonica's *anniversary systems*. Every year, on the project's birthday, a
new system is put through the latest code in order to exercise new features and to identify what can be
improved. Each system resides in its own self-contained `examples/anniversary_<system>/` folder with its
own scripts and README.

## Year one (2026): HEWL titration

Hen egg-white lysozyme (HEWL, PDB `4LYT`) is a classic constant-pH proving ground, with 19 titratable
side chains and well-characterized experimental pKa. The run titrates 18 of them across pH 0 to 10 as
independent simulations and recovers the pKa; Lys1, at the N-terminus, stays charged, as Protonica has no
protonation states for the side chain of a chain-terminal residue.

The reference energies $\Delta G_\text{ref}$ ship calibrated for the amber10/TIP3P force field used
here, so no separate calibration step is required. Calibrating for another force field is described in
{doc}`calibration`. The flow is then two steps:

1. **Run** one independent simulation per pH. Set the `pH` at the top of the script, or through the
   `$PH` environment variable, and run it once per pH. Each run writes
   `protonation_data_pH_<pH>.pro` to the working directory:

   ```bash
   PH=7 python examples/anniversary_hewl/run_hewl.py
   ```

2. **Analyze** by fitting a Hill titration curve per site and comparing with experiment:

   ```bash
   python examples/anniversary_hewl/analyze_hewl.py
   ```

   This writes `hewl_titration.csv`, `hewl_pka.json`, and `hewl_titration_curves.png`.

See `examples/anniversary_hewl/README.md` for the full details, including how the AMBER constant-pH
residue names (`AS4` and `GL4`) are normalized so that OpenMM can bond the chain.

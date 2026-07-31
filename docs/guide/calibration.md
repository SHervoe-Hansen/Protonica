# Calibrating reference free energies

```{note}
The workflow and rationale are in place; step-by-step numbers and convergence diagnostics are still
to be filled in.
```

Every titratable proton carries a **reference free energy** $\Delta G_\text{ref}$: the free energy
of (de)protonating the *model compound* (a capped single residue) in bulk solvent. It is the
environmental term that, together with the experimental model-compound pKa, anchors the acceptance
criterion (see {doc}`../theory/acceptance-criterion`). Protonica ships $\Delta G_\text{ref}$
calibrated for the amber10/TIP3P combination in `protonica/data/reference_energies/`, so runs that
use it are quantitative as delivered. For any other force field or water model, calibration produces
the values fitted to that explicit-solvent model.

Why a new model cannot skip it: $\Delta G_\text{ref}$ is *solvent-model-specific*. The AMBER `cpin`
constant-pH energies are calibrated for implicit (GB) solvent and do **not** transfer to an explicit
water model. Charges and proton counts are force-field quantities and *do* transfer; the reference
free energies do not.

## The idea

Calibrate $\Delta G_\text{ref}$ so that, at `pH = pKa`, the model compound sits at 50% protonated.
Because the (de)protonation is a pure **charge** transformation (sigma and epsilon are identical
across states, since the dummy protons are charge-free point sites), the reference free energy is the
clean electrostatic *charging* free energy along the same linear-charge path the NCMC switch drives.
It is estimated with a dependency-free BAR / MBAR implementation over $\lambda$ windows.

## Running it

The calibration driver lives in `dev/run_calibration.py`. It builds each solvated model compound,
runs the $\lambda$-window charging free energy, combines the carboxylate microstates, and writes a
`reference_energies.json`:

```bash
python dev/run_calibration.py --all --protocol production \
    --combine --output reference_energies.json
```

Then point any constant-pH run at the calibrated file:

```bash
python dev/run_validation.py --all --reference-energies reference_energies.json
```

or, in the API, inject it into `sim.titration.gref_map` before running.

```{seealso}
The theory: {doc}`../theory/dgref-calibration`. The end-to-end example that consumes the calibrated
values: {doc}`anniversary`.
```

<!-- TODO: per-residue lambda schedules, bootstrap CIs, the OD1/OD2 symmetry QC gate, worked numbers. -->

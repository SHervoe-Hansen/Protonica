# Calibrating reference free energies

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

The calibration driver lives in `dev/run_calibration.py` (a maintainer tool, not part of the
installed package); the full workflow, including the sampling presets, the carboxylate microstate
combination, the one-GPU-per-node job array, and validation, is documented in `dev/README.md`. In
brief, it builds each solvated model compound, runs the $\lambda$-window charging free energy,
Boltzmann-combines the carboxylate microstates, and writes a reference-energy JSON:

```bash
python dev/run_calibration.py --all --protocol production --output reference_energies.json
```

Validate the result by titrating each model compound at `pH = pKa` (a correct $\Delta G_\text{ref}$
gives ~50% protonated):

```bash
python dev/run_validation.py --all --reference-energies reference_energies.json
```

or, in the API, inject it into `sim.titration.gref_map` before running.

```{seealso}
The theory: {doc}`../theory/dgref-calibration`. The end-to-end example that consumes the calibrated
values: {doc}`anniversary`.
```

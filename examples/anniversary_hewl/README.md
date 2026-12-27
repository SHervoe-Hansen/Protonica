# HEWL titration

*The anniversary system of Protonica for 2026, the first year ([about these systems](../README.md)).*

Hen egg-white lysozyme (HEWL, PDB `4LYT`) is a classic test system for constant-pH methods. It has 19 titratable
side chains, and their experimental pKa values are well characterized. The scripts in this folder titrate the
whole protein in independent simulations from pH 0 to 10. They then determine the pKa of each residue from the
protonation logs.

## The two steps

First you simulate the protein at each pH, and then you calculate the pKa values from the logs. You do not need
to calibrate anything first. The reference energies (`dG_ref`), which set the intrinsic pKa of each residue,
come with Protonica. They are calibrated for the force field that is used here, amber10/TIP3P. The notes below
describe how to use your own.

**1. Run HEWL at each pH.** Each pH value has its own independent simulation. Set the pH near the top of
`run_hewl.py`, or with the environment variable `$PH`. Run the script in this folder, because it reads the
structure from there. Each run writes its protonation states to `protonation_data_pH_<pH>.pro`:

```bash
# a single pH (edit `pH` at the top of run_hewl.py, or set $PH)
python run_hewl.py
PH=3.0 python run_hewl.py

# all pH values from 0 to 10, one after the other on this machine
for PH in $(seq 0 10); do PH=$PH python run_hewl.py; done
```

On a cluster, you can run one pH on each node or GPU. For this, set `$PH` in your submit script from the task
index of the job.

If a job reaches its time limit, run the script again in the same folder and at the same pH. It continues from
`restart_pH_<pH>.xml`, which is written every ten sweeps, and it uses the box of the first job
(`solvated_pH_<pH>.pdb`). The sweeps after the last restart file are then in the log twice, and a warning says
so. This does no harm. To start a new run, use another folder.

**2. Analyze the logs.** This script calculates the titration curves and fits the pKa values of all 18 sites:

```bash
python analyze_hewl.py            # add --results-dir <dir> if step 1 ran elsewhere
```

It prints a table that compares the pKa values with experiment, and it always writes `hewl_titration.csv` and
`hewl_pka.json`. If `matplotlib` is installed, it also draws `hewl_titration_curves.png`.

In explicit water, a protein titrates as if the pH were lower than the one that you set. The difference depends
on how much of the box is water. In the box of this example it is about 0.7. The analysis corrects the pKa
values for this, so you can compare them with experiment, and a line below the table says so. The page on net
charge in the user guide (`docs/guide/net-charge.md`) explains the reason. Older logs do not contain the offset,
so you have to give it yourself: `protonica analyze "protonation_data_pH_*.pro" --box-offset 0.7`.

## Notes

- The reference energies for amber10/TIP3P are in the file
  `protonica/data/reference_energies/amber10_tip3p/charge_accumulation.json`. You can also use your own, for
  example from a longer calibration or for another force field or water model. To do this, make a table with
  `protonica calibrate` (see the page on calibration in the user guide, `docs/guide/calibration.md`). Then pass
  it to the simulation in `run_hewl.py`: `CpHSimulation(..., referenceEnergies="reference_energies.json")`.
- The 18 titratable sites (7 Asp, 2 Glu, 1 His, 5 Lys, 3 Tyr) are found automatically. The eight cysteines are
  left out because they form disulfide bonds. Lys1 at the N-terminus is also left out, because Protonica has no
  protonation states for its side chain. It stays charged. The termini stay charged as well, because they do not
  titrate in this example.
- `4LYT_cphmd.pdb` uses the constant-pH residue names of Amber (`AS4`, `GL4`, `HIP`). The class `PDBFile` of
  OpenMM does not know the first two and leaves these residues without bonds. `CpHModeller` adds the missing
  bonds. A structure with the usual names (`ASP`, `GLU`, `HIS`) works as well, because `addTitratableHydrogens`
  renames the residues that it titrates.
- The experimental pKa values are in `REFERENCE_PKA` in `analyze_hewl.py`. Those of the acids and His15 were
  measured by NMR (Webb et al., *Proteins* 2011, **79**, 685). Those of the tyrosines are from Kuramitsu and
  Hamaguchi (*J. Biochem.* 1980, **87**, 1215). There are no values for the lysines. They titrate above the last
  pH of these runs, like Tyr20 and Tyr53, and a pKa that is fitted there says little.
- Every sweep visits all 18 sites and runs about ten switches of 40 ps. The 2000 sweeps of `run_hewl.py` are
  therefore 0.8 µs of dynamics at each pH, which takes more than a day on a GH200 GPU. For a first test, lower
  `productionSweeps` at the top of the script, and look at the acceptance rate that is printed at the end. You
  can then raise `productionSweeps` and run the script again, which makes the run longer.

## Files

| file | contents |
|------|------|
| `4LYT_cphmd.pdb`     | the HEWL structure (Amber constant-pH residue names) |
| `run_hewl.py`        | constant-pH MD at one pH, which writes the protonation log (`.pro`) |
| `analyze_hewl.py`    | titration curves and Hill-fit pKa values from the logs of all pH values |

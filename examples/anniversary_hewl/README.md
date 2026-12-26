# HEWL titration

*Protonica's 2026 anniversary system, the first year ([the tradition](../README.md)).*

Hen egg-white lysozyme (PDB `4LYT`) is a long-standing test case for constant-pH methods: it carries
19 titratable side chains whose experimental pKa are well characterized. The scripts in this folder
titrate the entire protein as a series of independent simulations spanning pH 0–10, and recover the
per-residue pKa from the resulting protonation logs.

## The flow

The calculation proceeds in two steps: run the protein at each pH, then extract the pKa from the
resulting logs. The reference energies (`dG_ref`) that set each residue's intrinsic pKa are supplied
with Protonica, already calibrated for the amber10/TIP3P force field used here, so no calibration is
needed first; substituting your own is described in the notes below.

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
script. A job that its time limit stops is not lost: run the script again in the same folder, at the same
pH, and it goes on from `restart_pH_<pH>.xml`, which it writes every ten sweeps, in the box of the first job
(`solvated_pH_<pH>.pdb`). The sweeps since the last writing are then in the log twice, as a warning says.
That does no harm. To start afresh, use another folder.

**2. Analyze.** Titration curves and fitted pKa for all 18 sites:

```bash
python analyze_hewl.py            # add --results-dir <dir> if you ran step 1 elsewhere
```

→ `hewl_titration.csv`, `hewl_pka.json`, and `hewl_titration_curves.png` (the plot needs
`matplotlib`; the CSV and JSON are always written), together with a pKa table set against the
experimental reference.

In explicit water, a protein titrates as if the pH were lower than the one that is given, by an amount that depends on how
much of the box is water. In the box of this example it is about 0.7. The analysis corrects the pKa for it, so they can be
compared with experiment, and says so under the table. The user guide's page on net charge (`docs/guide/net-charge.md`) says
why. Logs that were written before Protonica recorded the offset have to be told:
`protonica analyze "protonation_data_pH_*.pro" --box-offset 0.7`.

## Notes

- The reference energies are supplied with Protonica, calibrated for the amber10/TIP3P force field
  (`protonica/data/reference_energies/amber10_tip3p/charge_accumulation.json`). To substitute your own,
  whether from a longer calibration or for a different force field or water model, make a table with
  `protonica calibrate` (the user guide's page on calibration, `docs/guide/calibration.md`) and pass it to the
  simulation in `run_hewl.py`: `CpHSimulation(..., referenceEnergies="reference_energies.json")`.
- The 18 titratable sites (7 Asp, 2 Glu, 1 His, 5 Lys, 3 Tyr) are located automatically; the eight
  disulfide-bonded cysteines are excluded, and so is Lys1, at the N-terminus, whose side chain Protonica
  has no states for (it stays charged, as do the termini, which are not treated as titratable).
- `4LYT_cphmd.pdb` uses the AMBER constant-pH residue names (`AS4`, `GL4`, `HIP`). OpenMM's `PDBFile` does not
  know the first two and leaves such residues without bonds; `CpHModeller` gives them theirs. A structure with
  the usual names (`ASP`, `GLU`, `HIS`) works as well: `addTitratableHydrogens` renames what it titrates.
- The experimental pKa in `REFERENCE_PKA` (`analyze_hewl.py`) are those of Webb et al. (*Proteins* 2011, **79**,
  685), measured by NMR, for the acids and His15, and those of Kuramitsu and Hamaguchi (*J. Biochem.* 1980, **87**,
  1215) for the tyrosines. The lysines are left without one: they titrate above the last pH of these runs, as do Tyr20
  and Tyr53, and a pKa that is fitted out there says little.
- All 18 sites are visited in every sweep, which runs about ten switches of 40 ps. The 2000 sweeps of
  `run_hewl.py` are therefore 0.8 µs of dynamics at each pH, and take more than a day on a GH200 GPU. For a
  first try, lower `productionSweeps` at the top of the script, and look at the acceptance rate that it reports
  at the end. Raise it afterwards and run the script again: the run is made longer.

## Files

| file | what |
|------|------|
| `4LYT_cphmd.pdb`     | the HEWL structure (AMBER constant-pH residue names) |
| `run_hewl.py`        | constant-pH MD at one pH → protonation log (`.pro`) |
| `analyze_hewl.py`    | titration curves + Hill-fit pKa across the pH sweep |

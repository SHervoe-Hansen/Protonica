# Calibrating reference free energies

Every titratable proton carries a *reference free energy* $\Delta G_\text{ref}$, namely the free energy
of (de)protonating the *model compound*, a capped single residue, in bulk solvent. It is the
environmental term that, together with the experimental model-compound pKa, anchors the
{doc}`acceptance criterion <../theory/acceptance-criterion>`. Protonica ships $\Delta G_\text{ref}$
calibrated for the amber10/TIP3P and ff19SB/OPC combinations in `protonica/data/reference_energies/`, so runs
that use them are quantitative as delivered. For any other force field or water model, calibration produces the
values fitted to that explicit-solvent model.

A new model cannot skip this step, because $\Delta G_\text{ref}$ is *solvent-model-specific*. The AMBER
`cpin` constant-pH energies are calibrated for implicit (GB) solvent and do *not* transfer to an
explicit water model. Charges and proton counts are force-field quantities and do transfer, whereas the
reference free energies do not.

## The idea

Calibrate $\Delta G_\text{ref}$ so that, at `pH = pKa`, the model compound sits at 50% protonated.
Because the (de)protonation is a pure *charge* transformation, with sigma and epsilon identical across
states since the dummy protons are charge-free point sites, the reference free energy is the clean
electrostatic *charging* free energy along the same linear-charge path the NCMC switch drives. It is
estimated with a dependency-free BAR and MBAR implementation over $\lambda$ windows.

## Calibrating one compound

Everything the calibration requires is in the installed package, so a `pip install` is sufficient. The
model-compound structures and the constant-pH force field ship as package data under
{data}`protonica.DATA_DIR`. The whole estimate is four calls.

```python
import os
from openmm import app
from openmm import unit as u

from protonica import DATA_DIR
from protonica.cphforcefield import CpHForceField
from protonica.calibration import (
    CalibrationProtocol, build_solvated_model_compound, channel_charging_free_energy, channel_edges,
    channel_microstates, macrostate_charging_free_energy, write_reference_energies,
)

residue = "CYS"          # ASP  CYS  GLU  HIS  LYS  TYR

# 1. Build the capped ACE-X-NME compound, solvated and minimized, in one call.
ff = CpHForceField(os.path.join(DATA_DIR, "amber10-constph.xml"))
sim = build_solvated_model_compound(
    app.PDBFile(os.path.join(DATA_DIR, "pdbs", f"ACE-{residue}-NME.pdb")), ff,
    hydrodef_xml=os.path.join(DATA_DIR, "carboxylprotons.xml"),
    extra_forcefield_files=["tip3p.xml"],
    temperature=298.15 * u.kelvin, minimize=True,
    # Relax the density at 1 bar before sampling, and keep the barostat on through it. What has to
    # match between a calibration and the runs that use it is the DENSITY: the solvation step packs
    # the box a few percent short, which is worth several kJ/mol in every anionic reference energy.
    pressure_bar=1.0, equilibration_steps=50000,
    # Start from a blank table: the estimator never reads it, and the shipped one belongs to the
    # shipped force field, so CpHSimulation refuses it for the states of any other.
    reference_energies={"metadata": {"units": "kJ/mol"}, "residues": {}})

# 2. Resolve the reference channel: which protonated microstates against which deprotonated state.
site = sim.titrationSites[0]
protonated, deprotonated = channel_microstates(site, "default")

# 3. Run the lambda-window charging free energy. These numbers are a converged single estimate;
#    scale production_steps up (and watch the reported overlap) for values you intend to publish.
#    sample_interval is 1 ps at the 2 fs timestep, above the 0.2 to 0.4 ps correlation time of the
#    window-to-window energy difference, so every sample is kept and counts as independent.
protocol = CalibrationProtocol(n_windows=24, equilibration_steps=20000,
                               production_steps=500000, sample_interval=500)
result = macrostate_charging_free_energy(sim, protonated, deprotonated, protocol)

print(f"dG_ref({site.residue_name}) = {result.delta_g:.2f} +/- {result.std:.2f} kJ/mol")
print(f"worst adjacent-window overlap: {result.overlap_min:.3f}")

# 4. Write it in the schema the simulation reads.
write_reference_energies("my_reference_energies.json",
                         {site.residue_name: {"default": result.delta_g}},
                         forcefield="amber10",   # the force field calibrated: label yours with its own name
                         water_model="tip3p", model="charge_accumulation")
```

Two features of that `"default"` channel are worth knowing, because they are what makes the calibration
correct rather than merely plausible.

A protonated carboxylic acid is not one state but four microstates, with the proton on either oxygen in
a syn or anti orientation, and `channel_microstates` returns all of them.
{func}`~protonica.calibration.macrostate_charging_free_energy` then estimates each separately and
Boltzmann-combines them into the macrostate reference energy with propagated error, so Asp and Glu cost
roughly four times as much as Cys. Calibrating a single representative rotamer instead is faster, but it
is biased whenever the rotamers differ in energy.

The combination is the Boltzmann *average*, $k_\mathrm{B}T \ln \frac{1}{N}\sum_i e^{+\Delta G_{\text{ref},i}/k_\mathrm{B}T}$,
and the average rather than the sum is load-bearing: it pairs with a proposal kernel that already
divides the representational degeneracy out, so the stored reference is degeneracy-free and the
degenerate limit returns the single-microstate value unchanged. If you compare one of these numbers
against a macrostate-resolved measurement from elsewhere, add $k_\mathrm{B}T \ln N$ back first. See
{doc}`../theory/dgref-calibration` for the derivation and for what goes wrong when the two halves
disagree.

Histidine has no `"default"` channel at all. It deprotonates through two parallel microscopic channels,
so it requires two calibrations, and the pair is what the titration later selects between:

```python
# with sim (and its site) built from ACE-HIS-NME, i.e. residue = "HIS" in step 1 above
for key in ("HD1", "HE2"):
    protonated, deprotonated = channel_microstates(site, key)
    result = macrostate_charging_free_energy(sim, protonated, deprotonated, protocol)
```

## Chain termini

`ff19SB-constph.xml` also titrates chain termini, and each terminal family (`NTERM`, `NTERM_GLY`,
`NTERM_PRO`, `CTERM`, `CTERM_GLY`, `CTERM_PRO`) needs its own reference energy. Its model compound is one of
Thurlkill's alanine pentapeptides, whose alpha-amino and alpha-carboxyl pKa values (8.0 and 3.67) the
shipped pKa map holds, with the other end capped: `H-AAAAA-NH2.pdb` and `Ac-AAAAA-OH.pdb`, or with glycine
or proline at the titrating end (`H-GAAAA-NH2`, `H-PAAAA-NH2`, `Ac-AAAAG-OH`, `Ac-AAAAP-OH`), all in
`protonica/data/pdbs`. Build it with the terminus as the only site, `titratable_residues=[]` and
`termini=[(0, "N")]` (or `[(5, "C")]` for the C terminus, residue 5 after the acetyl), and file the result
under the site's `reference_key`, which is the family's name rather than the residue template's.

A carboxyl terminus is calibrated like a carboxylate, over its four acid placements. The neutral proline
amine is the reverse case: one protonated state against two deprotonated microstates, the two invertomers
of the nitrogen. `channel_microstates` cannot represent that. {func}`~protonica.calibration.channel_edges`
returns each channel's `(protonated, deprotonated)` edges and the side that holds several microstates, and
{func}`~protonica.calibration.channel_charging_free_energy` runs and combines them. On the deprotonated side
the combination is $-k_\mathrm{B}T \ln \frac{1}{N}\sum_j e^{-\Delta G_j/k_\mathrm{B}T}$, the same
degeneracy-free convention seen from the other end:

```python
# with sim built from H-PAAAA-NH2 and termini=[(0, "N")]
site = sim.titrationSites[0]
edges, side = channel_edges(site, "default")           # [(0, 1), (0, 2)], "deprotonated"
result = channel_charging_free_energy(sim, edges, side, protocol)
write_reference_energies("my_reference_energies.json",
                         {site.reference_key: {"default": result.delta_g}},   # "NTERM_PRO"
                         forcefield="ff19sb", water_model="opc", model="charge_accumulation")
```

For OPC, add `extra_forcefield_files=["amber19/opc.xml"]` and `water_model="tip4pew"`. `addSolvent` places
four-site water with the TIP4P-Ew geometry, and the OPC file supplies its parameters.

## Using and checking the result

Pass the file to the simulation when you build it, as `reference_energies=` of
{class}`~protonica.cphsimulation.CpHSimulation` or of
{func}`~protonica.calibration.build_solvated_model_compound`:

```python
import json

with open("my_reference_energies.json", encoding="utf-8") as fh:
    reference_energies = json.load(fh)
# ... CpHSimulation(..., reference_energies=reference_energies)
```

Without it a simulation loads the shipped table, which `CpHSimulation` refuses, before it touches
the System, for the states of any force field but the shipped one: the file's `forcefield` label
says which force field its numbers belong to. A file placed in
`protonica/data/reference_energies/<forcefield>_<water>/<model>.json` with its own label can also be
selected with the `forcefield_water=` and `reference_model=` arguments of `CpHSimulation`.

Then confirm it by titrating the same compound at `pH = pKa`, where a correct $\Delta G_\text{ref}$
gives approximately 50% protonated (see {doc}`running-cphmd`, and
`examples/model_compound_titration/` for a script that does exactly this). Build and run that titration
in the same ensemble as the calibration, sampling the box rather than holding it fixed at whatever
volume the relaxation happened to end on: a box frozen a percent off the calibration density shifts an
anionic reference energy by more than a kJ/mol, which reads as a calibration error and is not one. A
fraction that sits well off the half-point measures how far the calibration is in error. The free energy that would have given
50/50 is $\Delta G_\text{ref} + RT \ln[f / (1 - f)]$, which is worth quoting with its confidence
interval rather than treating as a pass or a failure.

Judge the estimate itself by the reported uncertainty and by `result.overlap_min`, the worst overlap
between adjacent $\lambda$ windows. A low overlap means neighboring windows barely sample the same
configurations, so the estimate rests on a poorly determined link in the chain. Add windows or lengthen
the sampling rather than trusting the error bar.

## The maintainer route

The drivers that produced the shipped values reside in `dev/`, a maintainer tool deliberately placed
outside the package, so that it is in the source repository but not in a wheel. They wrap the same
library calls shown above with the components that matter only at scale: sampling presets, a TOML
configuration, the one-GPU-per-node job array over the microstates, generated SLURM and PBS array
scripts, the OD1/OD2 symmetry check, and pre-flight guards on the released numbers. `dev/README.md`
documents them.

```bash
python dev/calibration/run_calibration.py --all --protocol production --production
python dev/validation/run_validation.py --all --reference-energies <the file it wrote>
```

For ff19SB, `--termini` adds the six terminal families (on its own, `--termini` runs only those), and
`--forcefield protonica/data/ff19SB-constph.xml --ff-name ff19sb --water opc` selects the force field and
water.

Nothing there is required in order to calibrate for a new force field or water model. It is the
automation around a calculation the package exposes directly.

```{seealso}
The theory is set out in {doc}`../theory/dgref-calibration`. The end-to-end example that consumes the
calibrated values is {doc}`anniversary`.
```

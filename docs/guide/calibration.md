# Calibrating reference free energies

Every titratable proton carries a *reference free energy* $\Delta G_\text{ref}$, namely the free energy
of (de)protonating the *model compound*, a capped single residue, in bulk solvent. It is the
environmental term that, together with the experimental model-compound pKa, anchors the
{doc}`acceptance criterion <../theory/acceptance-criterion>`. Protonica ships $\Delta G_\text{ref}$
calibrated for the amber10/TIP3P and ff19SB/OPC combinations in `protonica/data/reference_energies/`. For any other
force field or water model, calibration produces the values fitted to that explicit-solvent model.

A new model cannot skip this step, because $\Delta G_\text{ref}$ is *solvent-model-specific*. The AMBER
`cpin` constant-pH energies are calibrated for implicit (GB) solvent and do *not* transfer to an
explicit water model. Charges and proton counts are force-field quantities and do transfer, whereas the
reference free energies do not.

## The idea

Calibrate $\Delta G_\text{ref}$ so that, at `pH = pKa`, the model compound sits at 50% protonated.
A proton that leaves stays in place as a dummy atom, so a (de)protonation is a change of parameters: of the charges
in amber10, and in ff19SB of the Lennard-Jones and bonded parameters of a few atoms as well
(see {doc}`../theory/ff19sb-parameters`).
The reference free energy is that of this change along the straight path the NCMC switch drives. It is
estimated with a dependency-free BAR and MBAR implementation over $\lambda$ windows.

A value holds for boxes like the one it was calibrated in. What matters is the density, the number of water molecules
per volume, and, less, the size: between boxes of 2.3 and of 6 nm, $\Delta G_\text{ref}$ changes by $-2.2$ kJ/mol
(0.39 pKa units) for lysine and by $+0.5$ kJ/mol (0.09) for cysteine. The bundled values were calibrated in boxes of
2.3 nm, those of the chain ends of ff19SB in 2.9 nm. {doc}`net-charge` says what that means for the box of a protein.

(calibration-campaign)=
## A force field, as many jobs

The six residues of a force field are 13 free energies, and with the schedule of the bundled amber10 table each takes a GH200 a day and a
half. `protonica calibrate` makes one task of each of them, in a directory that any number of jobs share, and puts the results together in one table. The
settings go into a file (`protonica calibrate --example` prints one to start from):

```toml
# my_ff.toml
forcefieldFiles = ["my_ff.xml", "tip3p.xml"]    # the constant-pH force field, the water
forcefield = "my_ff"                            # what the table calls it
structures = ["ASP", "CYS", "GLU", "HIS", "LYS", "TYR"]
protocol = "production"                         # the schedule of the amber10 table
```

| `protocol` | A task is | A GH200 needs | Good for |
|---|---|---|---|
| `"quick"` | 8 windows of 0.1 ns | a minute | seeing that everything runs |
| `"standard"` | 24 windows of 1 ns | half an hour | a value to a few tenths of a kJ/mol |
| `"production"` | 24 windows of 100 ns | a day and a half | a table to publish, to 0.02 kJ/mol |

(The times are for a capped residue in TIP3P. In OPC, which has four sites, they are a fifth longer, and for the chain ends, whose compounds have twice as
many atoms, twice as long. `--plan` and `--status` tell them for your GPU as soon as a task has begun.)

With changes to single fields of the schedule ({class}`~protonica.calibration.CalibrationProtocol`), the line is
`protocol = {preset = "production", numWindows = 32}`.

One command does the rest:

```bash
protonica calibrate my_ff.toml --plan        # make the campaign and list its tasks
protonica calibrate my_ff.toml               # work on them: the line for the job script
protonica calibrate my_ff.toml --status      # how far they are, at any time
protonica calibrate my_ff.toml --validate    # and titrate each compound with the table
```

The first line also prints the conditions and the size of the boxes, where a number in the wrong unit is seen. A number without a unit
is in K, bar, mol/L, nm and ps.

Start the second line as often as you have GPUs, together or one by one. Each process takes one unfinished task after the other, and
nobody has to tell it which. The samples of every finished $\lambda$ window are kept, so a job that reaches its time limit loses the
window that it was in, and the next job goes on behind it: submit the same script until the status says that all tasks are
done. The last process writes the table, `my_ff/reference_energies.json`.

With `--validate` in the script the titrations follow in the same way, one for each compound. A process that finds no task left ends, while
others still work on the last ones, so submit the script once more for the titrations. With `"production"` each is some 300 ns, five hours on a GH200.

A job script is this line and what the scheduler asks for, here as an array of eight jobs with SLURM

```bash
#!/bin/bash
#SBATCH --array=1-8
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00

source ~/.bashrc
conda activate protonica
protonica calibrate my_ff.toml --platform CUDA
```

and with PBS:

```bash
#!/bin/bash
#PBS -J 1-8
#PBS -l select=1:ngpus=1
#PBS -l walltime=24:00:00

cd "$PBS_O_WORKDIR"
source ~/.bashrc
conda activate protonica
protonica calibrate my_ff.toml --platform CUDA
```

With `--platform CUDA` a node whose GPU does not work is an error. Without it such a node goes on with its CPU, a hundred times slower.

On a node with several GPUs start a process for each, `mpirun -n 4 protonica calibrate my_ff.toml --gpus-per-node 4`.

What can go wrong in the weeks of a calibration is provided for:

| What happens | What the campaign does |
|---|---|
| The scheduler ends a job | The task is given back, and the next process goes on behind its last finished window |
| A node dies | Its task gives no sign of life for ten minutes, and another process takes it over |
| A task fails | The traceback is written beside the task, which is tried once more on another node and then left until `--retry` |
| A node is broken | A GPU that does not work is found before a task is taken. A process stops when two tasks have failed in a row, before it has tried them all |
| A file of yours or a setting changes | The campaign has copies of the files. Asked for with other settings it is refused, and the differences are named: these need a directory of their own. With its directory in place of the settings, `protonica calibrate my_ff/`, it goes on with what it was made with |
| A pKa was forgotten | A warning says so when the campaign is made. The free energies do not depend on it: add it to the settings at any time before the titrations. (One for each proton, as histidine has, makes tasks of its own and has to be there from the start) |
| Another version of OpenMM or Protonica makes another `System` | The campaign stops and says so, and the results of two force fields never get into one table |

In Python it is one object, {class}`~protonica.calibration.CalibrationCampaign`. Its `run()` gives the table to the process that did the last
task and `None` to the others, and the campaign is opened again by its directory alone:

```python
from protonica.calibration import CalibrationCampaign, CalibrationProtocol

campaign = CalibrationCampaign(
    "my_ff", ["CYS", "HIS"], ["my_ff.xml", "tip3p.xml"], forcefield="my_ff",
    protocol=CalibrationProtocol.preset("production", numWindows=32))
campaign.run()

campaign = CalibrationCampaign("my_ff")                 # later, or in another process
campaign.printStatus()
table = campaign.getReferenceEnergies()
campaign.validate()
```

The names stand for the compounds that Protonica has. Those of your own are given by their files, with the residues that titrate where
not all of them shall, and with the pKa of what Protonica has none for ({doc}`own-force-field`):

```toml
[structures]
XYZ = "ACE-XYZ-NME.pdb"
TAIL = {file = "Ac-AAXAA-OH.pdb", residues = ["3"], termini = true}

[pKas]
XYZ = 4.5
```

The table names the water density that its values are for, and its file holds the schedule, the versions and the result of every
single task. A `UserWarning` says where it is not to be trusted yet: two neighboring windows that hardly overlap, or the two oxygens of a
carboxylic acid, which are the same by symmetry, with different free energies.

## A few compounds, in one process

{func}`~protonica.calibration.calibrateReferenceEnergies` does the same for a set of structures in one call, at 1 bar unless
`pressure=` says otherwise, and returns the table. (With `pressure=None` it leaves the boxes as they were packed, and the table
without a `waterDensity`: such energies are for runs in boxes like these, which are not
[corrected for the box](protein-box-offset).) With `validate=True` it also titrates every channel at `pH = pKa`
and keeps the fraction of the samples in which the compound held the channel's proton, which is one half when the
reference energy is right and the titration long enough:

```python
from protonica.calibration import calibrateReferenceEnergies, discoverModelCompounds

compounds = discoverModelCompounds()      # the six capped residues in protonica/data/pdbs
table = calibrateReferenceEnergies(
    {"HIS": compounds["HIS"]}, ["amber10-constph.xml", "tip3p.xml"],
    protocol="standard", validate=True, solvation={"equilibrationSteps": 50000})
table.save("my_HIS.json")

measured = table.getChannelCalibration("HIP", proton="HD1")
print(measured.deltaG, measured.std, measured.fractionProtonated)
print(measured.numTransitions)            # with fewer than 30, the fraction says little
```

The table is there when the last compound is done, and a job that is killed before has nothing to show for its time. For more than a try
use a campaign, which makes the same table and can be stopped.

The fraction is taken of the samples in the channel's own two forms, which matters for histidine. At pH
6.5, the p$K_\mathrm{a}$ of `HD1`, a histidine is doubly protonated for 44 % of the run only, because `HE2`
leaves as well, but it is found in HIP as often as in HIE. At pH 7.1, that of `HE2`, it is doubly
protonated for 17 % of the run, and in HIP as often as in HID.

The titration only says whether the estimates are right. With `refineRounds=2` each value is also moved by
what its titration finds, twice. A value that was refined has the noise of the titration, a few tenths of a
kJ/mol for 2000 sweeps, which is more than the standard error of a converged estimate.

The table comes back labelled, and the labels are read from what was built: the force field from the
file the protonation states came from, the water model from the water in the box, the model from the
engine. A constant-pH force field of your own has no name until you give it one, `forcefield="mine"`. A
label that the data does not have, or that is not what the data says, is a `UserWarning` as soon as the
compound is built, before the hours of sampling.

(validating-a-table)=
## Does it titrate where it should?

A reference energy is right if its compound titrates at its model p$K_\mathrm{a}$. The free energies come from equilibrium sampling at fixed charges, and a
titration tests all that they leave out: the switches, the acceptance, the box, and whether the table belongs to the force field. For a campaign it is the
option `--validate`, or `campaign.validate()`, one task for each compound. For a table that you have it is a call with the arguments of
the calibration:

```python
from protonica.calibration import validateReferenceEnergies

found = validateReferenceEnergies(
    discoverModelCompounds(), ["amber10-constph.xml", "tip3p.xml"],
    "my_reference_energies.json", protocol="standard")
```

(A campaign titrates with the switch that a run has by default. If yours have another one, give it to this call:
`solvation={"engine": NCMCEngine(propagationSteps=100)}`.)

Each compound is titrated once, at the pH where half of it should hold its proton, and what comes out is compared with what went in. The table that is
printed at the end looks like this (the numbers are made up):

```text
            pKa (model)  pKa (titrated)  off by      in kJ/mol  transitions  sampling
  CYS              8.50     8.45 ± 0.07   -0.05   -0.29 ± 0.40          118  equilibrated
  HIP:HD1          6.50     6.55 ± 0.08   +0.05   +0.29 ± 0.46          131  equilibrated
  HIP:HE2          7.10     6.98 ± 0.12   -0.12   -0.68 ± 0.68           52  equilibrated
  Corrected for the box, by -0.04 to -0.01 pH units.
```

`in kJ/mol` is what would have to be added to the reference energy for the titration to hit the p$K_\mathrm{a}$. Histidine is titrated at pH 6.40, below both of
its values, and each of its two channels has a p$K_\mathrm{a}$ of its own from that run, so it also tells which of the two energies is off. The values are
corrected for the water that the box lacks against that of the table ({ref}`protein-box-offset`), as those of a protein are.

What a titration can tell is limited by the number of its sweeps: at best $0.87/\sqrt{n}$ pH units, which is 0.04 for the 500 of `"standard"` and 0.01 for
the 10 000 of `"production"`, and two to three times that where one switch in four is accepted. A deviation of less than two standard errors is none.

## Using the table

Pass the table or its file to the simulation when you build it, as `referenceEnergies=` of
{class}`~protonica.cphsimulation.CpHSimulation` or of
{func}`~protonica.calibration.buildSolvatedModelCompound`:

```python
# ... CpHSimulation(..., referenceEnergies="my_reference_energies.json")
```

A file is read into a {class}`~protonica.referenceenergies.ReferenceEnergies`, as
`ReferenceEnergies.load("my_reference_energies.json")` reads it.

Without it a simulation looks for the bundled table of its own force field, water model and engine
(see {doc}`titration-settings`), and is not made where there is none: the table of another force
field or another water is not used in its place. The file's `forcefield`, `water_model` and `model`
labels say what its numbers belong to. A file placed in
`protonica/data/reference_energies/<forcefield>_<water>/<model>.json` with those three labels is found
like the shipped ones. The label of a constant-pH force field is the name of its file in
`protonica/data` before `-constph.xml`, in lower case: `ff19sb` for `ff19SB-constph.xml`.

Judge an estimate by its reported uncertainty and by the worst overlap between adjacent $\lambda$ windows, which the status of a campaign
prints and a result has as `overlapMin`. A low overlap means neighboring windows barely sample the same
configurations, so the estimate rests on a poorly determined link in the chain. Add windows or lengthen
the sampling rather than trusting the error bar: below an overlap of 0.03 a `RuntimeWarning` says so, and
windows without any overlap give 0.00 ± 0.00.

## One compound by hand

What the command and the function do for a compound is four calls, for those who want to look at what is in between or to change it. The
model-compound structures and the constant-pH force fields ship as package data under {data}`protonica.DATA_DIR`.

```python
from openmm import *
from openmm.app import *
from openmm.unit import *
from protonica import *
from protonica.calibration import (CalibrationProtocol, buildSolvatedModelCompound,
                                   channelMicrostates, macrostateChargingFreeEnergy)

residue = "CYS"          # ASP  CYS  GLU  HIS  LYS  TYR

# 1. Build the capped ACE-X-NME compound, solvated and minimized, in one call.
forcefield = CpHForceField("amber10-constph.xml", "tip3p.xml")
simulation = buildSolvatedModelCompound(
    PDBFile(str(DATA_DIR / "pdbs" / f"ACE-{residue}-NME.pdb")), forcefield,
    temperature=298.15*kelvin, minimize=True,
    # Relax the density at 1 bar before sampling, and keep the barostat on through it: the
    # solvation step packs the box 6 to 8 % too loosely, which is worth 4.6 kJ/mol in the
    # value of cysteine.
    pressure=1.0*bar, equilibrationSteps=50000,
    # Start from a blank table: the estimator never reads it, and a simulation that is
    # given none is not built where no table is bundled for its force field and its water.
    referenceEnergies=ReferenceEnergies())

# 2. Resolve the reference channel: its protonated microstates and its deprotonated state.
site = simulation.titrationSites[0]
protonated, deprotonated = channelMicrostates(site, "default")

# 3. Run the lambda-window charging free energy. These numbers are a converged single
#    estimate; scale productionSteps up (and watch the reported overlap) for values you
#    intend to publish. sampleInterval is 1 ps at the 2 fs timestep, above the 0.2 to
#    0.4 ps correlation time of the window-to-window energy difference, so every sample is
#    kept and counts as independent.
protocol = CalibrationProtocol(numWindows=24, equilibrationSteps=20000,
                               productionSteps=500000, sampleInterval=500)
result = macrostateChargingFreeEnergy(simulation, protonated, deprotonated, protocol)

print(f"dG_ref({site.residueName}) = {result.deltaG:.2f} +/- {result.std:.2f} kJ/mol")
print(f"worst adjacent-window overlap: {result.overlapMin:.3f}")

# 4. Keep it as a table, labelled with what it was calibrated for, and write it to a file.
waters = [residue for residue in simulation.topology.residues() if residue.name == "HOH"]
table = ReferenceEnergies({site.referenceKey: result.deltaG},
                          forcefield="amber10",   # of a force field of your own, its name
                          waterModel="tip3p", model="charge_accumulation",
                          temperature=298.15*kelvin,
                          waterDensity=len(waters)/result.volumeMean)
table.save("my_reference_energies.json")
```

Two features of that `"default"` channel are worth knowing, because they are what makes the calibration
correct rather than merely plausible.

A protonated carboxylic acid is not one state but four microstates, with the proton on either oxygen in
a syn or anti orientation, and `channelMicrostates` returns all of them.
{func}`~protonica.calibration.macrostateChargingFreeEnergy` then estimates each separately and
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
# with the simulation (and the site) of ACE-HIS-NME: residue = "HIS" in step 1 above
for key in ("HD1", "HE2"):
    protonated, deprotonated = channelMicrostates(site, key)
    result = macrostateChargingFreeEnergy(simulation, protonated, deprotonated, protocol)
    table.setReferenceEnergy(site.referenceKey, result.deltaG, proton=key)
```

## Chain termini

`ff19SB-constph.xml` also titrates chain termini, and each terminal family (`NTERM`, `NTERM_GLY`,
`NTERM_PRO`, `CTERM`, `CTERM_GLY`, `CTERM_PRO`) needs its own reference energy. Its model compound is one of
Thurlkill's alanine pentapeptides, whose alpha-amino and alpha-carboxyl pKa values (8.0 and 3.67) the
shipped pKa map holds, with the other end capped: `H-AAAAA-NH2.pdb` and `Ac-AAAAA-OH.pdb`, or with glycine
or proline at the titrating end (`H-GAAAA-NH2`, `H-PAAAA-NH2`, `Ac-AAAAG-OH`, `Ac-AAAAP-OH`), all in
`protonica/data/pdbs`. A campaign knows these compounds by the names of the families, `structures = ["NTERM", "CTERM"]`, and does
the rest of this section by itself. By hand, build it with the terminus as the only site, `residues=[]` and `termini=True`
(the capped end is no terminus that titrates, so `True` selects the one that is left), and file the result
under the site's `referenceKey`, which is the family's name rather than the residue template's.

A carboxyl terminus is calibrated like a carboxylate, over its four acid placements. The neutral proline
amine is the reverse case: one protonated state against two deprotonated microstates, the two invertomers
of the nitrogen. `channelMicrostates` cannot represent that. {func}`~protonica.calibration.channelEdges`
returns each channel's `(protonated, deprotonated)` edges and the side that holds several microstates, and
{func}`~protonica.calibration.channelChargingFreeEnergy` runs and combines them. On the deprotonated side
the combination is $-k_\mathrm{B}T \ln \frac{1}{N}\sum_j e^{-\Delta G_j/k_\mathrm{B}T}$, the same
degeneracy-free convention seen from the other end:

```python
# with simulation built from H-PAAAA-NH2, residues=[] and termini=True
site = simulation.titrationSites[0]
from protonica.calibration import channelChargingFreeEnergy, channelEdges

edges, side = channelEdges(site, "default")           # [(0, 1), (0, 2)], "deprotonated"
result = channelChargingFreeEnergy(simulation, edges, side, protocol)
waters = [residue for residue in simulation.topology.residues() if residue.name == "HOH"]
table = ReferenceEnergies({site.referenceKey: result.deltaG},  # the key is "NTERM_PRO"
                          forcefield="ff19sb", waterModel="opc",
                          model="charge_accumulation", temperature=298.15*kelvin,
                          waterDensity=len(waters)/result.volumeMean)
```

For OPC, add `extraForcefieldFiles=["amber19/opc.xml"]`. The box is filled with water of as many sites as that of the force field has
(`waterModel=` names another), and the OPC file supplies its parameters and its geometry.

## How the bundled tables were made

By the drivers in `dev/` of the source repository, which the command has taken the place of. The table of amber10 in TIP3P has the schedule that is
called `"production"` here. That of ff19SB in OPC has shorter windows, 69 ns for the residues and 42 ns for the chain ends, and took 960 GPU hours. This file
is a calibration like it, in 29 tasks and with the longer windows, for which GH200s need 1700 hours:

```toml
# ff19sb_opc.toml
forcefieldFiles = ["ff19SB-constph.xml", "amber19/opc.xml"]
structures = ["ASP", "CYS", "GLU", "HIS", "LYS", "TYR",
              "NTERM", "NTERM_GLY", "NTERM_PRO", "CTERM", "CTERM_GLY", "CTERM_PRO"]
protocol = "production"
```

```{seealso}
The theory is set out in {doc}`../theory/dgref-calibration`. The end-to-end example that consumes the
calibrated values is {doc}`anniversary`.
```

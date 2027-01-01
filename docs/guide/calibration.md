# Calibrating reference free energies

Every titratable proton has a *reference free energy* $\Delta G_\text{ref}$. This is the free energy of
protonating or deprotonating the *model compound*, a capped single residue, in bulk solvent. It describes the
contribution of the environment. Together with the experimental pKa of the model compound, it anchors the
{doc}`acceptance criterion <../theory/acceptance-criterion>`.

Protonica contains calibrated values for amber10 in TIP3P and for ff19SB in OPC, in the folder
`protonica/data/reference_energies/`. For any other force field or water model, you have to calibrate the values
yourself.

You cannot skip this step for a new model, because $\Delta G_\text{ref}$ is *specific to the solvent model*. For
example, the constant-pH energies in the `cpin` files of Amber are calibrated for implicit (GB) solvent and do
*not* transfer to an explicit water model. The charges and the proton counts are properties of the force field
and do transfer. The reference free energies do not.

## The idea

The calibration determines the value of $\Delta G_\text{ref}$ with which the model compound is 50 % protonated
at `pH = pKa`.

A proton that leaves stays in its place as a dummy atom, so a protonation or deprotonation is only a change of
parameters. In amber10 these are the charges. In ff19SB, the Lennard-Jones and bonded parameters of a few atoms
change as well (see {doc}`../theory/ff19sb-parameters`). The reference free energy is the free energy of this
change along the straight path that the NCMC switch follows. It is estimated from $\lambda$ windows with BAR and
MBAR, which Protonica implements without additional dependencies.

A value is valid for boxes like the one in which it was calibrated. The most important property is the density,
which is the number of water molecules per volume. The size of the box matters less. Between boxes of 2.3 nm and
6 nm, $\Delta G_\text{ref}$ changes by $-2.2$ kJ/mol (0.39 pKa units) for lysine and by $+0.5$ kJ/mol (0.09 pKa
units) for cysteine. The bundled values were calibrated in boxes of 2.3 nm, and those for the chain ends of
ff19SB in boxes of 2.9 nm. {doc}`net-charge` explains what this means for the box of a protein.

(calibration-campaign)=
## Calibrating a force field with many jobs

The six residues of a force field need 13 free energies. With the schedule of the bundled amber10 table, each of
them takes a day and a half on a GH200. The command `protonica calibrate` makes one task of each free energy.
The tasks are in a directory that any number of jobs can share, and the results are combined into one table. You
write the settings into a file like the following one. To get an example to start from, run
`protonica calibrate --example`.

```toml
# my_ff.toml
forcefieldFiles = ["my_ff.xml", "tip3p.xml"]    # constant-pH force field and water
forcefield = "my_ff"                            # its name in the table
structures = ["ASP", "CYS", "GLU", "HIS", "LYS", "TYR"]
protocol = "production"                         # same schedule as the amber10 table
```

| `protocol` | One task | Time on a GH200 | Use it for |
|---|---|---|---|
| `"quick"` | 8 windows of 0.1 ns | a minute | a check that everything runs |
| `"standard"` | 24 windows of 1 ns | 25 minutes | a value to about 0.5 kJ/mol, or 0.1 pKa units |
| `"production"` | 24 windows of 100 ns | a day and a half | a table to publish, to a few hundredths of a kJ/mol |

These times are for a capped residue in TIP3P. In OPC, which has four sites, they are a tenth longer. For the
chain ends they are nearly twice as long, because their boxes contain twice as many atoms. As soon as a task has
begun, `--plan` and `--status` show the times for your GPU.

**The errors that a calibration reports are too small.** They do not include slow changes of the compound, such
as a turn of its backbone, which a window of 1 ns hardly samples. We repeated both bundled tables with the
`"standard"` schedule. The seven values of amber10 differ from the table by 0.44 kJ/mol (root mean square), and
the thirteen values of ff19SB by 0.62 kJ/mol. The largest difference is 1.5 kJ/mol, for tyrosine in ff19SB. This
is two to three times as much as the reported errors, which are 0.2 to 0.3 kJ/mol. If a value is important,
repeat its calibration or use longer windows.

The values from windows of 100 ns are much more accurate. We compared one free energy of each residue of amber10
with the result of 80,000 [nonequilibrium switches](testing-the-switch.md) in each direction. The two methods
agree to within 0.06 kJ/mol.

You can also change single fields of a schedule ({class}`~protonica.calibration.CalibrationProtocol`), for
example with `protocol = {preset = "production", numWindows = 32}`.

One command does the rest:

```bash
protonica calibrate my_ff.toml --plan        # create the campaign and list its tasks
protonica calibrate my_ff.toml               # run the tasks (use this in the job script)
protonica calibrate my_ff.toml --status      # show the progress, at any time
protonica calibrate my_ff.toml --validate    # titrate each compound with the table
```

The first line also prints the conditions and the size of the boxes. Check them, because a number in the wrong
unit shows up here. Numbers without a unit are in K, bar, mol/L, nm and ps.

Start the second line as often as you have GPUs, at the same time or one after the other. Each process takes one
unfinished task after the other, so you do not have to distribute them. The samples of every finished $\lambda$
window are kept. A job that reaches its time limit therefore loses only the window that it was working on, and
the next job continues from there. Submit the same script until the status says that all tasks are done. The
last process writes the table to `my_ff/reference_energies.json`.

If you use `--validate` in the script, the titrations follow in the same way, with one task for each compound. A
process ends when it finds no unfinished task, even if other processes still work on the last ones. Submit the
script once more for the titrations. With `"production"`, each titration is about 300 ns long and takes four
hours on a GH200.

A job script contains the second line and the directives of your scheduler. With SLURM, an array of eight jobs
looks like this:

```bash
#!/bin/bash
#SBATCH --array=1-8
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00

source ~/.bashrc
conda activate protonica
protonica calibrate my_ff.toml --platform CUDA
```

With PBS, it looks like this:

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

With `--platform CUDA`, you get an error if the GPU of a node does not work. Without this option, the process
would continue on the CPU of the node, which is a hundred times slower.

On a node with several GPUs, start one process for each of them, for example with
`mpirun -n 4 protonica calibrate my_ff.toml --gpus-per-node 4`.

A calibration can take weeks. The campaign can handle the following problems:

| What happens | What the campaign does |
|---|---|
| The scheduler ends a job. | The task is released, and the next process continues after its last finished window. |
| A node dies. | After ten minutes without a sign of life, another process takes over its task. |
| A task fails. | The traceback is written to the folder of the task. The task is tried once more on another node, and then left alone until you use `--retry`. |
| A node is broken. | A GPU that does not work is found before a task is taken. A process stops after two failed tasks in a row, so it does not try all of them. |
| You change one of your files or a setting. | The campaign has its own copies of the files. If you start it with other settings, it refuses to run and names the differences. New settings need their own directory. To continue with the original settings, pass the directory instead of the settings file: `protonica calibrate my_ff/`. |
| You forgot a pKa. | You get a warning when the campaign is created. The free energies do not depend on the pKa, so you can add it to the settings at any time before the titrations. This does not work if a residue has one pKa for each proton, like histidine. Each of these values creates its own tasks, so it must be there from the start. |
| Another version of OpenMM or Protonica makes a different `System`. | The campaign stops with an error. The results of two force fields therefore never get into one table. |

In Python, a campaign is an object of the class {class}`~protonica.calibration.CalibrationCampaign`. Its method
`run()` returns the table in the process that finished the last task, and `None` in the others. To open the
campaign again, you only need its directory:

```python
from protonica.calibration import CalibrationCampaign, CalibrationProtocol

campaign = CalibrationCampaign(
    "my_ff", ["CYS", "HIS"], ["my_ff.xml", "tip3p.xml"], forcefield="my_ff",
    protocol=CalibrationProtocol.preset("production", numWindows=32))
campaign.run()

campaign = CalibrationCampaign("my_ff")                 # later or in another process
campaign.printStatus()
table = campaign.getReferenceEnergies()
campaign.validate()
```

The names in `structures` stand for the compounds that come with Protonica. For compounds of your own, give
their files. If only some of the residues in a compound should titrate, list them. If Protonica has no pKa for a
residue, give one ({doc}`own-force-field`):

```toml
[structures]
XYZ = "ACE-XYZ-NME.pdb"
TAIL = {file = "Ac-AAXAA-OH.pdb", residues = ["3"], termini = true}

[pKas]
XYZ = 4.5
```

The table records the water density for which its values are valid. Its file also contains the schedule, the
versions and the result of every single task. A `UserWarning` tells you if a value is not reliable yet. This is
the case if two neighboring windows hardly overlap. It is also the case if the two oxygens of a carboxylic acid
have different free energies, although they are the same by symmetry.

## Calibrating a few compounds in one process

{func}`~protonica.calibration.calibrateReferenceEnergies` does the same for a set of structures in one call and
returns the table. The compounds are simulated at 1 bar, unless you pass another `pressure=`. With
`pressure=None`, the boxes stay as they were packed, and the table has no `waterDensity`. Such energies are only
for runs in boxes of the same kind, and these runs are not [corrected for the box](protein-box-offset).

With `validate=True`, the function also titrates every channel at `pH = pKa`. It records the fraction of the
samples in which the compound had the proton of this channel. The fraction is one half if the reference energy
is right and the titration is long enough:

```python
from protonica.calibration import calibrateReferenceEnergies, discoverModelCompounds

compounds = discoverModelCompounds()      # the six capped residues in protonica/data/pdbs
table = calibrateReferenceEnergies(
    {"HIS": compounds["HIS"]}, ["amber10-constph.xml", "tip3p.xml"],
    protocol="standard", validate=True, solvation={"equilibrationSteps": 50000})
table.save("my_HIS.json")

measured = table.getChannelCalibration("HIP", proton="HD1")
print(measured.deltaG, measured.std, measured.fractionProtonated)
print(measured.numTransitions)            # below 30, the fraction is not reliable
```

You get the table only when the last compound is done. If the job is killed before that, its results are lost.
For more than a first test, use a campaign. It makes the same table, and you can stop and continue it.

The fraction counts only the samples in the two forms that belong to the channel. This is important for
histidine. At pH 6.5, which is the p$K_\mathrm{a}$ of `HD1`, a histidine is doubly protonated for only 44 % of
the run, because `HE2` can leave as well. It is still found in HIP as often as in HIE. At pH 7.1, which is the
p$K_\mathrm{a}$ of `HE2`, it is doubly protonated for 17 % of the run, and it is found in HIP as often as in
HID.

The titration only checks whether the estimates are right. With `refineRounds=2`, each value is also corrected
twice by the result of its titration. A refined value contains the noise of the titration, which is a few tenths
of a kJ/mol for 2000 sweeps. This is more than the standard error of a converged estimate.

The table is returned with its labels, which are read from the simulation that was built:

- The label of the force field comes from the file with the protonation states.
- The label of the water model comes from the water in the box.
- The label of the model comes from the engine.

A constant-pH force field of your own has no name until you give it one with `forcefield="mine"`. If a label
cannot be determined, or if your label does not agree with the data, you get a `UserWarning`. It appears as soon
as the compound is built, before the hours of sampling.

(validating-a-table)=
## Testing a table with a titration

A reference energy is right if its compound titrates at its model p$K_\mathrm{a}$. The free energies come from
equilibrium sampling at fixed charges. A titration tests everything that this sampling leaves out. This includes
the switches, the acceptance, the box, and whether the table belongs to the force field.

For a campaign, use the option `--validate` or the method `campaign.validate()`, which makes one task for each
compound. For a table that you already have, call this function with the arguments of the calibration:

```python
from protonica.calibration import validateReferenceEnergies

found = validateReferenceEnergies(
    discoverModelCompounds(), ["amber10-constph.xml", "tip3p.xml"],
    "my_reference_energies.json", protocol="standard")
```

A campaign titrates with the default switch. If your runs use another one, pass it to the function above with
`solvation={"engine": NCMCEngine(propagationSteps=100)}`.

Each compound is titrated once, at the pH at which half of it should have its proton. The p$K_\mathrm{a}$ from
this titration is compared with the model p$K_\mathrm{a}$. At the end, a table like the following is printed.
The numbers here are invented:

```text
            pKa (model)  pKa (titrated)  off by      in kJ/mol  transitions  sampling
  CYS              8.50     8.45 ± 0.07   -0.05   -0.29 ± 0.40          118  equilibrated
  HIP:HD1          6.50     6.55 ± 0.08   +0.05   +0.29 ± 0.46          131  equilibrated
  HIP:HE2          7.10     6.98 ± 0.12   -0.12   -0.68 ± 0.68           52  equilibrated
  Corrected for the box, by -0.04 to -0.01 pH units.
```

The column `in kJ/mol` shows how much you would have to add to the reference energy to get the model
p$K_\mathrm{a}$. Histidine is titrated at pH 6.40, which is below both of its values. This run gives a separate
p$K_\mathrm{a}$ for each of its two channels, so you can also see which of the two energies is wrong. The values
are corrected for the difference in water density between the box and the table ({ref}`protein-box-offset`),
like those of a protein.

The accuracy of a titration is limited by its number of sweeps $n$. The error is at best $0.87/\sqrt{n}$ pH
units. This is 0.04 for the 500 sweeps of `"standard"` and 0.01 for the 10,000 sweeps of `"production"`. If only
one switch in four is accepted, the error is two to three times as large. A deviation of less than two standard
errors is not significant.

## Using the table

Pass the table or the path of its file to the simulation when you create it. The argument is
`referenceEnergies=`, both for {class}`~protonica.cphsimulation.CpHSimulation` and for
{func}`~protonica.calibration.buildSolvatedModelCompound`:

```python
# ... CpHSimulation(..., referenceEnergies="my_reference_energies.json")
```

You can also read the file yourself. `ReferenceEnergies.load("my_reference_energies.json")` returns the same
{class}`~protonica.referenceenergies.ReferenceEnergies` object that the simulation makes from it.

Without this argument, a simulation looks for the bundled table of its force field, water model and engine (see
{doc}`titration-settings`). If there is none, the simulation is not created. It never uses the table of another
force field or another water model instead.

The labels `forcefield`, `water_model` and `model` in the file say what its values belong to. If you want a
simulation to find your table like the bundled ones, give the file these three labels and save it as
`protonica/data/reference_energies/<forcefield>_<water>/<model>.json`. The label of a constant-pH force field is
the name of its file in `protonica/data` before `-constph.xml`, in lower case. For `ff19SB-constph.xml` this is
`ff19sb`.

Judge an estimate by its uncertainty and by the worst overlap between adjacent $\lambda$ windows. The status of
a campaign prints this overlap, and a result contains it as `overlapMin`. A low overlap means that neighboring
windows hardly sample the same configurations. The estimate then depends on a step between two windows that is
poorly determined. Do not trust the error bar in this case, but add windows or sample longer. If the overlap is
below 0.03, a `RuntimeWarning` says so. Windows without any overlap give 0.00 ± 0.00.

## One compound, step by step

For each compound, the command and the function make the four calls below. You can also make them yourself, for
example to look at the intermediate results or to change something. The structures of the model compounds and
the constant-pH force fields are part of the package. They are in the folder {data}`protonica.DATA_DIR`.

```python
from openmm import *
from openmm.app import *
from openmm.unit import *
from protonica import *
from protonica.calibration import (CalibrationProtocol, buildSolvatedModelCompound,
                                   channelMicrostates, macrostateChargingFreeEnergy)

residue = "CYS"          # ASP  CYS  GLU  HIS  LYS  TYR

# 1. Build the capped compound ACE-X-NME, solvate it and minimize it.
forcefield = CpHForceField("amber10-constph.xml", "tip3p.xml")
simulation = buildSolvatedModelCompound(
    PDBFile(str(DATA_DIR / "pdbs" / f"ACE-{residue}-NME.pdb")), forcefield,
    temperature=298.15*kelvin, minimize=True,
    # Relax the density at 1 bar before sampling, and keep the barostat for the sampling.
    # After the solvation, the density of the box is 6 to 8 % too low. This would change
    # the value of cysteine by 4.6 kJ/mol.
    pressure=1.0*bar, equilibrationSteps=50000,
    # Pass an empty table. The estimator does not use it, but without this argument the
    # simulation looks for a bundled table and fails if there is none for the force field
    # and the water model.
    referenceEnergies=ReferenceEnergies())

# 2. Get the protonated microstates and the deprotonated state of the reference channel.
site = simulation.titrationSites[0]
protonated, deprotonated = channelMicrostates(site, "default")

# 3. Calculate the charging free energy with a series of lambda windows. These settings
#    give a converged single estimate. For values that you want to publish, increase
#    productionSteps and check the reported overlap. The sampleInterval of 500 steps is
#    1 ps with a 2 fs time step. The energy difference between neighboring windows has a
#    correlation time of 0.2 to 0.4 ps, so all samples are kept and count as independent.
protocol = CalibrationProtocol(numWindows=24, equilibrationSteps=20000,
                               productionSteps=500000, sampleInterval=500)
result = macrostateChargingFreeEnergy(simulation, protonated, deprotonated, protocol)

print(f"dG_ref({site.residueName}) = {result.deltaG:.2f} +/- {result.std:.2f} kJ/mol")
print(f"worst adjacent-window overlap: {result.overlapMin:.3f}")

# 4. Store the value in a table with the conditions of the calibration, and save it.
waters = [residue for residue in simulation.topology.residues() if residue.name == "HOH"]
table = ReferenceEnergies({site.referenceKey: result.deltaG},
                          forcefield="amber10",   # or the name of your own force field
                          waterModel="tip3p", model="charge_accumulation",
                          temperature=298.15*kelvin,
                          waterDensity=len(waters)/result.volumeMean)
table.save("my_reference_energies.json")
```

Two properties of this `"default"` channel are important, because the calibration would not be correct without
them.

First, a protonated carboxylic acid has four microstates. The proton can be on either oxygen, in a syn or an
anti orientation, and `channelMicrostates` returns all four.
{func}`~protonica.calibration.macrostateChargingFreeEnergy` estimates the free energy of each one separately. It
then combines them with Boltzmann weights into the reference energy of the macrostate and propagates the errors.
Asp and Glu therefore cost about four times as much as Cys. It would be faster to calibrate only one
representative rotamer, but the result is biased if the rotamers differ in energy.

Second, the free energies are combined as a Boltzmann *average*,
$k_\mathrm{B}T \ln \frac{1}{N}\sum_i e^{+\Delta G_{\text{ref},i}/k_\mathrm{B}T}$, and not as a sum. The average
is needed because the proposal of a move already divides by the number of microstates. The stored reference
energy therefore does not contain this degeneracy. If all microstates have the same free energy, the average is
equal to the value of a single one. A value from another source may include all microstates of the macrostate.
Before you compare it with a number from Protonica, add $k_\mathrm{B}T \ln N$ to the number from Protonica.
{doc}`../theory/dgref-calibration` contains the derivation. It also explains what goes wrong if the proposal and
the reference energy do not match.

Histidine has no `"default"` channel. It can be deprotonated through two parallel microscopic channels, so it
needs two calibrations. The titration later chooses between the two:

```python
# for the simulation and the site of ACE-HIS-NME, with residue = "HIS" in step 1 above
for key in ("HD1", "HE2"):
    protonated, deprotonated = channelMicrostates(site, key)
    result = macrostateChargingFreeEnergy(simulation, protonated, deprotonated, protocol)
    table.setReferenceEnergy(site.referenceKey, result.deltaG, proton=key)
```

## Chain termini

`ff19SB-constph.xml` also titrates chain termini. Each family of termini (`NTERM`, `NTERM_GLY`, `NTERM_PRO`,
`CTERM`, `CTERM_GLY`, `CTERM_PRO`) needs its own reference energy. The model compounds are the alanine
pentapeptides of Thurlkill, with the other end capped. The pKa file of Protonica contains the values of their
alpha-amino group (8.0) and their alpha-carboxyl group (3.67). The structures are in `protonica/data/pdbs`:

- `H-AAAAA-NH2.pdb` and `Ac-AAAAA-OH.pdb` are the standard compounds.
- `H-GAAAA-NH2`, `H-PAAAA-NH2`, `Ac-AAAAG-OH` and `Ac-AAAAP-OH` have glycine or proline at the titrating end.

A campaign knows these compounds by the names of the families, as in `structures = ["NTERM", "CTERM"]`. It does
everything in the rest of this section by itself.

If you do it yourself, build the compound with the terminus as its only site. To do this, pass `residues=[]` and
`termini=True`. The capped end does not titrate, so `True` selects the other one. Save the result under the
`referenceKey` of the site. This is the name of the family, and not the name of the residue template.

A carboxyl terminus is calibrated like a carboxylate, with four placements of the acid proton. The neutral amine
of proline is the reverse case. It has one protonated state and two deprotonated microstates, which are the two
invertomers of the nitrogen. `channelMicrostates` cannot describe this case.
{func}`~protonica.calibration.channelEdges` returns the `(protonated, deprotonated)` pairs of each channel and
the side that has several microstates. {func}`~protonica.calibration.channelChargingFreeEnergy` calculates these
pairs and combines them. On the deprotonated side, the combination is
$-k_\mathrm{B}T \ln \frac{1}{N}\sum_j e^{-\Delta G_j/k_\mathrm{B}T}$. This is the same convention without
degeneracy, seen from the other side:

```python
# for a simulation that was built from H-PAAAA-NH2 with residues=[] and termini=True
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

For OPC, add `extraForcefieldFiles=["amber19/opc.xml"]`. The box is filled with a water model that has as many
sites as the water of the force field. You can choose another one with `waterModel=`. The parameters and the
geometry come from the OPC file.

## How the bundled tables were made

The bundled tables were made with scripts that `protonica calibrate` has replaced. For amber10 in TIP3P, the
schedule was the one that is called `"production"` here. For ff19SB in OPC the windows were shorter, with 69 ns
for the residues and 42 ns for the chain ends, and the calibration took 960 GPU hours. The following file
describes a similar calibration with the longer windows. Its 29 tasks take about 1600 hours on GH200 GPUs:

```toml
# ff19sb_opc.toml
forcefieldFiles = ["ff19SB-constph.xml", "amber19/opc.xml"]
structures = ["ASP", "CYS", "GLU", "HIS", "LYS", "TYR",
              "NTERM", "NTERM_GLY", "NTERM_PRO", "CTERM", "CTERM_GLY", "CTERM_PRO"]
protocol = "production"
```

```{seealso}
{doc}`../theory/dgref-calibration` describes the theory. {doc}`anniversary` is a complete example that uses the
calibrated values.
```

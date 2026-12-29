# Running constant-pH MD

## The loop

A constant-pH run alternates between two kinds of sampling. The first is ordinary dynamics at fixed protonation
states, in which all atoms move (integrator 0). The second is an NCMC titration sweep, in which every titratable
site attempts one change of its protonation state. Each attempt is a short nonequilibrium switch, during which
the protein and the solvent relax with the charges.

With the {doc}`hybrid engine <hybrid-solvent>`, each attempt is decided with Generalized Born energies instead
and applied at once. Everything on this page holds for both engines.

Each kind of sampling has its own method, and a third method alternates between them:

| Call | What it does |
|---|---|
| `simulation.step(n)` | `n` steps of dynamics, as in any OpenMM simulation. It never titrates. |
| {meth}`simulation.titrate() <protonica.cphsimulation.CpHSimulation.titrate>` | One titration sweep. The step count and the time do not change. |
| {meth}`simulation.run(n) <protonica.cphsimulation.CpHSimulation.run>` | `n` steps of dynamics, with a sweep whenever the step count reaches a multiple of `titrationInterval`. |

```python
from protonica import ProtonationReporter

simulation = CpHSimulation(topology, system, integrator, sites,
                           pH=7.0, titrationInterval=1000)
simulation.reporters.append(ProtonationReporter("states.pro", 1000, systemName="protein"))
simulation.run(1_000_000)                 # 2 ns with a 2 fs step, a sweep every 2 ps
```

{attr}`~protonica.cphsimulation.CpHSimulation.titrationInterval` is the number of MD steps between two sweeps.
You give it to the constructor (the default is 500 steps), and you can change it later with
`simulation.titrationInterval = 1000`.

A sweep is made whenever the step count of the simulation is a multiple of this interval. With an interval of
500, `run(1500)` from step 0 makes sweeps at steps 500, 1000 and 1500. A second `run(1500)` continues with
sweeps at 2000, 2500 and 3000. There is no sweep at the start of a call, so the interval stays regular if you
split a run over several calls or continue from a checkpoint.

For any other schedule, combine the two methods yourself. A loop with `simulation.step(250)` followed by
`simulation.titrate()`, for example, makes a sweep every 250 steps, counted from the start of the loop.

```{raw} html
<figure class="align-center">
```
```{raw} html
:file: ../_static/run-loop.svg
```
```{raw} html
<figcaption><p><span class="caption-text">Two calls of <code>run(1500)</code> with a <code>titrationInterval</code> of 500. The lower part shows what happens at one of the sweeps.</span></p></figcaption>
</figure>
```

A sweep visits every site exactly once, and each site changes its state on its own. If you ask for it,
neighboring sites can also exchange a proton (see {doc}`titration-settings`). Each attempt is accepted or
rejected with the semi-grand {doc}`acceptance criterion <../theory/acceptance-criterion>`. A reporter writes the
protonation states to the protonation log, as described [below](#setting-the-ph-and-running).

## Building a system

You build a simulation as in an OpenMM script:

1. Read the coordinates.
2. Make the residues titratable with {class}`~protonica.modeller.CpHModeller`, which adds the titratable
   protons.
3. Add the solvent, and then get the titration sites.
4. Build the `System` and the integrator.
5. Give everything to {class}`~protonica.cphsimulation.CpHSimulation`.

In a script, this looks as follows:

```python
from openmm import *
from openmm.app import *
from openmm.unit import *
from protonica import *

temperature = 298.15*kelvin

pdb = PDBFile("protein.pdb")
forcefield = CpHForceField("amber10-constph.xml", "tip3p.xml")

modeller = CpHModeller(pdb.topology, pdb.positions)
modeller.addTitratableHydrogens(forcefield, pH=7.0)    # all titratable residues
modeller.addSolvent(forcefield, model="tip3p", padding=1.2*nanometers, neutralize=False)
sites = modeller.getTitrationSites()                   # after the last structural change

system = forcefield.createSystem(modeller.topology, nonbondedMethod=PME,
                                 nonbondedCutoff=1.0*nanometers, constraints=HBonds)
system.addForce(MonteCarloBarostat(1.0*bar, temperature))
integrator = LangevinMiddleIntegrator(temperature, 1.0/picosecond, 2.0*femtoseconds)

simulation = CpHSimulation(modeller.topology, system, integrator, sites, pH=7.0)
simulation.context.setPositions(modeller.positions)
```

If your structure has crystal waters or ligands, clean it first. `CpHModeller` has the methods of OpenMM's
`Modeller` for this (`modeller.deleteWater()`, `modeller.delete(...)`). A box with salt
(`ionicStrength=0.1*molar`) needs parameters for its ions. For TIP3P these are in `ions_jc_tip3p.xml`, which you
list with the other files of the force field.

The conditions are as important as the force field. The reference energies that come with Protonica were
calibrated with PME and a cutoff of 1.0 nm, at 298.15 K and 1 bar. Without the barostat, the box keeps the
density that `addSolvent` gives it. This density is several percent too low, and it shifts the pKa of a
carboxylate by a few tenths.

Arguments with a dimension take an `openmm.unit` quantity, as in OpenMM. Examples are `padding=1.2*nanometers`,
`pressure=1.0*bar` and `ionicStrength=0.15*molar`. The arguments of this kind in this guide are `padding`,
`nonbondedCutoff`, `pressure`, `ionicStrength`, `temperature`, the `cutoff` of the move set and the
`saltConcentration` of the hybrid engine. If you give a plain number, it is read in the unit that OpenMM would
use (nm, bar, K, mol/L, and radians for an angle). The fields of a result and attributes such as
`MoveSet.cutoff` are plain numbers, in the unit that their description gives.

The simulation finds its reference energies from the force field of the sites, the water model and the engine
(see {doc}`titration-settings`). Tables are bundled for amber10 in TIP3P and for ff19SB in OPC water. Any other
combination needs its own table, which you pass as `referenceEnergies=`.

The integrator is the same as in any OpenMM script, and it remains available as `simulation.integrator`. The
simulation combines it with a second integrator for the titration switches, which has the same step size and
constraint tolerance. If you change a setting of your integrator later, the change applies to both. The dynamics
uses it from the next step on, and the switches from the next sweep on. You can heat a structure as in OpenMM:

```python
simulation.minimizeEnergy()
for T in (50, 100, 150, 200, 250, 298.15):
    integrator.setTemperature(T*kelvin)
    # the barostat has its own temperature
    simulation.context.setParameter(MonteCarloBarostat.Temperature(), T*kelvin)
    simulation.step(5000)
```

The acceptance of a move is calculated at the temperature that the integrator has at that time. The reference
energies, however, belong to the temperature at which they were calibrated (see {doc}`titration-settings`).
Start to titrate only when the system has reached this temperature.

A `System`, an integrator and a set of titration sites can only be used for one simulation. If you want a second
one in the same script, for example a replicate or a run at another pH, call `createSystem(...)`,
`LangevinMiddleIntegrator(...)` and `modeller.getTitrationSites()` again. A `System` that was already in a
simulation is refused, and so is a copy of it, because the states of the sites are written into its forces.

(platform-and-precision)=
If your script does not name a platform, the simulation runs on the fastest one, as in OpenMM. The precision is
different, however. The work of a titration switch is a sum of small differences between large energies. In
single precision, which is the default in OpenMM on a GPU, the round-off of this sum biases the acceptance of
the moves (see {doc}`../theory/finite-precision`). A `CpHSimulation` therefore uses mixed precision, unless you
choose another one in `platformProperties=`. Give these properties together with the platform that they belong
to:

```python
platform = Platform.getPlatformByName("CUDA")            # or "HIP", "OpenCL", "CPU"
simulation = CpHSimulation(modeller.topology, system, integrator, sites, pH=7.0,
                           platform=platform,
                           platformProperties={"DeviceIndex": "1"})  # the second GPU
```

If you add `"Precision": "double"` to the properties, the simulation uses double precision. With `"single"` it
gives a warning if it uses the NCMC engine. Mixed precision needs a GPU that can calculate in double precision,
and Apple GPUs cannot. A script that does not name a platform then runs on the CPU, with a warning. A
script that names OpenCL stops with an error that explains what to do.

For the replicas of a pH replica exchange, {func}`~protonica.replica_exchange.replicaPlatform` returns the
platform and its properties.

The CPU platform has no setting for the precision. It uses all processors of the machine. On a shared computer,
set the environment variable `OPENMM_CPU_THREADS` to the number of processors that you may use. Set it before
Python starts, because OpenMM reads it when it is imported. The property `Threads` alone is not enough, because
the part of OpenMM that calculates the long-range forces does not read it.

{meth}`~protonica.modeller.CpHModeller.addTitratableHydrogens` selects the residues that titrate. By default
these are all aspartates, glutamates, histidines, lysines, cysteines and tyrosines for which the force field has
protonation states. Two kinds of residue are left out, with a warning:

- A cysteine whose sulfur is bonded to another residue, in a disulfide bond or to a ligand.
- A residue at a chain end, such as Lys1 of lysozyme. Its side-chain states are those of a residue inside a
  chain, and they would overwrite the charges of its terminal amine or carboxylate.

To titrate only some of the side chains, pass a list of residue names (`residues=["ASP", "GLU"]`) or of
`Residue` objects. If the force field also has states for the termini (`ff19SB-constph.xml`, see
{doc}`force-fields`), `termini=True` titrates them as separate sites. A list of `(residue, "N" or "C")` pairs,
with `Residue` objects of `modeller.topology`, titrates only the termini in the list.

The modeller accepts the standard residue names (`ASP`, `GLU`, `HIS`, and so on) as well as the constant-pH
names of Amber (`AS4`, `GL4`, `HIP`). You can therefore prepare a structure a second time with another
selection. The modeller adds the hydrogens of the whole structure, including the titratable protons, and rotates
the carboxyl dummy protons into the Amber convention. It does not move any other atom of your structure.

The argument `pH=` decides which hydrogens the other residues get, and in which protonation state each site
starts. A site starts in the state that the p$K_\mathrm{a}$ of its model compound favors (see
{doc}`protonation-states`). This is not the pH of the simulation, which has its own argument `pH=`.

{meth}`~protonica.modeller.CpHModeller.getTitrationSites` returns the sites in the order of the residues. Each
site contains the atom indices of the structure at the time of the call. Call it after the last change to the
structure, which is `addSolvent` in this script.

The simulation above uses the default engine, `NCMCEngine()`. Its switches take 40 ps and let every atom relax.
{doc}`titration-settings` describes the settings of the engine and how to pass one.

## Setting the pH and running

You can give the pH of the solution to the constructor (`pH=7.0`), or assign it later to
{attr}`~protonica.cphsimulation.CpHSimulation.pH` (`simulation.pH = 7.0`). It is read again at every acceptance
test. You can therefore change it between runs, or during a run, to move along a titration curve. A run usually
starts with a minimization and a short equilibration without a log, followed by the production that you record:

```python
simulation.pH = 7.0
simulation.minimizeEnergy()
simulation.context.setVelocitiesToTemperature(temperature)
simulation.step(50_000)                       # 100 ps of dynamics only, for the density

simulation.titrationInterval = 1000
simulation.run(20_000)                        # equilibration, 20 sweeps, no record

simulation.resetTitrationStatistics()
simulation.reporters.append(ProtonationReporter("states.pro", 1000, systemName="protein"))
simulation.run(2_000_000)                     # production, 2000 sweeps, 2000 records
print(simulation.getTitrationStatistics())
```

The argument of `run` is a number of MD steps, and `titrationInterval` sets how much dynamics lies between two
sweeps. With a time step of 2 fs, 1000 steps are 2 ps. The barostat needs no further attention, and the same is
true for an `AndersenThermostat`. Both act during the dynamics and are inactive during every switch. A switch
runs at constant volume and with its own momenta.

(what-a-sweep-costs)=
**What a sweep costs.** Plan a run by its number of sweeps, because nearly all of the computing time goes into
them. A move is a switch of `perturbationSteps` times `propagationSteps` MD steps ({doc}`titration-settings`).
By default this is 20,000 steps, or 40 ps.

A sweep visits every site once, but a visit becomes a move only if it draws a state other than the current one.
For a lysine, a cysteine or a tyrosine this happens at half of the visits, and for a histidine at two thirds.
For an aspartate or a glutamate it happens at half of the visits while the residue is deprotonated. While it is
protonated, it happens at seven out of eight visits, because the proton can also change its place.

Lysozyme with 18 sites needs about ten switches per sweep. This is 200,000 MD steps, compared with the 1000
steps of dynamics between two sweeps. The 2000 sweeps of the run above are therefore 0.8 µs of dynamics, which
takes more than a day on one GH200 GPU. With a longer `titrationInterval`, the structure can move more between
two attempts, and this costs little. To make a sweep cheaper, titrate fewer sites (`residues=`) or use a
{ref}`pre-screen <inherent-pka-prescreen>`, which leaves out most of the switches that have little chance of
being accepted.

{meth}`~protonica.cphsimulation.CpHSimulation.getTitrationStatistics` returns how many moves the run attempted
and how many it accepted. Look at the acceptance rate first. For a model compound at its pKa, a low value points
to a poorly tuned switch rather than to the physics (see {doc}`titration-settings`). In a protein the acceptance
rate is typically a few percent. At any one pH, most sites are far from their pKa, and their moves are rightly
rejected. For a protein, look instead at how often each site changes its state ([below](#is-it-converged)).

If you print the statistics, you get one line of text. The numbers are available as attributes. `numAttempts`
counts the moves, so it is smaller than the number of sweeps times the number of sites:

```python
statistics = simulation.getTitrationStatistics()
statistics.numAttempts, statistics.numAccepted, statistics.acceptanceRate
```

{meth}`~protonica.cphsimulation.CpHSimulation.resetTitrationStatistics` sets the counts back to zero. The script
above calls it after the equilibration, so that the counts describe only the production.

The protonation log is written by a {class}`~protonica.reporters.ProtonationReporter`, which you add to
`simulation.reporters` like the reporter of a trajectory. Every `reportInterval` steps (its second argument) it
appends one record with the step, the time, the pH, and the state of every site. Nothing is recorded before you
add the reporter. This is why the equilibration above is not in the log.

As with OpenMM's reporters, an existing file is replaced, unless you pass `append=True` to continue it.
Only one reporter can write to a log, because two reporters with the same file would overwrite each other's
records. If you create two new reporters for one file, the second one is refused before the run takes a step. A
running reporter stops with an error at its next record if another reporter has written to its log, or if the
log was removed or replaced. The log is also replaced if you create a second reporter for it without
`append=True`.

Reporters write during the dynamics. If a record and a sweep fall on the same step, the record is written first.
It contains the states in which the dynamics ran up to this step, and it belongs to the same instant as a
trajectory frame of this step. The log therefore starts with the states in which the run started. The states
after the last sweep are not in the log. They are in the simulation, and in a state or checkpoint that you save
from it.

The report interval can be different from the titration interval. If it is longer, only some of the sweeps are
recorded. If it is shorter, the records between two sweeps repeat each other.

{meth}`~protonica.cphsimulation.CpHSimulation.runForClockTime` is the version of `run` for a given wall-clock
time, and it has the same arguments as the OpenMM method with this name. It alternates dynamics and sweeps at
the same interval until the time is up. At the end it writes a checkpoint or a state file, and with
`checkpointInterval` it also writes them during the run. The clock is read after each sweep, so the run can take
longer than you asked for by at most one block of dynamics and one sweep.

Some mistakes that the OpenMM method accepts, or notices too late, are refused here. These are a negative time,
a `checkpointInterval` of zero, and a file that cannot be written, for example because its folder does not
exist. The file is checked before the run. Otherwise the error would come when the file is first written, and by
then the time would be used up with nothing to continue from.

```python
simulation.runForClockTime(23.5*hours, checkpointFile="run.chk",
                           checkpointInterval=1*hours)
```

## Saving and continuing a run

You save and continue a run as in OpenMM, with `saveState` and the argument `state=` of the constructor. The
next job has to build its simulation from the same atoms. If ions are placed at random, adding the solvent a
second time does not give the same box. The first job therefore also writes the solvated structure:

```python
# in the first job, after addSolvent
PDBFile.writeFile(modeller.topology, modeller.positions, "solvated.pdb", keepIds=True)
...
# at the end of the job
simulation.saveState("run.xml")
```

```python
pdb = PDBFile("solvated.pdb")                   # in the next job
modeller = CpHModeller(pdb.topology, pdb.positions)
modeller.addTitratableHydrogens(forcefield)     # only finds the sites, adds nothing
sites = modeller.getTitrationSites()
...                                             # same System and integrator as before
simulation = CpHSimulation(modeller.topology, system, integrator, sites,
                           pH=7.0, titrationInterval=1000,
                           state="run.xml")     # continue from the file
simulation.reporters.append(ProtonationReporter("states.pro", 1000, append=True))
simulation.run(2_000_000)
```

Give `addTitratableHydrogens` the same arguments as in the first job (`pH=`, `residues=`, `termini=`).

`loadState("run.xml")` does the same for a simulation that you have already built. For a restart on the same
machine you can use `saveCheckpoint` and `loadCheckpoint`, and a `CheckpointReporter` among the reporters saves
during the run. OpenMM saves the protonation state of every site together with the coordinates, the velocities,
the box, the step and the time. `state=`, `loadState` and `loadCheckpoint` all restore it, so the run continues
from the states in which it stopped. The step count is saved too, so the sweeps continue at the same multiples
of the titration interval.

The files do not contain the following:

- The pH of the solution and the titration interval. You set them as for a new run.
- The statistics of the moves. A new simulation counts them from zero.
- The random numbers that decide the moves. If you give a run the same `seed=` as the run that it continues,
  these numbers are repeated, so leave `seed=` out or change it. {doc}`titration-settings` explains how to go on
  in the same sequence. The random numbers of the dynamics are in a checkpoint but not in a state.

Like every reporter, a `CheckpointReporter` writes before the sweep of its step, and a run makes no sweep at the
step where it starts. A run that continues from such a file therefore leaves out one sweep, which does no harm.

After loading a file, the simulation still runs the switch that it ran before, whatever the settings were when
the file was written. This concerns the engine, its `freeze` selection and its switch length, and the
temperature of the integrators. The temperature and pressure of a barostat and the temperature of an Andersen
thermostat are parameters of the Context. They come from the file, as in any OpenMM simulation.

To equilibrate without titration, call `simulation.step(n)`. It makes no moves, and every site keeps its state.

You can also equilibrate with a plain OpenMM `Simulation` of the same `System`, because `state=` and `loadState`
accept the state that it saves. Such a file contains no protonation states. The sites then keep the states that
they have, and a warning says so. Be careful with this, because the plain simulation ran with every site in the
first state that the force field lists. This is the deprotonated state of a carboxylate and the protonated state
of the other side chains. In your simulation, however, a site starts in the state that is favored at the pH of
`addTitratableHydrogens`. With the default pH of 7.0 this is another state for every histidine, and at pH 2.0
for every carboxylate. The water of such a site was then equilibrated around the wrong charges, and a box that
is neutral with its ions was charged. With `pH=None` every site starts in its first state, and the two
simulations agree.

If a run cannot be continued from a file, the file is refused before anything is loaded, and the simulation
stays as it was. `state=` refuses the file before the `System` is changed, so you can make the call again. The
following files are refused:

- A state that is incomplete.
- A state with another number of particles.
- A state with a parameter of a force that the `System` does not have, such as the barostat or the restraints of
  the equilibration.
- A state that was written for other titration sites. These can be other residues, or the same residues in
  another order. Build the simulation with the same sites, in the same order, as when the file was saved.
- A state in which a site is between two protonation states, as in a lambda window of a calibration.

The error explains what to do. For a file of the last kind, it also explains how to load it as it is.

Two ways of loading bypass all of this, because they act only on the Context. These are
`simulation.context.setState(...)` and `simulation.context.loadCheckpoint(...)`. After either of them, call
`simulation.protonation.pullCurrentState()` to take over the protonation states. Otherwise the next `run` or
`titrate` continues from the states that the simulation had before, and gives a warning. Only the protonation
states are taken over in this way. The `freeze` selection and the switch length are then those of the file. If
the file may have been written with other settings, load it through the simulation.

`simulation.context.reinitialize()` puts every site into the state in which the simulation was built, unless you
call it with `preserveState=True`. The next `run` or `titrate` then restores the states of the simulation.

## Reading the results

### Titration curves and pKa

For a pKa you need the protonated fraction at several pH values, and there are two ways to get it. The first is
a separate run for each pH, each in its own job. Every run then samples only the conformations that it happens
to reach, and the curves of residues that interact with each other can be irregular. The second is a
{doc}`pH replica exchange <replica-exchange>`, in which the runs swap their pH, so that conformations travel
across the whole pH range. We recommend this for a protein.

```{important}
In explicit water a protein titrates as if the pH were lower than the one that you set. For lysozyme with 1 nm
of padding, the difference is more than one unit. The reason is that less of its box is water than in the boxes
of the calibration. The analysis corrects the pKa values for this and says so below the table. It reads the
offset from the logs, but older logs do not contain it (see {ref}`protein-box-offset`).
```

{mod}`protonica.analysis` turns a set of protonation logs into titration curves and fitted pKa values. These can
be the logs of runs at several pH values, with one log for each run, or the logs of the replicas of a
{doc}`pH replica exchange <replica-exchange>`. The records are grouped by the pH that each of them contains, so
both kinds are read in the same way.

For a replica exchange, use the logs that the replicas wrote, and not the ones that `protonica demux` has sorted
by pH. In the sorted logs, a swap of two replicas looks like a change of state.

```python
from protonica import TitrationCurves

curves = TitrationCurves.fromLogs("results/*.pro")  # paths or glob patterns
curves.printTable()                                 # the fitted pKa of each site
curves.writeCSV("titration.csv")                    # the fractions and their errors
curves.writeJSON("pka.json")                        # the pKa values and the fractions
curves.plot("titration.png")                        # needs matplotlib

for site in curves.sites:
    print(site.label, site.pKa, site.note)          # the note rates the pKa
    print([(p.correctedPH, p.fraction) for p in site.points])  # p.pH is the pH of the run
```

```{figure} ../_static/titration-curves-example.png
:alt: Four titration curves, for an aspartate, a glutamate, a histidine and a tyrosine. Each panel shows the protonated fraction at pH 1 to 9 as points with error bars, a Hill curve through them, a line at the fitted pKa, and its value. The panel of the tyrosine says that it barely titrates in range.

The figure that `plot(..., columns=2)` draws, here with invented records of four sites. The names are those of
the force field. AS4 and GL4 are aspartate and glutamate with their four places for a proton, and HIP is
histidine. The tyrosine only begins to titrate at the highest pH of the runs, so it has no pKa.
```

For each site and pH, the protonated fraction is the share of the records in which the site is in its most
protonated macrostate. A burn-in is left out first, which is 40 % of the run by default (`burnin=0.4`). Each
fraction has a block-averaged standard error and a verdict on its convergence. The curves are fitted to the Hill
equation $f(\text{pH}) = 1/(1 + 10^{n(\text{pH} - \text{p}K_a)})$.

The error of a pKa follows from the errors of the fractions. It is larger if the points scatter around the curve
by more than these errors. In a replica exchange, the fractions at neighboring pH values rise and fall together,
because the replicas take their states along. If a site changes its state slowly, the fractions also stay high
or low for a while. The error allows for both effects. Sometimes the curve is so steep that only one or two
points determine it. The error is then at most that of a pKa that could lie anywhere between the pH values on
either side.

Two more things are checked, and the error is never smaller than either of them allows:

- **How often the site changed its state.** The changes are counted at all pH values together, without those in
  the burn-in. After $K$ changes, the error of a pKa is at least about $2/(\ln 10\,\sqrt{K})$, for separate runs
  as well as for an exchange. This is 0.2 for 19 changes and 0.1 for 75. If all logs together contain fewer than
  six changes, no error is given.
- **How much the logs differ.** A site can change its state all the time while the protein around it hardly ever
  changes its shape. If the proton is bound more strongly in one shape than in another, the pKa is as uncertain
  as the time spent in each shape. The replicas of an exchange then differ from one another, and so do
  replicates. With a single run at each pH you cannot see this. Its error can be several times too small, and no
  note says so.

If every job of an exchange wrote a separate log for each replica, the logs of one replica are found by the
order of their names. Name them in the same way in every job, for example `job2_replica_0.pro`.

The burn-in at a pH is over after 40 % of the records at this pH and after 40 % of the MD steps from the first
of them to the last. Both conditions have to be met.

If a job was killed and another one continued from its files, both belong to the same run, although the last
steps were made twice. The second job may have written a separate log. A log that begins later than another one
is treated as the log of a later job. If the first job at a pH failed and was started again, leave out the log
of the failed job. It looks like a replicate, and a part of the burn-in would be included in the average.

You can analyze the logs of several replicates together under two conditions. The replicates have to write their
records at the same steps, from the first one on, and each of them has to keep one log (or one for each replica
of its exchange). The burn-in is then removed from each replicate.

In all other cases, analyze one replicate at a time. If the records begin at different steps or have different
intervals, a replicate that begins later is treated as a later job. Good records of a shorter replicate can then
be lost, or a part of a burn-in can be kept, without a warning. If every job of a replicate wrote a separate
log, the steps do not show which replicate a job continued. In this case a warning says so.

You can run the same analysis from the command line ({ref}`the-protonica-command`):

```bash
protonica analyze "results/*.pro" --out-prefix my_protein
```

This command prints the table. It also writes the fractions (`my_protein_titration.csv`), the fits
(`my_protein_pka.json`) and, with matplotlib, the curves. One or two pH values are too few for a pKa, and the
command then prints the fractions instead.

You can compare the fitted values with values from an experiment. Use `curves.printTable({35: 6.2, 52: 3.7})`,
or the option `--reference` with a JSON file that contains `{"35": 6.2, "52": 3.7}`. The table then also shows
the deviation of each site, and the mean absolute error and the root mean square error of all sites. A pKa that
is only a guess, or that is based on fewer than six changes, is left out of these averages and named below the
table.

A number stands for the residue with this number in every chain. If the chains differ, add the name of the
chain, as `("A", 52)` in Python or `"A:52"` in the file. A number with an insertion code is written as text,
`"52A"`.

The last column of the table is a note. If a pKa has a note, look at its curve before you quote the value. In
the notes, a run is named by the pH that you gave it. A pKa, and the values between which it lies, are corrected
for the box.

| Note | Meaning |
| --- | --- |
| `all or nothing at every pH, so the pKa is between 3.6 and 4.4` | At every pH, the site was protonated or deprotonated nearly all the time. Every curve through the gap fits equally well, so there is no error and no Hill coefficient. Run pH values in between. |
| `under-sampled at pH 4`, `still drifting at pH 4` | The fraction at a pH where the curve falls has this [verdict](#is-it-converged). |
| `under-sampled, only 12 changes of state in all logs` | In a replica exchange, the swaps also cause transitions at a pH. Very few of these transitions were real changes of the state of the site. |
| `4 changes of state in all logs, too few for an error` | The pKa is based on a handful of accepted moves, and its error is not known. |
| `no change of state in any log` | The fractions are those of the states in which the runs began, so no pKa is given. |
| `Hill n at its bound` | The points are steeper or flatter than any curve that is fitted (*n* from 0.1 to 5). |
| `barely titrates in range`, `pKa outside sampled pH (extrapolated)` | The curve falls beyond the pH values of the runs. The pKa is a guess and has no error. |

### Is it converged?

Check three things, in this order:

1. **Transitions.** Every site needs many protonation changes at the pH values near its pKa. The CSV file and
   {class}`~protonica.analysis.TitrationCurves` report them for each site and pH, with one of these verdicts:

   - `UNDER-SAMPLED` means fewer than 30 transitions.
   - `STILL DRIFTING` means that the first and the second half of the records, or two replicates, differ by more
     than three times the error of the difference. This also happens by chance, for about one equilibrated series
     in fifty. In a protein with many sites, one or two of these notes are therefore normal.
   - `equilibrated within error` means that neither of these was found. This is no proof, because a slow drift
     can hide in the error.

   Far from the pKa of a site, few transitions are expected and do no harm. The note in the table does not count
   them.
2. **Smooth curves.** The protonated fraction should fall monotonically with pH. A point that is out of line
   usually means a slow conformational change, and pH replica exchange is the remedy.
3. **Independent replicates.** The error bars of a single run measure the noise *within* that run, and they
   underestimate the real uncertainty. For lysozyme, two independent replica-exchange runs of 150 ns and 419 ns
   (with the {doc}`hybrid engine <hybrid-solvent>`) differed by 0.2 pKa units per site on average, and by 0.7 at
   Asp48. This is one and a half times as much as their own error bars say. For numbers that you want to
   publish, run at least two independent replicates, analyze each of them separately, and compare them.

### The raw log

The protonation log is a binary file that survives a crash. Its extension `.pro` is a convention and not a
requirement. {func}`~protonica.io.loadLog` reads the whole file into memory. For long runs,
{func}`~protonica.io.iterRecords` reads one record at a time:

```python
from protonica.io import loadLog

data = loadLog("states.pro")
# {residueId: {"name", "chain", "resSeq", "insertionCode",
#              "possible_states", "protonCounts"}}
residues = data["residues"]
# one entry per report
records = data["records"]

for res_id, meta in residues.items():
    series = [rec["states"][res_id] for rec in records]
    print(meta["name"], meta["resSeq"], "->", series[:5])
```

Each record contains the MD step, the simulation time, the pH, and the index of the protonation state of every
site at that step. If the offset of the box is known, the record also contains it in pH units (`"boxOffset"`,
see {ref}`protein-box-offset`). The indices are small integers, and their meaning is different for each residue.
{doc}`protonation-states` explains what they mean and how to read or preset them.

The header of the log contains the system name, the ionic strength, and the temperature at which the run
continues once you have added the reporter. Add the reporter after you have heated the system, and not before.
For each site, the header contains the residue name, the chain, the sequence number, the list of possible state
indices, and the number of protons in each of these states.

### The protonation states of saved frames

A trajectory file has no field for the protonation states. If you write a protonation log at the same interval
as the trajectory, its records match the frames only as long as you add and continue both reporters together. To
connect the states to the frames themselves, write the trajectory through a
{class}`~protonica.reporters.FrameLogReporter`:

```python
simulation.reporters.append(FrameLogReporter(XTCReporter("traj.xtc", 5000),
                                             "traj.frames.pro"))
```

If you continue a run with both files, pass `append=True` to both reporters:

```python
simulation.reporters.append(FrameLogReporter(XTCReporter("traj.xtc", 5000, append=True),
                                             "traj.frames.pro", append=True))
```

The trajectory reporter writes its file as usual. Each time it writes a frame, one record is added to the frame
log `traj.frames.pro`. The frame log has the same format as the protonation log, and you read it with the same
functions. `loadLog("traj.frames.pro")["records"][i]` therefore contains the step, the time, the pH and the
states of frame `i`.

Add this reporter after you have set the pH. Like the protonation log, the frame log is opened when the
simulation takes its first step with the reporter, and a simulation without a pH is refused at that point. In a
pH replica exchange, the same file is used to sort the frames by pH, as described in {doc}`replica-exchange`.

# Running constant-pH MD

## The loop

A constant-pH run interleaves two samplers. Structural MD propagates ordinary dynamics at fixed
protonation, using integrator 0 with all atoms mobile. An NCMC titration sweep then lets every titratable
site attempt one change of protonation state, each through a short nonequilibrium switch during which,
by default, only the solvent relaxes. (With the {doc}`hybrid engine <hybrid-solvent>` each attempt is
decided instead in Generalized Born and applied instantly; everything on this page holds for both.)

Each sampler has a verb of its own, and a third alternates them:

| Call | What it does |
|---|---|
| `simulation.step(n)` | `n` steps of dynamics, as in any OpenMM simulation. It never titrates. |
| {meth}`simulation.titrate() <protonica.cphsimulation.CpHSimulation.titrate>` | One titration sweep. The step count and the time do not move. |
| {meth}`simulation.run(n) <protonica.cphsimulation.CpHSimulation.run>` | `n` steps of dynamics, with a sweep whenever the step count reaches a multiple of `titrationInterval`. |

```python
from protonica import ProtonationReporter

simulation = CpHSimulation(topology, system, integrator, sites,
                           pH=7.0, titrationInterval=1000)
simulation.reporters.append(ProtonationReporter("states.pro", 1000, systemName="protein"))
simulation.run(1_000_000)                 # 2 ns at a 2 fs step, with a sweep every 2 ps
```

{attr}`~protonica.cphsimulation.CpHSimulation.titrationInterval` is the number of MD steps between two
sweeps. It is given to the constructor (500 steps where it is left out) and can be assigned afterwards
(`simulation.titrationInterval = 1000`). The sweeps fall on the multiples of it in the simulation's own step
count, not on the calls: at an interval of 500, `run(1500)` from step 0 makes its sweeps at steps 500,
1000 and 1500, and a second `run(1500)` at 2000, 2500 and 3000. No sweep is made at the start of a call,
so a run split over several calls, and one continued from a checkpoint, keep a single cadence. For any
other schedule the two pieces are there to be combined: `simulation.step(250)` followed by `simulation.titrate()`,
in a loop, is a sweep every 250 steps counted from wherever the loop starts.

```{raw} html
<figure class="align-center">
```
```{raw} html
:file: ../_static/run-loop.svg
```
```{raw} html
<figcaption><p><span class="caption-text">Two calls of <code>run(1500)</code> at a <code>titrationInterval</code> of 500, and what happens at one of its multiples.</span></p></figcaption>
</figure>
```

A sweep visits every site exactly once. A site with no titrating neighbor changes state on its own,
whereas a neighboring pair may instead exchange a proton (see {doc}`titration-settings`). Each attempt is
accepted or rejected by the semi-grand {doc}`acceptance criterion <../theory/acceptance-criterion>`. The
protonation states are written to the protonation log by a reporter, described
[below](#setting-the-ph-and-running).

## Building a system

A simulation is built as in an OpenMM script. Read the coordinates, make the residues titratable with
{class}`~protonica.modeller.CpHModeller`, which adds the titratable protons, solvate, take the titration sites, build
the `System`, construct the integrator, and hand everything to {class}`~protonica.cphsimulation.CpHSimulation`:

```python
from openmm import *
from openmm.app import *
from openmm.unit import *
from protonica import *

temperature = 298.15*kelvin

pdb = PDBFile("protein.pdb")
forcefield = CpHForceField("amber10-constph.xml", "tip3p.xml")

modeller = CpHModeller(pdb.topology, pdb.positions)
modeller.addTitratableHydrogens(forcefield, pH=7.0)    # all that the force field titrates
modeller.addSolvent(forcefield, model="tip3p", padding=1.2*nanometers, neutralize=False)
sites = modeller.getTitrationSites()                   # after the last structural change

system = forcefield.createSystem(modeller.topology, nonbondedMethod=PME,
                                 nonbondedCutoff=1.0*nanometers, constraints=HBonds)
system.addForce(MonteCarloBarostat(1.0*bar, temperature))
integrator = LangevinMiddleIntegrator(temperature, 1.0/picosecond, 2.0*femtoseconds)

simulation = CpHSimulation(modeller.topology, system, integrator, sites, pH=7.0)
simulation.context.setPositions(modeller.positions)
```

A structure with crystal waters or ligands is cleaned first, with the methods that `CpHModeller` has from OpenMM's
`Modeller` (`modeller.deleteWater()`, `modeller.delete(...)`). A box with salt (`ionicStrength=0.1*molar`) needs
parameters for its ions, `ions_jc_tip3p.xml` for TIP3P, named with the other files of the force field.

The conditions matter as much as the force field. The reference energies that ship with Protonica were calibrated
with PME and a cutoff of 1.0 nm, at 298.15 K and 1 bar. Without the barostat the box keeps the density that
`addSolvent` packs it with, which is several percent too low and shifts the pKa of a carboxylate by a few tenths.

The arguments with a dimension that this guide uses (`padding`, `nonbondedCutoff`, `pressure`,
`ionicStrength`, `temperature`, the move set's `cutoff`, the hybrid engine's `saltConcentration`)
take an `openmm.unit` quantity, as OpenMM's own arguments do: `padding=1.2*nanometers`,
`pressure=1.0*bar`, `ionicStrength=0.15*molar`. A bare number is read in the unit OpenMM
would read it in (nm, bar, K, mol/L, and radians for an angle). What comes back, the fields of a
result or an attribute such as `MoveSet.cutoff`, is a plain number in the unit its description
gives.

The reference energies are found from what was built: the force field of the sites, the water model and the engine
(see {doc}`titration-settings`). Tables are bundled for amber10 in TIP3P and for ff19SB in OPC water. Another
combination needs a table of its own, passed as `referenceEnergies=`.

The integrator is the one any OpenMM script builds, and it stays the script's: `simulation.integrator` is that object. The
simulation puts it into a compound integrator beside the propagator of the titration switches, which runs at the same
step size and constraint tolerance. What the script sets on it later is in force for both, for the dynamics from the
next step on and for the switches from the next sweep on. A structure is heated as in OpenMM:

```python
simulation.minimizeEnergy()
for T in (50, 100, 150, 200, 250, 298.15):
    integrator.setTemperature(T*kelvin)
    # the barostat has a temperature of its own
    simulation.context.setParameter(MonteCarloBarostat.Temperature(), T*kelvin)
    simulation.step(5000)
```

The acceptance of a move is computed at the temperature that the integrator has at the time, and the reference energies
belong to the temperature they were calibrated at (see {doc}`titration-settings`), so titrate once it is reached.

The `System`, the integrator and the titration sites serve one simulation. A second one in the same script, a replicate
or one at another pH, gets new ones: `createSystem(...)`, `LangevinMiddleIntegrator(...)` and
`modeller.getTitrationSites()` are called again. (A `System` that was in a simulation is refused, and so is a copy of
it: the states of the sites are written into its forces.)

(platform-and-precision)=
A script that names no platform gets the fastest one there is, as in any OpenMM simulation. What differs is the
precision. The work of a titration switch is a sum of small differences between large energies, whose round-off
in single precision, OpenMM's default on a GPU, biases the acceptance of the moves (see
{doc}`../theory/finite-precision`). So a `CpHSimulation` computes in mixed precision, unless
`platformProperties=` name another one. They are given together with the platform that they belong to:

```python
platform = Platform.getPlatformByName("CUDA")            # or "HIP", "OpenCL", "CPU"
simulation = CpHSimulation(modeller.topology, system, integrator, sites, pH=7.0,
                           platform=platform,
                           platformProperties={"DeviceIndex": "1"})  # the second GPU
```

With `"Precision": "double"` among them it computes in double precision, and with `"single"` it warns. Mixed
precision needs a GPU that can compute in double precision, which those of Apple cannot: a script that names no
platform then runs on the CPU, with a warning, and one that names OpenCL gets an error that says what to do.

The replicas of a pH replica exchange get theirs from {func}`~protonica.replica_exchange.replicaPlatform`. The CPU
platform has no such choice to make.

{meth}`~protonica.modeller.CpHModeller.addTitratableHydrogens` makes titratable every aspartate,
glutamate, histidine, lysine, cysteine, and tyrosine that the force field has protonation states for.
A cysteine whose sulfur is bonded to another residue, in a disulfide bond or with a ligand on it, is left
out with a warning, and so is a residue at a chain end (such as lysozyme's Lys1): its side-chain states are
those of a residue inside a chain and would overwrite the charges of its terminal amine or carboxylate. Where
the force field titrates the termini (`ff19SB-constph.xml`, see the force-field guide), `termini=True`
titrates them as sites of their own, and a list of `(residue, "N" or "C")` pairs, with `Residue` objects
of `modeller.topology`, titrates only those. Without `residues=` every such side chain titrates, whereas
a list of residue names (`residues=["ASP", "GLU"]`) or of `Residue` objects titrates only those. The
modeller accepts either standard residue names (`ASP`, `GLU`, `HIS`, and so on) or the AMBER constant-pH
names (`AS4`, `GL4`, `HIP`) and reconciles them internally, so a structure that it has prepared once can be
prepared again with another selection. It adds the hydrogens of the whole
structure, the titratable protons among them, and rotates the carboxyl dummy protons into the AMBER
convention; no other atom that the structure came with is moved. `pH=` says which hydrogens the residues
that do not titrate get, and in which protonation state each site starts, the one its model
p$K_\mathrm{a}$ favors (see {doc}`protonation-states`); it is not the pH of the simulation, which has a
`pH=` of its own.
{meth}`~protonica.modeller.CpHModeller.getTitrationSites` returns the sites in the order of the
residues, each with the atom indices of the structure as it is at the call, which is why it comes after
the last change to the structure, here after `addSolvent`. The simulation
is built with the default engine, `NCMCEngine()`, which holds the protein fixed during each switch so
that only the water responds (`freeze="solute"`). The engine's other settings, and how to pass one,
are described in {doc}`titration-settings`.

## Setting the pH and running

The solution pH is given to the constructor (`pH=7.0`) or assigned
({attr}`~protonica.cphsimulation.CpHSimulation.pH`: `simulation.pH = 7.0`), and it is read afresh
at every acceptance, so it can be changed between runs, or during one, in order to walk along a
titration curve. A run is usually preceded by minimization and a short unlogged equilibration, and then
recorded in production:

```python
simulation.pH = 7.0
simulation.minimizeEnergy()
simulation.context.setVelocitiesToTemperature(temperature)
simulation.step(50_000)                       # 100 ps of dynamics alone, for the density

simulation.titrationInterval = 1000
simulation.run(20_000)                        # equilibration: 20 sweeps, nothing recorded

simulation.resetTitrationStatistics()
simulation.reporters.append(ProtonationReporter("states.pro", 1000, systemName="protein"))
simulation.run(2_000_000)                     # production: 2000 sweeps, 2000 records
print(simulation.getTitrationStatistics())
```

The argument of `run` is a number of MD steps, and `titrationInterval` sets how much dynamics separates
one sweep from the next. With a 2 fs step, 1000 steps corresponds to 2 ps. The barostat needs no
further attention, and neither would an `AndersenThermostat`: both act during the dynamics and are held inactive
for the duration of every switch, which runs at constant volume and with momenta of its own.

(what-a-sweep-costs)=
**What a sweep costs.** Plan a run by its number of sweeps, because nearly all of the computing goes into them. A move
is a switch of `perturbationSteps` times `propagationSteps` MD steps ({doc}`titration-settings`), 20 000 by default, or
40 ps. A sweep visits every site once, and a visit becomes a move if it draws another state than the one the site has:
half of the visits to a lysine, a cysteine or a tyrosine do, and two thirds of those to a histidine. An aspartate or a
glutamate moves at half of the visits while it is deprotonated, and at seven in eight while it is protonated, because its
proton can also change its place. For lysozyme, with 18 sites, that is about ten switches a sweep, or 200 000 MD steps,
beside the 1000 steps of dynamics from one sweep to the next. The 2000 sweeps of the run above are then 0.8 µs of
dynamics, which takes more than a day on one GH200 GPU. A longer `titrationInterval` lets the structure move more
between two attempts and costs little. Fewer sites (`residues=`) and a {ref}`pre-screen <inherent-pka-prescreen>`, which
leaves out most of the switches that have little chance, make a sweep cheaper.

{meth}`~protonica.cphsimulation.CpHSimulation.getTitrationStatistics` says how many moves the run
attempted and how many it accepted. The acceptance rate is the first quantity to check. For a model compound at its
pKa a low value points to a poorly tuned switch rather than to the physics (see {doc}`titration-settings`). In a
protein it is typically a few percent, as most sites are far from their pKa at any one pH and rightly refuse to
change; what counts there is how often each site changes ([below](#is-it-converged)). Printed, the statistics are
one line; the numbers are its attributes (`numAttempts` counts the moves, and is less than the number of sweeps times
that of sites, as above):

```python
statistics = simulation.getTitrationStatistics()
statistics.numAttempts, statistics.numAccepted, statistics.acceptanceRate
```

{meth}`~protonica.cphsimulation.CpHSimulation.resetTitrationStatistics` starts the counts again, after the
equilibration above, so that they describe the production alone.

The protonation log is written by a {class}`~protonica.reporters.ProtonationReporter` among
`simulation.reporters`, like a trajectory. Every `reportInterval` steps (its second argument) it appends one
record: the step, the time, the pH, and the state of every site. What runs before the reporter is
appended is not recorded, which is how the equilibration above stays out of the log. As with OpenMM's
reporters, an existing file is replaced unless `append=True` is passed, which continues it. A log has
one writer, since two reporters given the same file would overwrite each other's records. Of two new
reporters the second is refused before the run takes a step. A reporter whose log is written to by
another one, or is removed or replaced while it runs (a reporter made without `append=True` replaces
the file, also one that another reporter still writes), is stopped with an error at its next record.
Reporters
write during the dynamics, so at a step where a record and a sweep fall together the record comes
first: it holds the states the dynamics up to that step ran in, the same instant a trajectory frame
written at that step shows. The log therefore starts with the states the run started from; the states
the last sweep ended in are in the simulation (and in a state or checkpoint saved from it), not in the
log. The report interval need not be the titration interval. With a larger one only every so many
sweeps are recorded, and with a smaller one the records between two sweeps repeat.

{meth}`~protonica.cphsimulation.CpHSimulation.runForClockTime` is `run` for a wall-clock budget, with
the arguments of OpenMM's method of that name: it alternates dynamics and sweeps in the same cadence
until the time is up, and writes a checkpoint or a state file at the end and, with
`checkpointInterval`, on the way. The clock is read after each sweep, so the budget is overrun by at
most one block of dynamics and one sweep. It refuses what OpenMM's method lets pass or meets too
late: a negative time, a `checkpointInterval` of zero, and a file it could not write (in a directory
that does not exist, say), which is looked at before the run and not at the first writing, when the
budget would be spent with nothing to continue from.

```python
simulation.runForClockTime(23.5*hours, checkpointFile="run.chk",
                           checkpointInterval=1*hours)
```

## Saving and continuing a run

A run is saved and continued as in OpenMM, with `saveState` and the constructor's `state=`. The next job builds its
simulation of the same atoms, so the first one also writes the solvated structure (a box is not solvated twice in the
same way where ions are placed at random):

```python
# in the first job, after addSolvent
PDBFile.writeFile(modeller.topology, modeller.positions, "solvated.pdb", keepIds=True)
...
# at its end
simulation.saveState("run.xml")
```

```python
pdb = PDBFile("solvated.pdb")                   # in the next job
modeller = CpHModeller(pdb.topology, pdb.positions)
modeller.addTitratableHydrogens(forcefield)     # they are there: this finds the sites
sites = modeller.getTitrationSites()
...                                             # the System and the integrator, as before
simulation = CpHSimulation(modeller.topology, system, integrator, sites,
                           pH=7.0, titrationInterval=1000,
                           state="run.xml")     # goes on from the file
simulation.reporters.append(ProtonationReporter("states.pro", 1000, append=True))
simulation.run(2_000_000)
```

What `addTitratableHydrogens` was given in the first job (`pH=`, `residues=`, `termini=`) it is given again.

`loadState("run.xml")` does the same for a simulation that is built already, `saveCheckpoint` and
`loadCheckpoint` are there for a restart on the same machine, and a `CheckpointReporter` among the reporters
saves on the way. The protonation state of every site is part of what OpenMM saves, next to the coordinates,
the velocities, the box, the step and the time, and all three take it over, so the run continues from the
states it stopped in. The step count is saved too, so the sweeps go on at the same multiples of the
titration interval.

Not saved are the solution pH and the interval, which are set as for a new run, the statistics of the moves,
which a new simulation counts from zero, and the random numbers that decide the moves. A run that is given the
`seed=` of the one it continues repeats those, so leave `seed=` out or change it; {doc}`titration-settings`
tells how to go on in the same sequence. (Those of the dynamics are in a checkpoint and not in a state.)
A `CheckpointReporter` writes before the sweep of its step, as every reporter does, and a run makes no sweep where it
starts. So a run that goes on from such a file leaves that one sweep out, which does no harm.

The switch the simulation runs stays the one it ran before the load, whatever the file was written under:
its engine, its engine's `freeze` selection and switch length, the temperature of its integrators. The
temperature and pressure of a barostat, and the temperature of an Andersen thermostat, are parameters of the
Context and come from the file, as they do in any OpenMM simulation.

To equilibrate without titration, call `simulation.step(n)`, which makes no moves: every site keeps its state. `state=`
and `loadState` also take a state that a plain OpenMM `Simulation` of the same `System` saved. Such a file holds
no protonation states: the sites keep the ones they have, and a warning says so. But the plain simulation ran
with every site in the first state that the force field lists (a carboxylate deprotonated, the other side chains
protonated), and a site need not start in that one: it starts in the state that is favored at the pH of
`addTitratableHydrogens`. At its default, 7.0, every histidine differs, and at 2.0 every carboxylate. The water of
such a site was then equilibrated around other charges, and a box that its ions make neutral was charged. With
`pH=None` every site starts in that first state, and the two agree.

A file the run cannot be continued from is refused before anything is loaded, and the simulation is left
as it was (`state=` refuses it before the `System` is touched, so the call can be made again): a state
that breaks off, one of another number of particles, one that holds the parameter of a force that the
`System` does not have (the barostat or the restraints of the equilibration), one written for other
titration sites (other residues, or the same ones listed in another order; build the simulation with the
sites, in the order, the file was saved with), and one in which a site sits between two states, as in a
lambda window of a calibration. The error says what to do, and how to load a file of the last kind as it
is.

Two ways of loading bypass all this, because they act on the Context alone: `simulation.context.setState(...)`
and `simulation.context.loadCheckpoint(...)`. After either, `simulation.protonation.pullCurrentState()` takes the
protonation states over; otherwise the next `run` or `titrate` continues from the states the simulation
had before, and warns that it does. The states are all it takes over: the freeze selection and the switch
length are then the file's, so load through the simulation whenever the file may have been written
under another protocol. `simulation.context.reinitialize()` puts every site into the state that the simulation was built in,
unless it is called with `preserveState=True`; the next `run` or `titrate` puts the simulation's own states back.

## Reading the results

### Titration curves and pKa

A pKa needs the protonated fraction at several pH values. There are two ways to get them. With one run for each
pH, each a job of its own, every run samples only the conformations that it happens to reach, and the curves of
residues that interact can come out ragged. In a {doc}`pH replica exchange <replica-exchange>`, the runs swap their
pH, so conformations travel across the whole range; this is what we recommend for a protein.

```{important}
In explicit water a protein titrates as if the pH were lower, by about one unit for lysozyme with 1 nm of padding, because
less of its box is water than of the calibration's. The analysis corrects the pKa for that, and says so under the table. It
knows the offset from the logs; older ones do not hold it: see {ref}`protein-box-offset`.
```

{mod}`protonica.analysis` turns any set of protonation logs into titration curves and fitted pKa:
runs at several pH values, one log each, or the replica logs of a {doc}`pH replica-exchange
<replica-exchange>` run. Records are grouped by the pH stored in each record, so both kinds read the
same way. (Of an exchange, give it the logs that the replicas wrote, and not the ones that `protonica demux` sorted
by pH: in those a swap of two replicas looks like a change of state.)

```python
from protonica import TitrationCurves

curves = TitrationCurves.fromLogs("results/*.pro")  # paths or glob patterns
curves.printTable()                                 # the fitted pKa of each site
curves.writeCSV("titration.csv")                    # the fractions and their errors
curves.writeJSON("pka.json")                        # both
curves.plot("titration.png")                        # needs matplotlib

for site in curves.sites:
    print(site.label, site.pKa, site.note)          # the note: what to make of the pKa
    print([(p.correctedPH, p.fraction) for p in site.points])  # (p.pH is that of the run)
```

```{figure} ../_static/titration-curves-example.png
:alt: Four titration curves side by side, for an aspartate, a glutamate, a histidine and a tyrosine. Each panel shows the protonated fraction at pH 1 to 9 as points with error bars, a Hill curve through them, a line at the fitted pKa, and its value; the tyrosine's says that it barely titrates in range.

What `plot(..., columns=2)` draws, here from made-up records of four sites. The names are those of the force field:
AS4 and GL4 are aspartate and glutamate with their four places for a proton, HIP is histidine. The tyrosine only
begins to titrate at the highest pH that was run, so it has no pKa.
```

For each site and pH the protonated fraction is the share of records spent in the site's most
protonated macrostate, after a burn-in (`burnin=0.4`, the first 40 % of the run, by default), with a block-averaged
standard error and a convergence verdict. The curves are fitted to the Hill equation
$f(\text{pH}) = 1/(1 + 10^{n(\text{pH} - \text{p}K_a)})$. The error of a pKa is the one that the errors of the
fractions give it, and larger where the points scatter about the curve by more than those. In a replica exchange the
fractions at neighboring pH values rise and fall together, because the replicas take their states along, and they
stay high or low for a while if a site changes its state slowly. The error allows for both. Where the curve is so
steep that one or two points decide, it is at most that of a pKa which may lie anywhere between the pH values on
either side.

Two more things are looked at, and the error is never smaller than either allows:

- **How often the site changed its state.** After $K$ changes, at all pH values together and without those in the burn-in,
  the error of a pKa is at least about $2/(\ln 10\,\sqrt{K})$, in separate runs as in an exchange: 0.2 for 19 changes, 0.1
  for 75. With fewer than six changes in all logs no error is given.
- **How much the logs differ.** A site can change its state all the time while the protein around it hardly ever changes
  its shape. If the proton is held better in one shape than in another, the pKa is as uncertain as the time spent in
  each. The replicas of an exchange then differ from one another, and so do replicates. (If every job wrote a log for
  each replica, those of one replica are found by the order of their names: name them alike in every job, as
  `job2_replica_0.pro`.) A single run at each pH does not show it: its error can be several times too small, and no note
  says so.

The burn-in is over when 40 % of the records at that pH are behind, and 40 % of the MD steps from the first of them to
the last. A job that went on from the files of a killed one is part of the same run, though it made the last steps
again, and it may have written a log of its own: a log that begins later than another is taken for one of a later job.
If the first job at a pH failed and was started again, leave out what the failed one logged. It looks like a
replicate, and a part of the burn-in would be averaged.

The logs of replicates may be given together if the replicates wrote their records at the same steps, from the first one
on, and each kept one log (or one for each replica of its exchange). Each then loses its own burn-in. If their records
begin at different steps, or were written at different intervals, give the logs of one replicate at a time: a replicate
that begins later is taken for a later job, and good records of a shorter one can be lost, or some of a burn-in kept,
without a warning. The same holds where every job of a replicate wrote a log of its own: the steps do not tell which
replicate a job went on with, and a warning says so.

The same analysis runs from the command line ({ref}`the-protonica-command`):

```bash
protonica analyze "results/*.pro" --out-prefix my_protein
```

It prints the table, and writes the fractions (`my_protein_titration.csv`), the fits (`my_protein_pka.json`)
and, with matplotlib, the curves. With logs of one or two pH values, too few for a pKa, it prints the fractions
instead. A run with another force field than the shipped amber10 one names it (`--forcefield ff19SB-constph.xml`, and
`forcefieldXML=` in Python).

Values from an experiment can stand beside the fitted ones. `curves.printTable({35: 6.2, 52: 3.7})`, or `--reference`
with a JSON file that holds `{"35": 6.2, "52": 3.7}`, adds the deviation of each site, and their mean and root mean
square. A pKa that is a guess, or rests on fewer than six changes, is left out of these and named below the table. A
number stands for the residue in every chain. Where chains differ, name the chain as well: `("A", 52)` in
Python, `"A:52"` in the file. With an insertion code the number is a text, `"52A"`.

The last column of the table is a note, and a pKa with a note is not one to quote before you have looked at its curve. (A run is
named by the pH that it was given. A pKa, and what it lies between, are corrected for the box.)

| The note says | because |
| --- | --- |
| `all or nothing at every pH: the pKa is between 3.6 and 4.4` | no pH caught the site half way. Any curve through the gap fits as well, so there is no error and no Hill coefficient; run pH values in between |
| `under-sampled at pH 4`, `still drifting at pH 4` | the fraction at a pH where the curve falls has that [verdict](#is-it-converged) |
| `under-sampled: 12 changes of state in all logs` | in a replica exchange the swaps make transitions at a pH too, and so few of them were changes of the site's state |
| `4 changes of state in all logs, too few for an error` | the pKa rests on a handful of accepted moves, and how far off it is cannot be told |
| `no change of state in any log` | the fractions are those of the states that the runs began with, so no pKa is given |
| `Hill n at its bound` | the points are steeper, or flatter, than any curve that is fitted (*n* from 0.1 to 5) |
| `barely titrates in range`, `pKa outside sampled pH (extrapolated)` | the curve falls beyond the pH values that were run. The pKa is a guess, and has no error |

### Is it converged?

Three things to look at, in this order.

1. **Transitions.** Every site needs many protonation changes at the pH values near its pKa. The CSV file and
   {class}`~protonica.analysis.TitrationCurves` report them for each site and pH, with a verdict: `UNDER-SAMPLED`
   (fewer than 30 transitions), `STILL DRIFTING` (the first and the second half of the records, or two
   replicates, differ by more than three times the error of the difference), or `equilibrated within error`.
   A slow drift can hide in that error, so the last is no proof. Far from a site's pKa, few transitions are
   expected and harmless, and the table's note does not count them.
2. **Smooth curves.** The protonated fraction should fall monotonically with pH. A point out of line usually
   means a slow conformational change; pH replica exchange is the cure.
3. **Independent replicates.** The error bars of a single run measure the noise *within* that run, and
   underestimate the real uncertainty. On lysozyme, two independent replica-exchange runs of 150 ns and 419 ns
   (with the {doc}`hybrid engine <hybrid-solvent>`) differed by 0.2 pKa units per site on average, and by 0.7 at
   Asp48: one and a half times as much as their own error bars say. For numbers you intend to publish, run at
   least two independent replicates and compare them, each analyzed on its own.

### The raw log

The protonation log is a crash-safe binary file, and its `.pro` extension is a convention rather than a
requirement. {func}`~protonica.io.loadLog` reads the whole file into memory, whereas
{func}`~protonica.io.iterRecords` streams it one record at a time for long runs:

```python
from protonica.io import loadLog

data = loadLog("states.pro")
# {residueId: {"name", "chain", "resSeq", "insertionCode", "possible_states"}}
residues = data["residues"]
# one entry per report
records = data["records"]

for res_id, meta in residues.items():
    series = [rec["states"][res_id] for rec in records]
    print(meta["name"], meta["resSeq"], "->", series[:5])
```

Each record carries the MD step, the simulation time, the pH, the protonation-state index of every
site at that step, and, where it is known, by how many pH units the run comes out too high in its box
(`"boxOffset"`, {ref}`protein-box-offset`). The indices are small integers whose meaning is specific to each residue. That
mapping, and how to read or preset it, is the subject of {doc}`protonation-states`. The header
additionally records the system name, the ionic strength, the temperature at which the run goes on once the
reporter is appended (so append it after the system has been heated, not before), and, for each site, the residue
name, chain, sequence number, and the list of possible state indices.

### The protonation states of saved frames

A trajectory file has no field for protonation states. A protonation log written at the trajectory's
own interval lines up with its frames only as long as the two reporters were attached, and continued,
together. To tie the states to the frames themselves, write the trajectory through a
{class}`~protonica.reporters.FrameLogReporter`:

```python
simulation.reporters.append(FrameLogReporter(XTCReporter("traj.xtc", 5000),
                                             "traj.frames.pro"))
```

A run that goes on with both files gives `append=True` to both:

```python
simulation.reporters.append(FrameLogReporter(XTCReporter("traj.xtc", 5000, append=True),
                                             "traj.frames.pro", append=True))
```

The wrapped reporter writes the trajectory as it always does, and each time it writes a frame, one
record goes to the frame log `traj.frames.pro`. The file has the format of the protonation log and is
read the same way, so `loadLog("traj.frames.pro")["records"][i]` holds the step, time, pH and states
of frame `i`. Attach the reporter after the pH is set: like the protonation log, the frame log is
opened when the simulation first takes a step with the reporter attached, and a simulation without a
pH is refused there. In a pH replica-exchange run the same file is what sorts the frames by pH, as
described in {doc}`replica-exchange`.

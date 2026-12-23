# Running constant-pH MD

```{warning}
Protonica is under active development. None of the API calls are final.
```

## The loop

A constant-pH run interleaves two samplers. Structural MD first propagates ordinary dynamics at fixed
protonation, using integrator 0 with all atoms mobile. An NCMC titration sweep then lets every titratable
site attempt one change of protonation state, each through a short nonequilibrium switch during which,
by default, only the solvent relaxes. (With the {doc}`hybrid engine <hybrid-solvent>` each attempt is
decided instead in Generalized Born and applied instantly; everything on this page holds for both.)
{meth}`~protonica.cphsimulation.CpHSimulation.runCpHMD` drives both, alternating
`mdStepsPerIteration` steps of dynamics with one titration sweep for the requested number of
iterations:

```python
sim.pH = 7.0
sim.openProtonationLog("states.pro", systemName="my_system", overwrite=True)
sim.runCpHMD(iterations=1000, mdStepsPerIteration=1000)
sim.closeProtonationLog()
```

A sweep visits every site exactly once. A site with no titrating neighbor changes state on its own,
whereas a neighboring pair may instead exchange a proton (see {doc}`titration-settings`). Each attempt is
accepted or rejected by the semi-grand {doc}`acceptance criterion <../theory/acceptance-criterion>`, and
the outcome is written to the protonation log.

## Building a system

Two routes produce a ready-to-run {class}`~protonica.cphsimulation.CpHSimulation`. The short route is a
single call for a capped model compound, whereas the long route spells out every step and generalizes to
a whole protein.

The arguments with a dimension that this guide uses (`padding`, `nonbondedCutoff`, `pressure`,
`ionicStrength`, `temperature`, the move set's `cutoff`, the hybrid engine's `saltConcentration`)
take an `openmm.unit` quantity, as OpenMM's own arguments do: `padding=1.2 * u.nanometer`,
`pressure=1.0 * u.bar`, `ionicStrength=0.15 * u.molar`. A bare number is read in the unit OpenMM
would read it in (nm, bar, K, mol/L, and radians for an angle). What comes back, the fields of a
result or an attribute such as `MoveSet.cutoff`, is a plain number in the unit its description
gives.

### A model compound (short route)

{func}`~protonica.calibration.buildSolvatedModelCompound` takes a capped single residue
(`ACE-<residue>-NME`), adds its titratable protons, solvates it in a PME water box, builds the `System`,
and returns a minimized simulation. It is the quickest way to exercise the machinery, and it is what the
{doc}`../quickstart` uses:

```python
from openmm import app, unit as u
from protonica import DATA_DIR
from protonica.cphforcefield import CpHForceField
from protonica.calibration import buildSolvatedModelCompound

ff = CpHForceField(str(DATA_DIR / "amber10-constph.xml"))
sim = buildSolvatedModelCompound(
    app.PDBFile(str(DATA_DIR / "pdbs" / "ACE-ASP-NME.pdb")), ff,
    extraForcefieldFiles=["tip3p.xml"], padding=1.2 * u.nanometer, temperature=298.15 * u.kelvin,
)
```

By default every titratable residue in the structure is activated. Passing `titratableResidues=[...]`,
a list of residue indices, restricts the set. The call also exposes the box padding, the water model,
the nonbonded cutoff, the constraints, and whether to neutralize the box with an explicit co-ion at
build time. The reference-energy scheme itself is chosen separately through `referenceModel`, and only
the uniform-background scheme is calibrated at present (see {doc}`titration-settings`).

### A protein (long route)

For a full structure the steps are explicit. Read the coordinates, find the titratable residues with
{class}`~protonica.protonationbuilder.ProtonationBuilder`, add the titratable protons, solvate, build
the `System`, construct the integrator, and hand everything to
{class}`~protonica.cphsimulation.CpHSimulation`.

```python
import openmm as mm
from openmm import app, unit as u
from protonica import DATA_DIR
from protonica.cphforcefield import CpHForceField
from protonica.protonationbuilder import ProtonationBuilder
from protonica.cphsimulation import CpHSimulation

pdb = app.PDBFile("protein.pdb")

forcefield = CpHForceField(str(DATA_DIR / "amber10-constph.xml"))
forcefield.loadFile("tip3p.xml")                     # water and ion templates (shipped with OpenMM)

builder = ProtonationBuilder(pdb, forcefield)
titratable = [index for index, name in builder.findTitratableResidues()]
sites = builder.initializeTitrationSites(titratable, addHydrogen=True, autoFixH=True)

modeller = app.Modeller(builder.getTopology(), builder.getPositions())
modeller.addSolvent(forcefield, model="tip3p", padding=1.2 * u.nanometers, neutralize=False)

system = forcefield.createSystem(modeller.topology, nonbondedMethod=app.PME,
                                 nonbondedCutoff=1.0 * u.nanometers,
                                 constraints=app.HBonds, rigidWater=True)
integrator = mm.LangevinMiddleIntegrator(298.15 * u.kelvin, 1.0 / u.picosecond, 2.0 * u.femtoseconds)
sim = CpHSimulation(modeller.topology, system, integrator, sites, pH=7.0)
sim.context.setPositions(modeller.positions)
```

The integrator is the one any OpenMM script builds. The simulation wraps it together with the
propagator of the titration switches and takes over its temperature, friction, step size, constraint
tolerance, force groups and seed; the switches run at the same step size and tolerance. The
integrator in use afterwards is `sim.integrator`, a `CompoundIntegrator` that holds the Langevin
integrator at index 0 (`sim.integrator.getIntegrator(0)`) and the propagator at index 1. The object
the script built is read once and not used again: a change made to it later, its temperature or its
step size, is not seen by the simulation, and a simulation at another temperature is built anew (the
temperature also enters the acceptance of every move, see {doc}`titration-settings`).

{meth}`~protonica.protonationbuilder.ProtonationBuilder.findTitratableResidues` returns a
`(residueIndex, residueName)` pair for every aspartate, glutamate, histidine, lysine, cysteine, and
tyrosine it recognizes. A cysteine in a disulfide bond is identified from the `SG`-`SG` connectivity and
excluded, and so, with a warning, is a residue at a chain end (such as lysozyme's Lys1): its side-chain
states are those of a residue inside a chain and would overwrite the charges of its terminal amine or
carboxylate. Where the force field titrates the termini (`ff19SB-constph.xml`, see the force-field
guide), {meth}`~protonica.protonationbuilder.ProtonationBuilder.findTitratableTermini` lists them as
`(residueIndex, "N" or "C")` pairs, and passing them as `termini=` titrates them as sites of their
own, after the side chains. Passing the full list to
{meth}`~protonica.protonationbuilder.ProtonationBuilder.initializeTitrationSites` titrates every site,
whereas passing a subset of the indices titrates only those. The builder accepts either standard residue
names (`ASP`, `GLU`, `HIS`, and so on) or the AMBER constant-pH names (`AS4`, `GL4`, `HIP`) and
reconciles them internally, adding the missing titratable protons through `addHydrogen=True` and
rotating the carboxyl dummy protons into the AMBER convention through `autoFixH=True`. The simulation
is built with the default engine, `NCMCEngine()`, which holds the protein fixed during each switch so
that only the water responds (`freeze="solute"`). The engine's other settings, and how to pass one,
are described in {doc}`titration-settings`.

## Setting the pH and running

The solution pH is given to the constructor (`pH=7.0`) or assigned
({attr}`~protonica.cphsimulation.CpHSimulation.pH`: `sim.pH = 7.0`), and it is read afresh
at every acceptance, so it can be changed between runs, or during one, in order to walk along a
titration curve. A run is usually preceded by minimization and a short unlogged equilibration, and then
recorded in production:

```python
sim.pH = 7.0
sim.minimizeEnergy()
sim.context.setVelocitiesToTemperature(298.15 * u.kelvin)

sim.runCpHMD(20, 1000, record=False)                 # equilibration: 20 sweeps, unlogged

sim.resetAcceptanceCounts()
sim.openProtonationLog("states.pro", systemName="protein", overwrite=True)
sim.runCpHMD(2000, 1000, record=True)                # production: 2000 logged sweeps
sim.closeProtonationLog()
print(f"acceptance rate: {sim.acceptanceRate:.2f}")
```

The argument `iterations` sets how many MD-then-titration cycles run, and `mdStepsPerIteration` sets
how much dynamics separates one sweep from the next. With the default 2 fs step, 1000 steps corresponds
to 2 ps. A barostat added to the `System` in the usual way (`system.addForce(MonteCarloBarostat(...))`)
needs no further attention, and neither does an `AndersenThermostat`: both act during the MD portion
of each cycle and are held inactive for the duration of every switch, which runs at constant volume
and with momenta of its own. The keyword `record` decides whether each sweep is written to the open
log, and is set to `False` during equilibration. The acceptance rate over the run is available from
{attr}`~protonica.cphsimulation.CpHSimulation.acceptanceRate` and is the first quantity to check, since
a low value points to a poorly tuned switch rather than to the physics (see {doc}`titration-settings`).
{meth}`~protonica.cphsimulation.CpHSimulation.resetAcceptanceCounts` zeroes the counters, which is
useful after equilibration so that the reported rate reflects production alone. The simulation is also a
context manager, so `with buildSolvatedModelCompound(...) as sim:` closes the log automatically on
exit.

## Saving and continuing a run

A run is saved and continued with OpenMM's own calls, `saveState` and `loadState`, or `saveCheckpoint`
and `loadCheckpoint`, or a `CheckpointReporter` among the reporters:

```python
sim.saveState("run.xml")                 # at the end of a job

sim = ...                                # in the next job: build as before
sim.pH = 7.0
sim.loadState("run.xml")                 # coordinates, velocities, box, step, time, protonation states
sim.runCpHMD(2000, 1000)
```

The protonation state of every site is part of what OpenMM saves, and
{meth}`~protonica.cphsimulation.CpHSimulation.loadState` and
{meth}`~protonica.cphsimulation.CpHSimulation.loadCheckpoint` take it over, so the run continues from the
states it stopped in. The solution pH is not saved; set it as for a new run. The switch the simulation
runs stays the one it ran before the load, whatever the file was written under: its engine's `freeze`
selection and switch length, the temperature of its integrators. The temperature and pressure of a barostat, and
the temperature of an Andersen thermostat, are parameters of the Context and come from the file, as
they do in any OpenMM simulation.

A file the run cannot be continued from is refused before anything is loaded, and the simulation is
left as it was: one written for other titration sites (other residues, or the same ones listed in
another order; build the simulation with the sites, in the order, the file was saved with), and one in
which a site sits between two states, as in a lambda window of a calibration. The error says how to
load such a file as it is.

Two ways of loading bypass all this, because they act on the Context alone: `sim.context.setState(...)`
and `sim.context.loadCheckpoint(...)`. After either, `sim.protonation.pullCurrentState()` takes the
protonation states over; otherwise the next `runCpHMD` continues from the states the simulation had
before, and warns that it does. The states are all it takes over: the freeze selection and the switch
length are then the file's, so load through the simulation whenever the file may have been written
under another protocol. `sim.context.reinitialize()` resets both as well, to the states the simulation
was built in and to every atom mobile, unless it is called with `preserveState=True`.

## Reading the results

### Titration curves and pKa

{mod}`protonica.analysis` turns any set of protonation logs into titration curves and fitted pKa:
runs at several pH values, one log each, or the replica logs of a {doc}`pH replica-exchange
<replica-exchange>` run. Records are grouped by the pH stored in each record, so both kinds read the
same way:

```python
from protonica.analysis import TitrationCurves

curves = TitrationCurves.fromLogs("results/*.pro")   # paths or glob patterns
curves.printTable()                                  # fitted pKa and Hill n per site
curves.writeCSV("titration.csv")                     # fraction and block error per site and pH
curves.writeJSON("pka.json")
curves.plot("titration.png")                          # one panel per site; needs matplotlib

for site in curves.sites:
    print(site.label, site.pKa, [(p.pH, p.fraction) for p in site.points])
```

For each site and pH the protonated fraction is the share of sweeps spent in the site's most
protonated macrostate, after a burn-in (`burnin=0.4` of each pH's series by default), with a
block-averaged standard error and a convergence verdict. The curves are fitted to the Hill equation
$f(\text{pH}) = 1/(1 + 10^{n(\text{pH} - \text{p}K_a)})$. The same analysis runs from the command line:

```bash
python -m protonica.analysis "results/*.pro" --out-prefix my_protein
```

### The raw log

The protonation log is a crash-safe binary file, and its `.pro` extension is a convention rather than a
requirement. {func}`~protonica.io.loadLog` reads the whole file into memory, whereas
{func}`~protonica.io.iterRecords` streams it one record at a time for long runs:

```python
from protonica.io import loadLog

data = loadLog("states.pro")
residues = data["residues"]         # {residueId: {"name", "chain", "resSeq", "possible_states"}}
records = data["records"]           # one entry per recorded sweep

for res_id, meta in residues.items():
    series = [rec["states"][res_id] for rec in records]
    print(meta["name"], meta["resSeq"], "->", series[:5])
```

Each record carries the MD step, the simulation time, the pH, and the protonation-state index of every
site at that sweep. The indices are small integers whose meaning is specific to each residue. That
mapping, and how to read or preset it, is the subject of {doc}`protonation-states`. The header
additionally records the system name, the temperature, the ionic strength, and, for each site, the
residue name, chain, sequence number, and the list of possible state indices.

### The protonation states of saved frames

The log above has one record per titration sweep, which is not one per trajectory frame, and a
trajectory file has no field for protonation states. To know the states a frame was sampled in, write
the trajectory through a {class}`~protonica.reporters.FrameLogReporter`:

```python
from openmm import app
from protonica.reporters import FrameLogReporter

sim.reporters.append(FrameLogReporter(app.XTCReporter("traj.xtc", 5000), "traj.frames.pro"))
```

The wrapped reporter writes the trajectory as it always does, and each time it writes a frame, one
record goes to the frame log `traj.frames.pro`. The file has the format of the protonation log and is
read the same way, so `loadLog("traj.frames.pro")["records"][i]` holds the step, time, pH and states
of frame `i`. Attach the reporter after the pH is set. In a pH replica-exchange run the same file is
what sorts the frames by pH, as described in {doc}`replica-exchange`.

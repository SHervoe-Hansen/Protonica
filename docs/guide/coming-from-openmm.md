# Coming from OpenMM

A Protonica script is an OpenMM script. The force field, the modeller and the simulation are subclasses of the
classes in OpenMM, with `CpH` in front of their names. Everything else in the script comes from OpenMM itself.
This page lists the differences, and {doc}`../quickstart` shows them in one script.

| For | In OpenMM | With Protonica |
|---|---|---|
| Import | `from openmm.app import *` | `from protonica import *` as well |
| Force field | `ForceField("amber14-all.xml", ...)` | `CpHForceField("amber10-constph.xml", "tip3p.xml")` |
| Hydrogens | `addHydrogens(forcefield)` | `addTitratableHydrogens(forcefield)` |
| Solvent, `System` | `addSolvent(...)`, `createSystem(...)` | the same, but ions need a separate file (below) |
| Titration sites | | `modeller.getTitrationSites()`, after the last change to the structure |
| Integrator | `LangevinMiddleIntegrator(...)` | the same, or the one that `createCpHMDIntegrator()` returns |
| Simulation | `Simulation(topology, system, integrator)` | `CpHSimulation(topology, system, integrator, sites, pH=7.0)` |
| Dynamics | `simulation.step(n)` | the same, and it never changes a protonation state |
| Titration | | `simulation.titrate()`, one sweep over the sites |
| Both | | `simulation.run(n)`, `n` steps with a sweep every `titrationInterval` |
| Clock time | `simulation.runForClockTime(time)` | the same, and it titrates as `run` does |
| Trajectory | `XTCReporter(file, interval)` | the same |
| Protonation states | | `ProtonationReporter(file, interval)` |
| Restart | `saveCheckpoint`, `saveState`, `loadCheckpoint`, `loadState`, `state=` | the same, with the protonation states |
| Replica exchange | | `PHReplicaExchange(simulation, ladder)` |
| Analysis | | `TitrationCurves.fromLogs(files)`, or `protonica analyze files` in a shell |

## The differences in detail

**Force field.** The protonation states of a residue are declared in the XML file of the force field. A
constant-pH force field is therefore a separate file, either `amber10-constph.xml` or `ff19SB-constph.xml`.
`CpHForceField` finds these files by name, together with OpenMM's own files. The free energies that belong to
them are calibrated for one combination of force field and water ({doc}`force-fields`, {doc}`calibration`).

**Ions.** The file `tip3p.xml` of OpenMM contains only water. A box with ions needs one more file,
`CpHForceField("amber10-constph.xml", "tip3p.xml", "ions_jc_tip3p.xml")`. `addSolvent` adds ions unless you pass
`neutralize=False`. Without the file for the ions, `createSystem` stops at the first of them
(`No template found for residue ... (CL)`).

The files in the folders `amber14/` and `amber19/` of OpenMM contain both water and ions. You can use them with
`ff19SB-constph.xml`, but not with `amber10-constph.xml`. Both amber10 and these files have a residue template
with the name `CE`. It is a nucleotide in amber10 and the cerium ion in OpenMM's files, and OpenMM refuses
to load the same name twice.

**Hydrogens.** `addTitratableHydrogens` adds the hydrogens of the whole structure, so it replaces
`addHydrogens`. By default, all residues that have states in the force field titrate, except for nucleotides.
With `residues=["ASP", "GLU"]`, only the residues with these names titrate.

A titratable residue has the protons of all its states at the same time, and the protons that are missing in a
state have no charge. An aspartate, for example, has four protons, one at each place where a proton can bind.
The number of atoms therefore never changes. The argument `pH=` sets the state in which each site starts, and
its default is 7.0. You set the pH of the simulation on the simulation itself.

**Solvent.** The water is explicit. A `System` with an implicit solvent is refused, for example if
`implicit/obc2.xml` is among the files. The reason is that a titration move does not switch the charges in the
Generalized Born force of such a `System`.

When the sites of a box titrate, its net charge changes. The box is therefore not exactly neutral at every
moment, whatever ions you give it. With `neutralize=False`, the whole charge is left to the uniform background
of the Ewald method, as in the calibration of the reference energies ({doc}`net-charge`). `addSolvent` also
accepts `model="opc"` and `model="opc3"`, for which OpenMM has no box.

**The `System`** needs `nonbondedMethod=PME`, which is the usual choice for a box of water. The bundled free
energies are for a lattice sum, and `createSystem` makes a `System` without one by default
({doc}`titration-settings`).

**Titration sites.** A site contains the indices of its atoms. Get the sites after you have added the solvent,
and build the simulation with the same topology. The sites also contain the protonation states. Every simulation
therefore needs its own sites, as it needs its own `System` and its own integrator. For a second simulation,
call `modeller.getTitrationSites()` again.

**Integrator.** The `LangevinMiddleIntegrator` of your script runs the dynamics, and `simulation.integrator` is
this object. You can heat the system with `integrator.setTemperature(...)` as usual, because the titration moves
follow the temperature and the step size of this integrator. The moves themselves are carried out by a second
integrator. Both are in `simulation.compoundIntegrator`.

**Simulation.** All arguments after the sites are given by keyword, including `platform=` and
`platformProperties=`. On a GPU the simulation uses mixed precision, unless you choose another one in
`platformProperties=`. The default of OpenMM is single precision, but a titration move is decided on small
differences between large energies. {doc}`running-cphmd` explains {ref}`why <platform-and-precision>` this
matters.

**Running.** `step(n)` does the same as in OpenMM, so you can equilibrate with it as before. `run(n)` also
titrates. It makes a sweep whenever the step count of the simulation is a multiple of `titrationInterval`, no
matter where a call begins ({doc}`running-cphmd`).

**A barostat** or an `AndersenThermostat` is added to the `System` as always. Both are inactive during a
titration move.

**Reporters** write during the dynamics, before the sweep of the same step. A trajectory file has no place for
the protonation states or the pH. With `FrameLogReporter(XTCReporter(file, interval), log)`, they are written to
a separate log, with one record for each frame.

**Restarting.** The files contain the protonation state of every site. They do not contain the pH, so you have
to give it to the new simulation.

**Random numbers.** `CpHSimulation(..., seed=1)` sets the seed of the dynamics and of the titration together
({doc}`titration-settings`). Without this argument, the simulation draws a seed and stores it in
`simulation.seed`.

**Units.** You can pass a quantity, or a plain number in OpenMM's default unit, as everywhere in OpenMM.
Protonica's methods return plain numbers. Their descriptions give the unit.

## Functions without a counterpart in OpenMM

The simulation has methods to read and change the protonation states and the energies that decide a move:

```python
simulation.getProtonationStates(asNames=True)     # ["ASP", "HID", ...], one for each site
simulation.setProtonationState(0, "ASH")          # for the first site
simulation.getTitrationStatistics()               # moves tried and accepted
simulation.getReferenceEnergy("AS4")              # kJ/mol
simulation.getReferencePKa("AS4")
```

Two objects control how a titration move is carried out, `engine=NCMCEngine(...)` and `moveSet=MoveSet(...)`.
{doc}`titration-settings` describes both.

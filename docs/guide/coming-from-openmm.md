# Coming from OpenMM

A Protonica script is an OpenMM script. The force field, the modeller and the simulation are subclasses of
OpenMM's, with `CpH` in front of their names, and everything else in the script is OpenMM's own. This page lists
what differs; {doc}`../quickstart` shows it in one piece.

| For | In OpenMM | With Protonica |
|---|---|---|
| Import | `from openmm.app import *` | `from protonica import *` as well |
| Force field | `ForceField("amber14-all.xml", ...)` | `CpHForceField("amber10-constph.xml", "tip3p.xml")` |
| Hydrogens | `modeller.addHydrogens(forcefield, pH=7.0)` | `modeller.addTitratableHydrogens(forcefield)` |
| Solvent, `System` | `addSolvent(...)`, `createSystem(...)` | the same; ions need a file of their own (below) |
| Titration sites | | `modeller.getTitrationSites()`, after the last change to the structure |
| Integrator | `LangevinMiddleIntegrator(...)` | the same; no other kind is taken |
| Simulation | `Simulation(topology, system, integrator)` | `CpHSimulation(topology, system, integrator, sites, pH=7.0)` |
| Dynamics | `simulation.step(n)` | the same: it never changes a protonation state |
| Titration | | `simulation.titrate()`, one sweep over the sites |
| Both | | `simulation.run(n)`, `n` steps with a sweep every `titrationInterval` |
| By the clock | `simulation.runForClockTime(time)` | the same, and it titrates as `run` does |
| Trajectory | `XTCReporter(file, interval)` | the same |
| Protonation states | | `ProtonationReporter(file, interval)` |
| Restart | `saveCheckpoint`, `saveState`, `loadCheckpoint`, `loadState`, `state=` | the same, with the protonation states |
| Replica exchange | | `PHReplicaExchange(simulation, ladder)` |
| Analysis | | `TitrationCurves.fromLogs(files)`, or `protonica analyze files` in a shell |

## What to know about each

**Force field.** The protonation states of a residue are declared in the force field's XML file, so a constant-pH
force field is a file of its own: `amber10-constph.xml`, or `ff19SB-constph.xml`. `CpHForceField` finds them by
name, together with the files that OpenMM brings. The free energies that belong to them are calibrated for a
combination of force field and water ({doc}`force-fields`, {doc}`calibration`).

**Ions.** OpenMM's `tip3p.xml` holds water alone. A box that gets ions needs one file more,
`CpHForceField("amber10-constph.xml", "tip3p.xml", "ions_jc_tip3p.xml")`, and `addSolvent` adds them unless it is told
`neutralize=False`. Without the file, `createSystem` stops at the first of them (`No template found for residue ...
(CL)`). The files of OpenMM's `amber14/` and `amber19/` folders hold water and ions together. They go with
`ff19SB-constph.xml` and not with `amber10-constph.xml`: both have a residue template called `CE`, a nucleotide in the
one and the cerium ion in the other, and OpenMM refuses to load a name twice.

**Hydrogens.** `addTitratableHydrogens` adds the hydrogens of the whole structure, so it takes the place of
`addHydrogens`. Every residue that the force field has states for titrates, or those named with
`residues=["ASP", "GLU"]`. A titratable residue holds the protons of all its states at once, and those that a
state lacks are there without a charge. (An aspartate has four, at the places where one can bind.) The number of
atoms therefore never changes. `pH=` says in which state each site starts, that of pH 7.0 if it is not given; the
pH of the simulation is set on the simulation.

**Solvent.** The water is explicit. A `System` with an implicit solvent (`implicit/obc2.xml` among the files, say) is
refused, because a titration move does not switch the charges that its generalized Born force holds. A box whose sites
titrate has no fixed net charge, so it is not exactly neutral at every moment, whatever ions it is given. `neutralize=False` leaves the whole charge to the uniform background of Ewald's method,
as the reference energies were calibrated ({doc}`net-charge`). `addSolvent` also takes `model="opc"` and
`model="opc3"`, which OpenMM has no box for.

**The `System`** needs `nonbondedMethod=PME`, as most boxes of water have it. The bundled free energies are for a lattice
sum, and `createSystem` makes a `System` without one if it is not told ({doc}`titration-settings`).

**Titration sites.** A site holds the indices of its atoms. Take the sites once the solvent is in, and make the
simulation with the same topology. They hold the protonation states too, so every simulation gets sites of its own,
as it gets a `System` and an integrator of its own: call `modeller.getTitrationSites()` again for a second one.

**Integrator.** The `LangevinMiddleIntegrator` of the script runs the dynamics, and `simulation.integrator` is that
object. `integrator.setTemperature(...)` heats the system as usual, and the titration moves follow its temperature and
its step size. What carries the moves out is an integrator beside it, in `simulation.compoundIntegrator`.

**Simulation.** What follows the sites is given by keyword, `platform=` and `platformProperties=` as well. A GPU
computes in mixed precision unless `platformProperties=` name another. (OpenMM's default is single precision, but a
titration move is decided on small differences between large energies: {ref}`why <platform-and-precision>`.)

**Running.** `step(n)` stays what it is in OpenMM, so a script can equilibrate with it as before. `run(n)`
titrates. The sweeps come at the multiples of `titrationInterval` in the simulation's step count, wherever a call
begins ({doc}`running-cphmd`).

**A barostat** and `AndersenThermostat` are added to the `System` as always. They rest while a titration move is
carried out.

**Reporters** write during the dynamics, before the sweep of the same step. A trajectory has no place for
protonation states or for the pH; `FrameLogReporter(XTCReporter(file, interval), log)` writes them beside it, frame
by frame.

**Restarting.** The files hold the protonation state of every site. They do not hold the pH, which is given to the
new simulation.

**Random numbers.** `CpHSimulation(..., seed=1)` seeds the dynamics and the titration together
({doc}`titration-settings`). Without it the simulation draws a seed and keeps it in `simulation.seed`.

**Units.** A quantity goes in, or a bare number in OpenMM's default unit, as everywhere in OpenMM. What Protonica's own
methods return is a plain number, in the unit that their description names.

## What OpenMM has no counterpart for

The states and the energies that a move is decided with are read and changed on the simulation:

```python
simulation.getProtonationStates(asNames=True)      # ["ASP", "HID", ...], one for each site
simulation.setProtonationState(0, "ASH")           # of the first site
simulation.getTitrationStatistics()                # moves tried and accepted
simulation.getReferenceEnergy("AS4")               # kJ/mol
simulation.getReferencePKa("AS4")
```

How a titration move is carried out is chosen with two objects, `engine=NCMCEngine(...)` and
`moveSet=MoveSet(...)`; {doc}`titration-settings` describes both.

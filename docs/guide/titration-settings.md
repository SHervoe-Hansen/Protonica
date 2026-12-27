# Configuring the titration

The defaults give a reasonable constant-pH simulation. This page describes the settings that affect the
titration. You pass them to {class}`~protonica.cphsimulation.CpHSimulation` when you create the simulation, with
`engine=` for an `NCMCEngine(...)` and `moveSet=` for a `MoveSet(...)`. The pKa values are set afterwards, on
the simulation itself.

| Setting | What it decides | A reason to change it |
|---|---|---|
| [`referenceEnergies=`](#the-reference-energies) | The reference energies. The default is the bundled table for the force field, the water model and the engine. | You use another force field, water model or temperature. |
| [`setReferencePKa(...)`](#pka-values) | The model pKa values. The defaults are in `protonica/data/pKa.json`. | You compare with a program that uses other values. |
| [`titrationInterval=`](running-cphmd.md#setting-the-ph-and-running) | The number of MD steps from one sweep to the next. The default is 500. | A sweep costs far more than the dynamics between two sweeps. Try 1000 to 5000. |
| [`NCMCEngine(perturbationSteps, propagationSteps)`](#the-switch-and-the-acceptance-rate) | The length of a switch. The default is 400 × 50 MD steps, which is 40 ps at 2 fs. | Few moves are accepted. Use more `propagationSteps`. |
| [`NCMCEngine(freeze)`](#what-relaxes-during-the-switch) | The atoms that are held fixed during a switch. By default there are none (`None`). | Proton transfers need `"titratable"`. |
| [`MoveSet(pairProbability, cutoff)`](#the-move-set) | Proton transfers between neighboring sites. By default there are none (`pairProbability=0.0`). | Two sites share a proton. |
| [`prescreen=`](#pre-screening-on-the-inherent-pka) | A test before each switch. By default there is none. | `InherentPKaPrescreen()` leaves out most of the switches that have little chance of being accepted. |
| [the integrator](#what-the-integrator-contributes) | The temperature, and the step size of the dynamics and of the switch. | You need another temperature. The reference energies have to be calibrated for it. |
| [`seed=`](#random-number-seeds) | The random numbers. By default a new seed is drawn and stored in `simulation.seed`. | You want to repeat a run. |

The reference energies, the model pKa values and the temperature decide where a site titrates. The other
settings do not change what is sampled. They only affect how fast the results converge and what they cost.

## The reference energies

The {doc}`acceptance criterion <../theory/acceptance-criterion>` combines the pH of the solution, the
experimental pKa of the model compound of each residue, and a calibrated reference free energy
$\Delta G_\text{ref}$. The reference energies come from a table that was calibrated for one force field, one
water model and one engine. If you do not pass a table, the simulation finds the right one among the bundled
tables:

```python
simulation = CpHSimulation(topology, system, integrator, sites)
print(simulation.getReferenceEnergies())
# ReferenceEnergies(forcefield='amber10', waterModel='tip3p', model='charge_accumulation',
#                   residues=[...])
```

To find the table, the simulation determines three things before it changes the `System`:

- **The force field** is the bundled constant-pH file from which the titration sites were made. For example,
  `amber10-constph.xml` gives `amber10`. The file is recognized by its content, so it does not matter where it
  is stored.
- **The water model** is determined from one water molecule of the `System`. The number of its particles, the
  charge of its hydrogens and the Lennard-Jones parameters of its oxygen distinguish TIP3P, TIP3P-FB, SPC/E,
  OPC3, TIP4P-Ew, TIP4P-FB, OPC and TIP5P.
- **The model** belongs to the engine and is available as `engine.referenceModel`. For the NCMC engine it is
  `charge_accumulation`, because its moves leave the box with a net charge and rely on the uniform Ewald
  background (see {doc}`net-charge`). For the {doc}`hybrid engine <hybrid-solvent>` it is `hybrid_<gbModel>`.

The tables of the NCMC engine therefore need a `System` that calculates its electrostatics with a lattice sum.
Pass `nonbondedMethod=PME` (or `LJPME`, or `Ewald`) to `createSystem`. Without this argument it uses `NoCutoff`,
and the constructor of the simulation refuses the `System`.

The table is then `protonica/data/reference_energies/<force field>_<water>/<model>.json`. It must contain a
value for every titratable proton of the sites. Three tables are bundled:

| Force field | Water | Engine | Table |
|---|---|---|---|
| amber10 | TIP3P | NCMC | `amber10_tip3p/charge_accumulation.json` |
| amber10 | TIP3P | hybrid, OBC1 with 0.1 M GB salt | `amber10_tip3p/hybrid_obc1.json` |
| ff19SB, its termini too | OPC | NCMC | `ff19sb_opc/charge_accumulation.json` |

A reference energy also depends on the temperature, and the bundled tables were calibrated at 298.15 K. A
simulation at another temperature still uses its table. If the two temperatures differ by more than 2 K, a
`UserWarning` says so at the first sweep. You can therefore run at 300 K without a warning. For accurate values
at 310 K, calibrate at this temperature (`calibrateReferenceEnergies(..., temperature=310*kelvin)`, see
{doc}`calibration`) and pass the new table. The model p$K_\mathrm{a}$ values are those at 25 °C, and they change
with the temperature as well.

The simulation does not compare the salt in the box with the ionic strength that the table records. In the
bundled tables of the NCMC engine, this ionic strength is zero.

If the simulation finds no table, it does not use another one instead. The constructor raises a `ValueError`
that says what was found and which tables are bundled. This happens in the following cases:

- The sites do not belong to a single bundled force field. For example, their states come from a file of your
  own, you created them in Python, or their Lennard-Jones parameters come from another file.
- The water is not one of the eight models above.
- There is no bundled table for this combination of force field, water model and engine.

In these cases, first calibrate a table (see {doc}`calibration`) and then pass it to the simulation as described
below.

The simulation keeps its own copy of the table. You can read a value with `simulation.getReferenceEnergy(...)`
and change it with `simulation.setReferenceEnergy(...)` at any time between two sweeps. The new value is a
number in kJ/mol or an `openmm.unit` quantity. This is convenient if you want to try a new calibration without
editing the bundled file:

```python
simulation.setReferenceEnergy("AS4", -154.7)                # kJ/mol, by the key of a site
simulation.setReferenceEnergy("HIP", -66.6, proton="HE2")   # histidine has two values
simulation.getReferenceEnergies().save("my_energies.json")  # the current table
```

You can also pass a complete table when you create the simulation, either as a
{class}`~protonica.referenceenergies.ReferenceEnergies` object or as the path of its file. The simulation then
uses this table as it is and does not look for another one:

```python
from protonica import ReferenceEnergies

simulation = CpHSimulation(..., referenceEnergies="my_energies.json")
simulation = CpHSimulation(..., referenceEnergies=ReferenceEnergies(
    {"AS4": -160.8, "HIP": {"HD1": -79.9, "HE2": -66.6}}))
# one of the bundled tables
simulation = CpHSimulation(...,
                           referenceEnergies="amber10_tip3p/charge_accumulation.json")
```

A table can record its force field, its water model, its model and its temperature. A file does this in its
`metadata`. The simulation compares this information with its own data. If something differs, a `UserWarning`
says what it is, and the table is used anyway. If the table does not contain the information, there is no
warning.

The simulation does not check in advance whether your table has a value for every site. A missing value causes
an error only when a move needs it. A calibration can therefore start from an empty table
(`ReferenceEnergies()`) and fill it.

Your own table should also contain the `waterDensity` of its calibration. Without it, the pKa values of a
protein are not [corrected for its box](protein-box-offset).

Checkpoints and saved states do not contain the table. A script that continues a run has to pass it again.

## pKa values

The experimental pKa values of the model compounds are read from `protonica/data/pKa.json`. You can read them
with `simulation.getReferencePKas()` and `simulation.getReferencePKa(...)`, and you change them like the
energies:

```python
simulation.setReferencePKa("CYS", 9.0)
```

The key of each value is the proton that is removed by the deprotonation. The key `"default"` stands for every
titratable proton of the residue.

Histidine can lose either of two protons, so it has two keys. A tautomer is named after the proton that it
keeps, which means that the names cross over. `"HD1"` is the pKa for HIP losing HD1 to become HIE (6.5), and
`"HE2"` is the pKa for HIP losing HE2 to become HID (7.1). This is the experimental assignment, in which HIE,
the Nε2-H tautomer, is the favored neutral form (Tanokura, *Biochim. Biophys. Acta* 742, 576, 1983).

The constant-pH implementation of Amber has the two values the other way around, with 6.5 for HIP to HID and 7.1
for HIP to HIE. Exchange them if you want to compare a histidine with an Amber run:

```python
simulation.setReferencePKa("HIP", 7.1, proton="HD1")
simulation.setReferencePKa("HIP", 6.5, proton="HE2")
```

Be careful if you give a proton its own value. The microstates of a residue are grouped into macrostates by the
entries of this table, and not by the values of these entries. Protons that share an entry belong to one form.
This is the case for the four placements of the proton of a carboxylate, which share the entry `"default"`.
Protons that have separate entries are separate forms, like the two of histidine. This is true even if the two
values are equal.

If you change an existing value, the acceptance changes from the next move on, but the grouping stays as it is.
If a proton had the `"default"` of its residue and you give it its own value for the first time, you create a
new entry. The states that carry this proton are then a separate form, and `setReferencePKa` gives a warning.
This shifts the titration curve even if the new value is the same as the old one, because every form has its own
weight. For example, take a carboxylate at pH = p$K_\mathrm{a}$. If one of its four placements has a separate
entry, the residue is protonated two thirds of the time. If each placement has a separate entry, it is
protonated four fifths of the time, as if its p$K_\mathrm{a}$ were 0.6 higher. A residue that loses one proton
therefore needs one value only, no matter how many places its states have for this proton.

The reference energy of a residue does not change when you change its p$K_\mathrm{a}$. It is the free energy of
the deprotonation in the force field, which does not contain the p$K_\mathrm{a}$.

## The move set

Each sweep proposes one move for every site. By default this is a single-site move, which changes the
protonation state of one residue. Two sites that are close to each other can also attempt a proton transfer.
This move takes one proton from a donor to an acceptor, so the total charge stays the same. Both kinds of move
satisfy detailed balance, and the number of microstates that represent a form does not bias them.

You enable proton transfers with a {class}`~protonica.moves.MoveSet`. They need an engine that holds the
titrating residues fixed during a switch ([below](#what-relaxes-during-the-switch)):

```python
from openmm.unit import nanometers
from protonica import MoveSet, NCMCEngine

simulation = CpHSimulation(topology, system, integrator, sites,
                           engine=NCMCEngine(freeze="titratable"),
                           moveSet=MoveSet(pairProbability=0.25, cutoff=0.2*nanometers))
```

`pairProbability` applies to a site that has a suitable neighbor which is not yet part of a pair. It is the
probability that the two titrate as a pair and not separately. With `cutoff` you set the largest distance
between two titrating hydrogens at which their sites count as neighbors. This value is only used if you also set
a `pairProbability`. The two types of move themselves are fixed, so the move set only decides how often pairs
are attempted and which sites are neighbors.

Proton transfers have a price. The engine that they need holds the titrating residues fixed in every switch,
including the switches of single sites, and each switch then takes more work. For a capped aspartate, it took as
much work as with the whole solute held fixed. Use transfers only where two sites share a proton, and check that
they occur. `simulation.getTitrationStatistics()` counts them as `numPairAttempts` and `numPairAccepted`. If no
pair was attempted, a transfer was never possible. Either the sites did not come within the `cutoff`, or both of
them had a proton, or neither had one.

## What relaxes during the switch

The *engine* describes how a titration move is carried out. You pass it to the simulation as `engine=`. The
settings of {class}`~protonica.ncmc.NCMCEngine` are the subject of this section and the next one. They decide
which atoms are held fixed during a switch, how long the switch is, and what happens to the velocities after a
rejection. If you do not pass an engine, the simulation uses `NCMCEngine()` with the defaults that are described
here.

An engine is only a description of these settings. It checks its arguments when you create it, and you cannot
change it afterwards. You can use one engine for several simulations. The engine of a simulation is available as
`simulation.engine`. The other engine, the legacy hybrid of explicit and implicit solvent, has its own page
({doc}`hybrid-solvent`).

During each nonequilibrium switch, the system relaxes around the changing charges. The argument `freeze` of the
engine can hold a part of the system fixed during this time:

- With `None`, the default, nothing is held fixed. The residue, the protein and the water all move.
- With `"titratable"`, the residues that contain a titrating site are held fixed.
- With `"solute"`, every atom that is not water is held fixed, so only the solvent responds.

This choice affects only the switch. The ordinary dynamics between the sweeps always moves every atom.

Holding fewer atoms fixed costs nothing, because the forces are calculated for every atom in any case. It also
dissipates less work. In solvated lysozyme, a switch of Glu7 took 37 kJ/mol less work with nothing held fixed
than with the solute held fixed, and the work varied seven times less. This difference is fifteen times the
thermal energy. It can decide whether a site inside a protein ever changes its state.

An accepted switch leaves the atoms where they are at its end, after 40 ps of dynamics. The clock and the step
count of the simulation do not advance during this time. In a trajectory, you see this as a jump between two
frames.

The `freeze` setting does not affect what is sampled. $\Delta G_\text{ref}$ is a thermodynamic quantity. It
comes from BAR calculations with alchemical $\lambda$ windows on a model compound, and not from a switch (see
{doc}`calibration`). It therefore does not depend on this setting, and you do not need a new calibration for
another choice. The setting only changes the efficiency of the switch. It affects how far from reversible the
switch runs, and therefore how much work it dissipates and how often it is accepted. You can confirm a
calibration in the same way with every setting. Titrate the model compound at `pH = pKa` and check that it is
50 % protonated.

Holding atoms fixed protects the *proposal* of a move, and not the switch itself. The nonequilibrium
construction is exact no matter which atoms are fixed. A proton transfer, however, needs some of them fixed. The
move set pairs sites by the distance between their titrating hydrogens. The probability of this pairing cancels
between the forward and the reverse move only if the same sites are neighbors at both ends of the switch.
`"titratable"` is therefore the smallest selection that keeps a transfer valid.

A single-site proposal does not use the geometry, so the default move set works with every setting. If your move
set forms pairs and the engine holds nothing fixed, the simulation is refused when you create it. The proposals
themselves are checked again at every sweep. This also finds a `pairProbability` that was raised later, or a
move set of your own that forms pairs by another rule.

## The switch and the acceptance rate

A nonequilibrium switch changes the charges of a site along a linear path from one protonation state to another.
The path is divided into perturbation steps. Each of them is combined with a number of MD steps, so that the
surroundings relax while the charges change. Both numbers are settings of the engine:

```python
simulation = CpHSimulation(topology, system, integrator, sites,
                           engine=NCMCEngine(perturbationSteps=400, propagationSteps=50))
```

`perturbationSteps` is the number of perturbation steps along the path, 400 by default. `propagationSteps` is
the number of MD steps for each of them, 50 by default. In the default order, half of these MD steps are made
before the perturbation and half after it, so the number must be even. The switch is then exactly symmetric in
time, and the reverse move retraces it (see {doc}`../theory/ncmc-detailed-balance`). In the original order, the
perturbation comes first and the whole propagation follows. It is still available as
`NCMCEngine(..., segmentOrder="perturb-first")` and accepts any number of steps.

If you want to change the perturbation itself, pass your own driver as `driver=`. This can be a
{class}`~protonica.ncmc.NCMCDriver` or an object of a subclass. It replaces the two numbers and the order,
because a driver contains its own:

```python
from protonica import NCMCEngine
from protonica.ncmc import NCMCDriver, PropagationKernel

driver = NCMCDriver(numSegments=400,
                    propagationKernel=PropagationKernel(stepsPerSegment=50))
simulation = CpHSimulation(topology, system, integrator, sites,
                           engine=NCMCEngine(driver=driver))
```

If you do not pass a driver, every simulation creates its own from the two numbers. The moves run with this
driver, which is available as `simulation.titration.ncmcMove.driver`.

A longer switch dissipates less work and is accepted more often, but its cost grows in proportion to its length.
The length is the product of the two numbers, which have different effects:

- **`propagationSteps` sets the length.** This is the number to raise if few moves are accepted. In solvated
  lysozyme, with the solute held fixed, each doubling of the length still lowered the mean work by 4.4 kJ/mol at
  the default of 40 ps. The additional accepted moves were worth the cost. The gain ends once many moves are
  accepted, and for a model compound the default is long enough.
- **`perturbationSteps` stays at 400.** With fewer than about 100, the path of the charges is so coarse that
  fewer moves are accepted. More than 400 gain nothing and add their own cost. Both limits were
  {ref}`measured <segments-of-a-switch>` on a protein and on a model compound.

With `propagationSteps=0` the switch is instantaneous, and nothing relaxes.

To find out what a longer switch would gain in your own system, see {doc}`testing-the-switch`. That page also
shows how to test whether a switch meets the assumptions of the acceptance criterion.

The acceptance rate of {meth}`~protonica.cphsimulation.CpHSimulation.getTitrationStatistics` is the first number
to look at. {ref}`The guide to a run <what-a-sweep-costs>` describes which values to expect. Sometimes the rate
stays low for a model compound at its pKa, no matter how long the switch is. This is usually the sign of a
reference energy that does not belong to the force field (see {doc}`calibration`).

The setting `rejectionVelocities` of the engine decides what happens to the velocities when a move is accepted
or rejected. The default, `"reverse"`, reverses the momenta after a rejected move and does not change them after
an accepted one. With `"reinitialize"`, new velocities are drawn from the Maxwell-Boltzmann distribution after
every move, including the accepted ones. This is necessary because a switch is accepted more often from some
velocities than from others. If only the rejected moves got new velocities, the populations of the states would
be wrong.

(inherent-pka-prescreen)=
## Pre-screening on the inherent pKa

Most of the switches of a titration end in a rejection. At a pH far from the p$K_\mathrm{a}$ of a site, almost
all of them do, because the chemical term of the acceptance alone already decides the outcome.

The two-step scheme of Chen and Roux (2015), which is implemented in NAMD, avoids such switches. It first makes
a cheap Metropolis test on the chemical term, with an *inherent* p$K_\mathrm{a}$, and runs the switch only if
the move passes this test. The acceptance of these switches is then corrected, so that the sampled ensemble
stays the same. In Protonica, you use this scheme with {class}`~protonica.prescreen.InherentPKaPrescreen`:

```python
from protonica import InherentPKaPrescreen

simulation = CpHSimulation(topology, system, integrator, sites,
                           prescreen=InherentPKaPrescreen())
```

By default, the inherent p$K_\mathrm{a}$ of every site is its reference value. The first stage then runs the
switch with the probability $\min\{1, 10^{-\sum_i \nu_i (\mathrm{pH} - \mathrm{p}K_{a,i})}\}$. Here $\nu_i$ is
$+1$ for a site that takes up a proton, $-1$ for a site that gives one off, and 0 for a site whose proton only
changes its place. Two units below the p$K_\mathrm{a}$, a deprotonation therefore runs one switch in a hundred
attempts, while a favorable change always runs. A move that is stopped at this stage counts as rejected, and its
velocities are treated as after any other rejection. There are two settings:

- `leniencyKT` (default 0) relaxes the first stage by a factor $e^{c}$, where $c$ is the value of the setting.
  Zero gives the scheme of the literature. A product of two Metropolis factors is never larger than the single
  test on their sum. Without leniency, some acceptance is therefore lost whenever the chemical term and the work
  of the switch act in opposite directions. A leniency restores the single test for all changes whose chemical
  term is within $c$ of zero. With one to two $k_\mathrm{B}T$, most of the loss is recovered, and only a few
  more switches are run.
- `inherentPKa` sets values for individual sites. The keys are the indices of the sites. You give either one
  value for a site or, for a residue with several channels (histidine), one for each proton name. The true
  p$K_\mathrm{a}$ of the site is the most efficient choice. If you have an estimate for a site from the
  equilibration, it is therefore worth using. The sampling is exact for every value. Do not change the values
  during production.

```python
prescreen = InherentPKaPrescreen(leniencyKT=1.0,
                                 inherentPKa={3: 6.2, 10: {"HD1": 6.0, "HE2": 6.8}})
```

The pre-screen never changes what is sampled. It only changes how many switches are run. In
`simulation.getTitrationStatistics()`, `prescreenRate` is the share of the moves that the pre-screen stopped.
The acceptance per switch that was actually run is `switchAcceptanceRate`. Use this number to judge the switch
protocol. The counts themselves are `numAttempts`, `numSwitches` and `numAccepted`.

The pre-screen applies to single-site changes and to proton transfers, and it works with both engines. It is
most useful if a switch is expensive and the sites are far from their p$K_\mathrm{a}$. In a sweep over a protein
at neutral pH, it removes most of the switches with almost no loss of acceptance.
{doc}`../theory/ncmc-detailed-balance` describes the construction and shows why it is exact.

## What the integrator contributes

The settings above define the switch, and the integrator adds a few more. Its Langevin parameters control the
dynamics between the sweeps.

If you pass a normal `LangevinMiddleIntegrator`, the switch uses the step size and the constraint tolerance of
this integrator as well. A compound integrator from {func}`~protonica.integrator.createCpHMDIntegrator` has two
separate step sizes, `langevinStepSize` for the dynamics and `vvStepSize` for the switch. Each of them is 2 fs
by default. If you set only `langevinStepSize=4 * femtoseconds`, the dynamics runs at 4 fs and the switches
still run at 2 fs. A normal integrator with 4 fs runs both at 4 fs. If you want the same behavior from the
compound integrator at a step size other than 2 fs, set `vvStepSize` as well. A system without constraints, for
example, needs a shorter step. It needs this step in the switches too, because a switch moves every atom.

The temperature of the integrator is also the temperature of the acceptance criterion. It is read before every
sweep, so `integrator.setTemperature(...)` changes both. Two other things do not follow. The reference energies
belong to the temperature at which they were calibrated (see above). In the hybrid engine, the screening by the
salt is calculated for the temperature at which you create the simulation. This engine therefore refuses to
titrate if the temperature differs from it by more than 2 K.

The switch runs inside a special integrator, the switching propagator. The propagator changes the charges and
accumulates the work in its own program, and not from Python. This program has to be written for the current
protocol and for the sites of the system. {class}`~protonica.cphsimulation.CpHSimulation` therefore creates the
propagator itself and combines it with your integrator in a compound integrator,
{attr}`simulation.compoundIntegrator <protonica.cphsimulation.CpHSimulation.compoundIntegrator>`. The details
depend on the integrator that you pass:

- A normal `LangevinMiddleIntegrator` becomes a part of the compound integrator without changes. If you change
  its step size or its constraint tolerance later, the propagator follows. Set the force groups before you
  create the simulation, because the program is written for them. If you change them afterwards, the simulation
  refuses to titrate.
- If you pass a compound integrator from `createCpHMDIntegrator`, the simulation creates a new one with the same
  settings. The integrator in use is then not the one that you passed.
- If you assembled a `CompoundIntegrator` yourself, it cannot be rebuilt in this way. It is used exactly as it
  is, and its switches are driven from Python.

This arrangement is described in {doc}`../theory/parameter-offsets`. It does not reduce the accuracy, and it
saves three force evaluations per segment. At the default propagation length, this is a few percent of a switch.
For a very short propagation, the switch runs up to 2.5 times faster.

### Random number seeds

A simulation derives all of its random numbers from one seed:

```python
simulation = CpHSimulation(topology, system, integrator, sites, pH=7.0, seed=12345)
```

If you do not pass `seed=`, the simulation draws a new seed and stores it. You can therefore repeat any run
afterwards. The number that you need is `simulation.seed`, so let your script write it to the output:

```python
print("seed:", simulation.seed)
```

The seed is used for two things:

- **The Monte Carlo decisions.** They are drawn from the generator of the simulation,
  {attr}`simulation.random <protonica.cphsimulation.CpHSimulation.random>` (a `random.Random`). This generator
  decides which sites are paired, in which order the sites are visited, which state each of them proposes and
  whether a move is accepted.
- **The dynamics.** It uses a random number seed that is derived from this seed. The simulation sets it on the
  integrator of the dynamics, on the switching propagator, on an Andersen thermostat and on a barostat, unless
  your script has already set a seed there.

With `rejectionVelocities="reinitialize"`, new velocities are drawn after every move. Each of these draws gets
its own seed from `simulation.random`.

Three things are drawn outside the simulation, and `seed=` does not affect them:

- The starting velocities are drawn by your script. They repeat with the run if you seed them from the generator
  of the simulation:
  `simulation.context.setVelocitiesToTemperature(temperature, simulation.random.randrange(1, 2**31))`.
- The structure is built by the `Modeller` of OpenMM, which places hydrogens and ions with the `random` module
  of Python. Call `random.seed(n)` before you build the structure to make this repeatable. The simulation itself
  does not use this module, so `random.seed(n)` has no effect on a run.
- The exchange decisions of a replica-exchange run have their own seed (see {doc}`replica-exchange`).

If you set a seed on the integrator, as in any OpenMM run, it is kept for the dynamics. In this case `seed=`
affects only the Monte Carlo decisions:

```python
from openmm import LangevinMiddleIntegrator
from openmm.unit import kelvin, picosecond, femtoseconds

integrator = LangevinMiddleIntegrator(298.15*kelvin, 1.0/picosecond, 2.0*femtoseconds)
integrator.setRandomNumberSeed(12345)
```

In both cases, the simulation also sets the seed of the dynamics on the switching propagator, and on an Andersen
thermostat if the `System` has one. This is necessary because OpenMM does not seed them separately. On the
Reference platform they all draw from one generator, which gets the seed of the last one that is initialized.
The GPU platforms refuse to create a Context with two different seeds. For the same reason, the simulation is
refused if you have set two different seeds on them.

A barostat draws its box moves from another kind of generator, which it seeds itself. On the Reference and CPU
platforms, the integrators seed this generator again after the barostat. Their seed then decides the box moves,
and a seed that you set on the barostat has no effect. Where this does not happen, the seed of the barostat
decides. For this reason, a barostat without a seed gets the seed of the integrators.

If you assembled a `CompoundIntegrator` yourself, the simulation does not change it or its seeds. It also does
not change the seeds of the thermostat and the barostat of its `System`. The argument `seed=` then covers only
the Monte Carlo decisions, and your script has to seed the rest.

One seed always gives the same sequence of random numbers. If two replicas are built with the same seed, they
get the same thermostat noise and decide their moves with the same numbers. The same is true for replicas whose
integrators were all given one seed. {class}`~protonica.replica_exchange.PHReplicaExchange` refuses to start in
both cases. Replicas without a seed each draw their own, and the exchange log records these seeds.

If you continue a run from a saved state and use the seed of the previous job again, the random numbers of that
job are repeated. Use a new seed for each continuation, or none. In a replica exchange, you can use
`seed=base + 1000*job + comm.rank`. With `base + job + comm.rank`, a replica would repeat the numbers that its
neighbor had in the previous job.

A checkpoint is different, because it contains the state of OpenMM's random number generator. If you
continue from a checkpoint, the thermostat draws the same numbers as in an uninterrupted run, whatever seed is
set. If the `System` has a barostat, the two runs still diverge once the box moves. This also happens in plain
OpenMM, because a checkpoint does not restore everything that a barostat contains. The generator of the
simulation itself is not in a checkpoint. To continue its sequence, save `simulation.random.getstate()` together
with the checkpoint and pass it to `simulation.random.setstate()` in the next job.

A seed fixes the random numbers but not the arithmetic. A trajectory repeats bit for bit on the Reference
platform, and on the CPU platform with one thread. On all other platforms it repeats only statistically (see
{doc}`../theory/finite-precision`). On the Reference platform, the simulation also has to be the only one in the
process, because every Context there seeds the one generator from which all of them draw. The same applies on
the CPU platform to a `System` with a barostat, because its box moves come from that generator.

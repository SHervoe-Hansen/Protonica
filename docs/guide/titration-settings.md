# Configuring the titration

The defaults run a sensible constant-pH simulation. These are the settings that shape the titration. They are given to
{class}`~protonica.cphsimulation.CpHSimulation` when it is made, an `NCMCEngine(...)` as its `engine=` and a
`MoveSet(...)` as its `moveSet=`; the pKa are set on the simulation afterwards.

| Setting | What it decides, and the default | A reason to change it |
|---|---|---|
| [`referenceEnergies=`](#the-reference-energies) | the reference energies: the bundled table of the force field, the water model and the engine | another force field, water model or temperature |
| [`setReferencePKa(...)`](#pka-values) | the model pKa: those of `protonica/data/pKa.json` | a comparison with a program that uses other values |
| [`titrationInterval=`](running-cphmd.md#setting-the-ph-and-running) | the MD steps from one sweep to the next: 500 | a sweep costs far more than the dynamics between two: 1000 to 5000 |
| [`NCMCEngine(perturbationSteps, propagationSteps)`](#the-switch-and-the-acceptance-rate) | the length of a switch: 400 × 50 MD steps, which is 40 ps at 2 fs | few moves are accepted: more `propagationSteps` |
| [`NCMCEngine(freeze)`](#what-relaxes-during-the-switch) | what a switch holds fixed: nothing (`None`) | proton transfers need `"titratable"` |
| [`MoveSet(pairProbability, cutoff)`](#the-move-set) | proton transfers between neighbors: none (`pairProbability=0.0`) | two sites that share a proton |
| [`prescreen=`](#pre-screening-on-the-inherent-pka) | a test before each switch: none | `InherentPKaPrescreen()` leaves out most of the switches that have little chance |
| [the integrator](#what-the-integrator-contributes) | the temperature, and the step size of the dynamics and of the switch | another temperature, with reference energies of its own |
| [`seed=`](#random-number-seeds) | the random numbers: a seed is drawn, and kept as `simulation.seed` | to repeat a run |

The reference energies, the model pKa and the temperature decide where a site titrates. The others do not change what
is sampled, only how fast it converges and what it costs.

## The reference energies

The {doc}`acceptance criterion <../theory/acceptance-criterion>` combines the solution pH, each residue's
experimental model-compound pKa, and a calibrated reference free energy $\Delta G_\text{ref}$. The
reference energies are a table that was calibrated for one force field, one water model and one engine,
and a simulation that is given none finds its own among the bundled ones:

```python
simulation = CpHSimulation(topology, system, integrator, sites)
print(simulation.getReferenceEnergies())
# ReferenceEnergies(forcefield='amber10', waterModel='tip3p', model='charge_accumulation',
#                   residues=[...])
```

It asks three things of what it is made of, before it touches the `System`:

- **The force field** is the bundled constant-pH file the titration sites were made from
  (`amber10-constph.xml` gives `amber10`), which is recognized by its content wherever the file lives.
- **The water model** is read from one water molecule of the `System`: the number of its particles, the
  charge of its hydrogens and the Lennard-Jones parameters of its oxygen tell TIP3P, TIP3P-FB, SPC/E,
  OPC3, TIP4P-Ew, TIP4P-FB, OPC and TIP5P apart.
- **The model** is the engine's, `engine.referenceModel`: `charge_accumulation` for the NCMC engine,
  whose moves leave the box non-neutral and rely on the uniform Ewald background (see {doc}`net-charge`),
  and `hybrid_<gbModel>` for the {doc}`hybrid engine <hybrid-solvent>`. The NCMC engine's tables are therefore for
  a `System` that computes its electrostatics with a lattice sum, `nonbondedMethod=PME` (or `LJPME`, or `Ewald`). A
  `createSystem` that is not told so makes one without (`NoCutoff`), which the constructor refuses.

The table is then `protonica/data/reference_energies/<force field>_<water>/<model>.json`, and it has to
hold a value for every titratable proton of the sites. Three are bundled:

| Force field | Water | Engine | Table |
|---|---|---|---|
| amber10 | TIP3P | NCMC | `amber10_tip3p/charge_accumulation.json` |
| amber10 | TIP3P | hybrid, OBC1 with 0.1 M GB salt | `amber10_tip3p/hybrid_obc1.json` |
| ff19SB, its termini too | OPC | NCMC | `ff19sb_opc/charge_accumulation.json` |

A reference energy depends on the temperature too, and the bundled tables were calibrated at 298.15 K.
A simulation at another temperature uses its table all the same, and a `UserWarning` says so at the first sweep
if the two are more than 2 K apart (300 K passes for 298.15 K). For accurate values at 310 K, calibrate there
(`calibrateReferenceEnergies(..., temperature=310*kelvin)`, see {doc}`calibration`) and pass the
table; the model p$K_\mathrm{a}$ values, which are those of 25 °C, move with the temperature as well. What
is not compared is the salt in the box with the ionic strength that a table records (none, for the
bundled tables of the NCMC engine).

No other table is used in the place of one that is not found. Where the sites are not those of one
bundled force field (states of a file of your own, states made by hand, states that another file gave
its Lennard-Jones parameters), where the water is none of the eight, or where no table is bundled for
the three, the constructor raises a `ValueError` that says what it found and which tables are bundled.
Such a simulation is given its table, as below, after it has been calibrated (see {doc}`calibration`).

The simulation keeps a copy of the table as its own. A value of it is read with
`simulation.getReferenceEnergy(...)` and changed with `simulation.setReferenceEnergy(...)`, as a number in kJ/mol or
an `openmm.unit` quantity, at any time between sweeps. This is convenient for trying a fresh
calibration without editing the shipped file:

```python
simulation.setReferenceEnergy("AS4", -154.7)                # kJ/mol, by the site's key
simulation.setReferenceEnergy("HIP", -66.6, proton="HE2")   # histidine has two values
simulation.getReferenceEnergies().save("my_energies.json")  # the table in force
```

A table of your own is given whole when the simulation is built, as a
{class}`~protonica.referenceenergies.ReferenceEnergies` or as the path of its file, and is then used as
it is, with nothing looked for:

```python
from protonica import ReferenceEnergies

simulation = CpHSimulation(..., referenceEnergies="my_energies.json")
simulation = CpHSimulation(..., referenceEnergies=ReferenceEnergies(
    {"AS4": -160.8, "HIP": {"HD1": -79.9, "HE2": -66.6}}))
# one of the bundled tables
simulation = CpHSimulation(...,
                           referenceEnergies="amber10_tip3p/charge_accumulation.json")
```

What such a table says of itself is compared with the run. A table that names its force field, its water
model, its model or its temperature (a file does, in its `metadata`) and is passed to a simulation whose
data answer otherwise is used all the same, and a `UserWarning` says what differs. A table that names nothing claims
nothing, and whether a table holds a value for every site is not asked before a move needs one, so that a
calibration can start from an empty table (`ReferenceEnergies()`) and fill it. Give a table of your own the `waterDensity` of its
calibration as well: without it the pKa of a protein are not [corrected for its box](protein-box-offset).

Neither a checkpoint nor a saved state holds the table, so a script that continues a run gives it
again.

## pKa values

The experimental model-compound pKa values are read from `protonica/data/pKa.json`. The simulation
hands them out with `simulation.getReferencePKas()` and `simulation.getReferencePKa(...)`, and they are changed like
the energies:

```python
simulation.setReferencePKa("CYS", 9.0)
```

Each value is keyed by the proton its deprotonation removes, with `"default"` standing for every
titratable proton of the residue. Histidine has two channels and therefore two keys, and because a
tautomer is named after the proton it keeps, the names cross over: `"HD1"` holds the pKa of HIP losing
HD1 to become HIE (6.5), and `"HE2"` that of HIP losing HE2 to become HID (7.1). This is the
experimental assignment, in which HIE, the Nε2-H tautomer, is the favored neutral form (Tanokura,
*Biochim. Biophys. Acta* 742, 576, 1983). Amber's constant-pH implementation has the two values the
other way round, 6.5 for HIP to HID and 7.1 for HIP to HIE, so exchange them when a histidine is to be
compared with an Amber run:

```python
simulation.setReferencePKa("HIP", 7.1, proton="HD1")
simulation.setReferencePKa("HIP", 6.5, proton="HE2")
```

One caveat is worth stating. Which microstates are grouped into one macrostate follows the entries of
this table and not the values they hold: the protons that share an entry, such as the four placements
of a carboxylate's proton under `"default"`, are one form, and protons that have an entry each, such as
histidine's two, are forms of their own, also where the two values are equal. Changing a value
shifts the acceptance bias from the next move on, because it is read live, and leaves the grouping as
it is. Giving a proton its first value of its own, where the residue's `"default"` served it, makes an
entry: the states that carry that proton are a form of their own from then on, and `setReferencePKa`
says so in a warning. That moves the titration curve even where the value is the one the proton had. Each
form is weighed by itself, so a carboxylate with one of its four placements set apart holds its proton
two thirds of the time at pH = p$K_\mathrm{a}$, and one with an entry for each placement four fifths,
as if its p$K_\mathrm{a}$ were 0.6 higher. A residue that loses one proton is given one value, whatever
the number of places its states have for it.

The reference energy of a residue stays as it is when its p$K_\mathrm{a}$ is changed: it is the free energy of
the deprotonation in the force field, which knows no p$K_\mathrm{a}$.

## The move set

Each sweep proposes one move per site. By default that is a single-site move, which changes the residue's
protonation state on its own. Two nearby sites may instead be given a proton-transfer move, which relocates
one proton from a donor to an acceptor and thereby conserves the total charge. Both are constructed to
satisfy detailed balance without a bias from the number of representational microstates.

Transfers are asked for with a {class}`~protonica.moves.MoveSet`, and they need an engine that holds the titrating
residues fixed during a switch ([below](#what-relaxes-during-the-switch)):

```python
from openmm.unit import nanometers
from protonica import MoveSet, NCMCEngine

simulation = CpHSimulation(topology, system, integrator, sites,
                           engine=NCMCEngine(freeze="titratable"),
                           moveSet=MoveSet(pairProbability=0.25, cutoff=0.2*nanometers))
```

`pairProbability` is the chance that a site with an eligible, still-unpaired neighbor titrates as a pair
rather than singly, and `cutoff` sets how close two titrating hydrogens must be for their sites to
count as neighbors. (Without a `pairProbability` the `cutoff` is not read.) The two move types themselves are
fixed, and the move set tunes only how often pairs are attempted and how a neighbor is defined.

Transfers have a price: the engine that they need holds the titrating residues in every switch, that of a single
site as well, and each then takes more work. For a capped aspartate it took as much as with the whole solute held.
So ask for them where two sites share a proton, and look whether they come about: the statistics count them
(`numPairAttempts` and `numPairAccepted` of `simulation.getTitrationStatistics()`). None means that there was no proton to pass
when the two were paired. They did not come within the `cutoff`, or both held a proton, or neither did.

## What relaxes during the switch

How a titration move is carried out is described by one object, the *engine*, which the simulation
takes as `engine=`. {class}`~protonica.ncmc.NCMCEngine` holds the three things this section and the
next are about: what is held fixed during a switch, how long the switch is, and what a rejection does
to the velocities. Left out, the simulation runs `NCMCEngine()`, the defaults described here. An
engine is a description and nothing more. It checks its arguments when it is built, it cannot be
changed afterwards, the same one can be given to several simulations, and the one a simulation was
built with is read back as `simulation.engine`. (The other engine, the legacy explicit/implicit hybrid, is
the subject of {doc}`hybrid-solvent`.)

During each nonequilibrium switch the system relaxes around the changing charges, and the engine's `freeze`
argument can hold a part of it fixed. By default nothing is held (`None`): the residue, the protein and the
water all move. `"titratable"` holds the residues that host a titrating site, and `"solute"` every atom that
is not water, so that only the solvent responds. The choice affects the switch alone, since ordinary
structural MD always moves every atom.

Holding less costs nothing, because the forces are calculated on every atom either way, and it dissipates less.
On solvated lysozyme, a switch of Glu7 took 37 kJ/mol less work with nothing held than with the solute held, and
its work varied seven times less. That is fifteen times the thermal energy, which can decide whether a site inside
a protein ever changes its state.

An accepted switch leaves the atoms where it took them, 40 ps of dynamics further, while the clock and the step
count of the simulation stand still. In a trajectory that is a jump between two frames.

It does not affect what is sampled. $\Delta G_\text{ref}$ is a thermodynamic quantity, obtained from
alchemical $\lambda$-window BAR calculations on a model compound rather than from any switch (see
{doc}`calibration`), so it does not depend on the freeze setting and none of these choices calls for a
recalibration. What the setting changes is the switch's efficiency: how far from reversible it runs, and
therefore how much work it dissipates and how often it is accepted. A calibration is confirmed the same
way whichever setting is in force — titrate the model compound at `pH = pKa` and check that it sits at
50% protonated.

What freezing protects is the *proposal*, not the switch. The nonequilibrium construction is exact
whichever atoms are pinned. What needs them pinned is the proton-transfer move: the move set pairs
sites on the distance between their titrating hydrogens, and that pairing probability cancels between
the forward and reverse moves only if the neighbor graph is the same at both ends of the switch.
`"titratable"` is therefore the smallest freeze that keeps a transfer valid.

A single-site proposal never reads the geometry, so with the default move set there is nothing to invalidate.
A move set that pairs is refused beside an engine that holds nothing when the simulation is built, and again on
every sweep against the proposals actually produced — which also catches a `pairProbability` raised after
construction, or a move set of your own that pairs by another rule.

## The switch and the acceptance rate

The nonequilibrium switch carries a site between protonation states along a linear charge path, divided
into a number of perturbation steps, each embedded in a stretch of MD propagation so that the
surroundings relax as the charges change. The two counts are the engine's:

```python
simulation = CpHSimulation(topology, system, integrator, sites,
                           engine=NCMCEngine(perturbationSteps=400, propagationSteps=50))
```

`perturbationSteps` is the number of perturbation steps along the charge path, 400 by default, and
`propagationSteps` is the number of MD steps per perturbation step, 50 by default. By default half of
them are taken before the perturbation and half after it, which makes the switch exactly time-symmetric
(its reverse move retraces it; see {doc}`../theory/ncmc-detailed-balance`), so the count must be even.
The original order, the perturbation followed by the whole propagation, remains available as
`NCMCEngine(..., segmentOrder="perturb-first")` and takes any count. To change the perturbation
itself, a driver of your own (a {class}`~protonica.ncmc.NCMCDriver` or a subclass of it) is passed as
`driver=`, in place of the two counts and the order, which it carries itself:

```python
from protonica import NCMCEngine
from protonica.ncmc import NCMCDriver, PropagationKernel

driver = NCMCDriver(numSegments=400,
                    propagationKernel=PropagationKernel(stepsPerSegment=50))
simulation = CpHSimulation(topology, system, integrator, sites,
                           engine=NCMCEngine(driver=driver))
```

Without one, every simulation gets a driver of its own from the counts, and it is that driver,
`simulation.titration.ncmcMove.driver`, which a move runs.

A longer switch dissipates less work and is accepted more often, and it costs in proportion. Its length is the
product of the two counts, and they do different things:

- **`propagationSteps` sets the length.** Where few moves are accepted, this is the number to raise. On solvated
  lysozyme each doubling of the length still lowered the mean work by 4.4 kJ/mol at the default of 40 ps, and paid for
  itself in accepted moves (measured with the solute held fixed). The gain ends once many moves are accepted: for a
  model compound the default is long enough.
- **`perturbationSteps` stays at 400.** Fewer than about 100 make the path of the charges so coarse that it costs
  accepted moves, and more than 400 gain nothing and add their own cost ({ref}`measured <segments-of-a-switch>` on a
  protein and on a model compound).

`propagationSteps=0` gives an instantaneous switch, in which nothing relaxes.

{doc}`testing-the-switch` measures for a system of yours what a longer switch gains, and whether a switch is what the acceptance takes it for.

The acceptance rate of {meth}`~protonica.cphsimulation.CpHSimulation.getTitrationStatistics` is the first number to
look at, and {ref}`the guide to a run <what-a-sweep-costs>` says what to expect of it. A rate that stays low for a model compound at its pKa,
however long the switch, is more often the sign of a reference energy that does not belong to the force field, which is
a question of {doc}`calibration <calibration>`.

What becomes of the velocities when a move is decided is the engine's `rejectionVelocities`. The default,
`"reverse"`, flips the momenta of a rejected move and leaves those of an accepted one. `"reinitialize"`
draws new velocities from the Maxwell-Boltzmann distribution after every move, an accepted one too: from
some velocities a switch is accepted more often than from others, and new ones after the rejected moves
alone would leave the populations of the states wrong.

(inherent-pka-prescreen)=
## Pre-screening on the inherent pKa

Most of the switches of a titration end in rejection, and at a pH far from a site's p$K_\mathrm{a}$
almost all of them do: the chemical term of the acceptance alone already decides the outcome. The
two-step scheme of Chen and Roux (2015), which NAMD implements, runs the switch only after a cheap
Metropolis test on that term with an *inherent* p$K_\mathrm{a}$, and corrects the acceptance of the
switches that are run so that the sampled ensemble is unchanged. Protonica offers it through
{class}`~protonica.prescreen.InherentPKaPrescreen`:

```python
from protonica import InherentPKaPrescreen

simulation = CpHSimulation(topology, system, integrator, sites,
                           prescreen=InherentPKaPrescreen())
```

With the defaults the inherent p$K_\mathrm{a}$ of every site is its reference value and the first
stage runs a change with probability $\min\{1, 10^{-\sum_i \nu_i (\mathrm{pH} - \mathrm{p}K_{a,i})}\}$,
where $\nu_i$ is $+1$ for a site that takes up a proton, $-1$ for one that gives one off and 0 for one whose
proton only changes its place. A deprotonation two units below the p$K_\mathrm{a}$ therefore runs one switch in
a hundred, while a favorable change always runs. A move stopped there is a rejection and gets the usual
rejected-move velocity protocol. Two settings tune it:

- `leniencyKT` (default 0) relaxes the first stage by a factor $e^{c}$. Zero is the scheme of the
  literature; a product of two Metropolis factors is never larger than the single test on their sum,
  so at zero leniency the two stages give away acceptance whenever the chemical term and the work of
  the switch pull in opposite directions. A leniency
  restores the one-piece test for the changes whose chemical term is within $c$ of zero, and one to
  two $k_\mathrm{B}T$ recovers most of what is lost at a small cost in switches run.
- `inherentPKa` sets per-site values, keyed by site index, either one value per site or one per
  proton name for a residue with several channels (histidine). The true p$K_\mathrm{a}$ of the site
  is the most efficient choice, and a per-site estimate from the equilibration is worth passing in;
  any value is exact. Keep the values fixed during production.

```python
prescreen = InherentPKaPrescreen(leniencyKT=1.0,
                                 inherentPKa={3: 6.2, 10: {"HD1": 6.0, "HE2": 6.8}})
```

The pre-screen never changes what is sampled; it changes how many switches are run. Of
`simulation.getTitrationStatistics()`, `prescreenRate` is then the share of the moves that it stopped, and
`switchAcceptanceRate`, the acceptance per switch actually run, is the number that diagnoses the switch
protocol (the counts are `numAttempts`, `numSwitches` and `numAccepted`). It
applies to single-site changes and proton transfers alike and to both engines, and it pays off where
the switch is expensive and the sites sit away from their p$K_\mathrm{a}$: in a sweep over a protein
at neutral pH it removes most of the switches at almost no loss of acceptance. The construction and
its exactness are set out in {doc}`../theory/ncmc-detailed-balance`.

## What the integrator contributes

The settings above shape the switch, and the integrator carries a few of its own. Its Langevin
parameters govern the structural MD between sweeps. The step used inside the switch is the
integrator's own when a stock `LangevinMiddleIntegrator` is passed: the dynamics and the switches
then run at one step size and one constraint tolerance. A compound from
{func}`~protonica.integrator.createCpHMDIntegrator` sets the two apart, `langevinStepSize` for the
dynamics and `vvStepSize` for the switch, and each has its own default of 2 fs: with
`langevinStepSize=4 * femtoseconds` alone the dynamics run at 4 fs and the switches still at 2 fs,
where the stock integrator at 4 fs runs both at 4 fs. Pass `vvStepSize` as well to have the two
routes agree at a step other than 2 fs. A system that needs a shorter step, one without constraints say,
needs it in the switches too, for they move every atom.

The temperature of the integrator is also the one that enters the acceptance criterion. It is read before every
sweep, so `integrator.setTemperature(...)` changes both. The reference energies do not follow it: they are those of the
temperature they were calibrated at (see above). Neither does the salt of the hybrid engine, whose screening is worked
out for the temperature that the simulation is made at: more than 2 K away from it, that engine refuses to titrate.

The switch itself runs inside the switching propagator, which advances the charges and accumulates the work in its own
program rather than from Python, and that program has to be written for the protocol in force and for the sites of this
system. {class}`~protonica.cphsimulation.CpHSimulation` therefore makes the propagator, and a compound integrator of the
two: {attr}`simulation.compoundIntegrator <protonica.cphsimulation.CpHSimulation.compoundIntegrator>`. A stock
`LangevinMiddleIntegrator` becomes a part of it as it is, and the propagator follows its step size and its constraint
tolerance if they are changed later. Its force groups are set before the simulation is made, because the program is
written for them: if they are changed afterwards, the simulation refuses to titrate. Of a compound from
`createCpHMDIntegrator` a new one is made with every setting kept, so there the integrator in use is not the one that
the caller holds. A `CompoundIntegrator` assembled by hand cannot be reproduced this way and is used exactly as given,
its switches driven from Python. The arrangement is described in {doc}`../theory/parameter-offsets`;
it costs nothing in accuracy and saves three force evaluations per segment, which is a few percent of
a switch at the default propagation length and up to 2.5 times for a very short one.

### Random number seeds

A simulation draws every random number it needs from one seed:

```python
simulation = CpHSimulation(topology, system, integrator, sites, pH=7.0, seed=12345)
```

Without `seed=` it draws one afresh and keeps it, so a run can be repeated afterwards whether or not
it was seeded. `simulation.seed` is the number to pass; have the script write it where the output goes:

```python
print("seed:", simulation.seed)
```

The seed decides two things. The Monte Carlo side, that is which sites pair, in which order they are
visited, which state each proposes and whether a move is accepted, is drawn from the simulation's
own generator, {attr}`simulation.random <protonica.cphsimulation.CpHSimulation.random>` (a
`random.Random`). The dynamics take a random number seed derived from it, which the simulation puts
on the structural integrator, on the switching propagator, on an Andersen thermostat and on a
barostat, wherever the script set none. The velocities that `rejectionVelocities="reinitialize"` draws
after every move are seeded from `simulation.random` as well, each draw with a seed of its own.

Three things are drawn outside the simulation, and `seed=` does not reach them:

- The starting velocities, which the script draws. Seeded from the simulation's generator they
  repeat with the run: `simulation.context.setVelocitiesToTemperature(temperature, simulation.random.randrange(1, 2**31))`.
- The structure. OpenMM's `Modeller` places hydrogens and ions with Python's `random` module, so a
  `random.seed(n)` before the structure is built fixes that. Once the simulation exists, Python's
  `random` plays no part in it: `random.seed(n)` does not fix a run.
- The exchange decisions of a replica-exchange run, which have their own seed (see
  {doc}`replica-exchange`).

A seed set on the integrator itself, as for any OpenMM run, is kept for the dynamics, and `seed=`
then decides the Monte Carlo side alone:

```python
from openmm import LangevinMiddleIntegrator
from openmm.unit import kelvin, picosecond, femtoseconds

integrator = LangevinMiddleIntegrator(298.15*kelvin, 1.0/picosecond, 2.0*femtoseconds)
integrator.setRandomNumberSeed(12345)
```

Whichever of the two it is, the simulation puts that seed on the switching propagator as well, and
on an Andersen thermostat if the `System` has one, because OpenMM does not seed them one by one. On
the Reference platform they draw from one generator, which the last of them to be initialized seeds,
and the GPU platforms refuse to create a Context from two different seeds. Two different seeds among
them are refused for the same reason. A barostat draws its box moves from a generator of its own
kind, which it seeds itself; on the Reference and CPU platforms the integrators seed that generator
again after it, so their seed decides the box moves and a seed set on the barostat has no effect.
Where nothing does, the barostat's seed decides, which is why a barostat without one is given the
integrators'. A `CompoundIntegrator` assembled by hand is left as it is, seeds included, with the
thermostat and the barostat of its `System`: `seed=` then covers the Monte Carlo side, and the rest
is the script's to seed.

One seed gives one sequence of random numbers, wherever it is used. Replicas built with the same
seed are driven by the same noise and decide their moves on the same numbers, and so are replicas
whose integrators were all given one seed; {class}`~protonica.replica_exchange.PHReplicaExchange`
refuses to start either. Built without a seed, each draws its own, and the exchange log records
them. A run continued from a saved state under the seed of the job before it repeats that job's
random numbers. Give every such continuation a seed of its own, or none. (In a replica exchange,
`seed=base + 1000*job + comm.rank`: with `base + job + comm.rank`, a replica would repeat its neighbor's
numbers of the job before.) A checkpoint is different for the dynamics: it holds the state of OpenMM's random
number generator, so the thermostat of a run continued from a checkpoint draws the numbers the
uninterrupted run would have drawn, whatever seed is set. With a barostat in the `System` the two
runs part all the same once the box moves, in plain OpenMM as here, because a checkpoint does not
bring back all a barostat holds. The simulation's own generator is not in a checkpoint either. To
continue its sequence, keep `simulation.random.getstate()` beside the checkpoint and hand it to
`simulation.random.setstate()` in the next job.

A seed fixes the random numbers, not the arithmetic: a trajectory repeats bit for bit on the
Reference platform, or on the CPU platform with one thread, and only statistically elsewhere (see
{doc}`../theory/finite-precision`). On the Reference platform it also has to be the only simulation
in the process: every Context created there seeds the one generator all of them draw from. The same
holds on the CPU platform for a `System` with a barostat, whose box moves come from that generator.

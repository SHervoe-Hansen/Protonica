# Configuring the titration

```{warning}
Protonica is under active development. None of the API calls are final.
```

The defaults run a sensible constant-pH simulation, but several settings shape how the titration
behaves. They fall into a few groups: the thermodynamic reference that anchors the acceptance criterion,
the set of moves attempted each sweep, and the nonequilibrium switch that carries a site between
protonation states. Most are passed to {class}`~protonica.cphsimulation.CpHSimulation` when it is
constructed, and a few reside on the integrator.

## The reference scheme

The {doc}`acceptance criterion <../theory/acceptance-criterion>` combines the solution pH, each residue's
experimental model-compound pKa, and a calibrated reference free energy $\Delta G_\text{ref}$. Two
constructor arguments select where those reference energies come from. `forcefield_water` names the
force-field and water-model combination, and `reference_model` names the charge-neutrality scheme:

```python
sim = CpHSimulation(topology, system, integrator, sites,
                    forcefield_water="amber10_tip3p",
                    reference_model="charge_accumulation")
```

Together they point at `protonica/data/reference_energies/<forcefield_water>/<reference_model>.json`.
The default `charge_accumulation` scheme leaves the box non-neutral and relies on the uniform Ewald
background, and its shipped values are calibrated for amber10/TIP3P. Other force-field combinations must
be calibrated first (see {doc}`calibration`). How the net-charge change from (de)protonation is handled,
and the schemes that address it, are covered in {doc}`net-charge`.

```{warning}
The alternative `charge_neutralization_K+` scheme, a co-ion neutralization with an explicit potassium
ion (used with `neutralize=True` and `positive_ion="K+"` at build time), is under construction and not
yet calibrated. No reference-energy file is shipped for it, and selecting it raises `NotImplementedError`
at construction (see {doc}`net-charge`). Use the default `charge_accumulation` scheme for quantitative
work.
```

The loaded energies reside in `sim.titration.gref_map` as a nested dictionary in kJ/mol, and can be
overridden in place before a run. This is convenient for trying a fresh calibration without editing the
shipped file:

```python
sim.titration.gref_map["residues"]["AS4"]["default"] = -154.7   # kJ/mol
```

## pKa values

The experimental model-compound pKa values are read from `protonica/data/pKa.json` and held in
`sim.titration.pka_map`. They can be overridden in the same way:

```python
sim.titration.pka_map["residues"]["CYS"]["default"] = 9.0
```

Each value is keyed by the proton its deprotonation removes, with `"default"` standing for every
titratable proton of the residue. Histidine has two channels and therefore two keys, and because a
tautomer is named after the proton it keeps, the names cross over: `"HD1"` holds the pKa of HIP losing
HD1 to become HIE (6.5), and `"HE2"` that of HIP losing HE2 to become HID (7.1). This is the
experimental assignment, in which HIE, the Nε2-H tautomer, is the favoured neutral form (Tanokura,
*Biochim. Biophys. Acta* 742, 576, 1983). Amber's constant-pH implementation has the two values the
other way round, 6.5 for HIP to HID and 7.1 for HIP to HIE, so exchange them when a histidine is to be
compared with an Amber run.

One caveat is worth stating. The grouping of degenerate microstates into macrostates is computed once,
when the simulation is constructed, from the pKa values in force at that moment. Overriding a pKa
afterwards shifts the acceptance bias immediately, because it is read live, but it does not regroup the
macrostates. For a residue with distinct tautomer channels, of which histidine has two, change the pKa
before constructing the simulation so that the grouping remains consistent with the value used.

## The move set

Each sweep proposes one move per site. A site with no titrating neighbor is given a single-site move,
which changes that residue's protonation state on its own. Two nearby sites may instead be given a
proton-transfer move, which relocates one proton from a donor to an acceptor and thereby conserves the
total charge. Both are constructed to satisfy detailed balance without a bias from the number of
representational microstates.

The mixture is controlled by a {class}`~protonica.moves.Scheduler` passed to the simulation:

```python
from protonica.moves import Scheduler

sim = CpHSimulation(topology, system, integrator, sites,
                    scheduler=Scheduler(pair_probability=0.25, cutoff_nm=0.2))
```

`pair_probability` is the chance that a site with an eligible, still-unpaired neighbor titrates as a pair
rather than singly, and `cutoff_nm` sets how close two titrating hydrogens must be for their sites to
count as neighbors. Setting `pair_probability=0.0` disables proton-transfer moves entirely and runs a
pure single-site titration, which requires no geometry. The two move types themselves are fixed, and the
scheduler tunes only how often pairs are attempted and how a neighbor is defined.

## What relaxes during the switch

During each nonequilibrium switch, part of the system is held fixed while the rest relaxes around the
changing charges, and the `freeze` argument chooses which part. The default, `"solute"`, holds every
non-water atom fixed so that only the solvent responds. Setting it to `"titratable"` freezes only the
residues that host a titrating site and lets the bulk protein, the ions, and the water all relax. The
choice affects the switch alone, since ordinary structural MD always moves every atom.

It does not affect what is sampled. $\Delta G_\text{ref}$ is a thermodynamic quantity, obtained from
alchemical $\lambda$-window BAR calculations on a model compound rather than from any switch (see
{doc}`calibration`), so it does not depend on the freeze setting and none of these choices calls for a
recalibration. What the setting changes is the switch's efficiency: how far from reversible it runs, and
therefore how much work it dissipates and how often it is accepted. A calibration is confirmed the same
way whichever setting is in force — titrate the model compound at `pH = pKa` and check that it sits at
50% protonated.

What freezing protects is the *proposal*, not the switch. The nonequilibrium construction is exact
whichever atoms are pinned. What needs them pinned is the proton-transfer move: the scheduler pairs
sites on the distance between their titrating hydrogens, and that pairing probability cancels between
the forward and reverse moves only if the neighbour graph is the same at both ends of the switch.
`"titratable"` is therefore the smallest freeze that keeps a transfer valid.

`freeze=None` pins nothing at all, and is accepted only for a move set that cannot propose a transfer:

```python
sim = CpHSimulation(topology, system, integrator, sites,
                    freeze=None, scheduler=Scheduler(pair_probability=0.0))
```

A single-site proposal never reads the geometry, so nothing is left to invalidate. Combining
`freeze=None` with a scheduler that pairs is refused when the simulation is built, and again on every
sweep against the proposals actually produced — which also catches a `pair_probability` raised after
construction, or a scheduler of your own that pairs by another rule.

## The switch and the acceptance rate

The nonequilibrium switch carries a site between protonation states along a linear charge path, divided
into a number of perturbation steps, each embedded in a stretch of MD propagation so that the
surroundings relax as the charges change. The two counts are set on the simulation:

```python
sim = CpHSimulation(topology, system, integrator, sites,
                    perturbation_steps=400, propagation_steps=50)
```

`perturbation_steps` is the number of perturbation steps along the charge path, 400 by default, and
`propagation_steps` is the number of MD steps per perturbation step, 50 by default. By default half of
them are taken before the perturbation and half after it, which makes the switch exactly time-symmetric
(its reverse move retraces it; see {doc}`../theory/ncmc-detailed-balance`), so the count must be even.
The original order, the perturbation followed by the whole propagation, remains available as
`PropagationKernel(steps_per_segment=..., segment_order="perturb-first")` and takes any count. For full
control, or to change the perturbation itself, a configured {class}`~protonica.ncmc.NCMCDriver` can be
passed instead of the two shortcuts, and the two forms are mutually exclusive:

```python
from protonica.ncmc import NCMCDriver, PropagationKernel

sim = CpHSimulation(topology, system, integrator, sites,
                    ncmc_driver=NCMCDriver(n_segments=400,
                                           propagation_kernel=PropagationKernel(steps_per_segment=50)))
```

A longer switch dissipates less work and so accepts more often, at a proportional increase in cost, and
`propagation_steps=0` gives an instantaneous switch with no relaxation. The two counts are not, however,
equivalent levers, and a 4000-switch scan settles how they trade
(`dev/protocol_scan/run_protocol_scan.py`, and {doc}`../theory/parameter-offsets` for why).

`perturbation_steps` is a floor to clear rather than a knob to tune. It is the number of segments $M$
into which the switch is divided, and the penalty for a coarse charge path falls as $1/M$, about
170 kJ/mol divided by $M$, measured the same on a protein and on a model compound. That is roughly
1 $k_\mathrm{B}T$ at 70 steps, 0.2 at the default of 400, and immeasurable beyond. Below about 100 it
bites hard, and at 10 perturbation steps the switch dissipates 18 kJ/mol more. Above about 400 there is
nothing left to buy, and every split from 1 to 250 propagation steps per perturbation gave the same
work and the same acceptance.

A finer split is not merely useless, however, but expensive, which is the other half of that result.
Each segment carries two energy-carrying force evaluations, a fixed cost amounting to about what one MD
step costs: 615 microseconds against 625 on solvated lysozyme, and 280 against 275 on the model
compound. A switch is therefore priced at roughly its MD steps plus its segments. At the default the
overhead is 2%, being 400 segments alongside 20000 MD steps. Dividing that same 40 ps into 20000
perturbations of one MD step each, which is the Chen-Roux arrangement, costs about twice as much for
precisely the acceptance measured above. Coarsening instead to 80 perturbations of 250 steps saves only
1.6%, while the $1/M$ dissipation rises from 0.17 to 0.86 $k_\mathrm{B}T$. The count is bounded from
both sides and the default sits between them: keep it at 400 and spend elsewhere.

`propagation_steps` is where the budget belongs, because it is what sets the *duration*. On solvated
lysozyme each doubling of the switch length still lowered the mean work by 4.4 kJ/mol at the default 40
ps, and raised the observed acceptance roughly eightfold, for twice the cost. If a run's acceptance rate
is low, lengthening the switch is therefore the lever, and it was still strongly net-positive at the
current default. The gain flattens once acceptance is high: on the model compound, at about 16%
acceptance, a doubling bought only about twofold.

The health of a run is read from {attr}`~protonica.cphsimulation.CpHSimulation.acceptance_rate`, and it
is the first diagnostic to consult. A low rate usually means the switch dissipates too much work for the
compute spent, and lengthening the switch is the lever to raise it. A rate that remains low even for a
generous switch is more often a sign that the reference energy is incorrect for the force field in use,
which is a calibration question (see {doc}`calibration`). When a rejected move restores the previous
state, `rejection_velocities` decides what happens to the velocities. The default, `"reverse"`, flips
the momenta, whereas `"reinitialize"` redraws them from the Maxwell-Boltzmann distribution.

## Pre-screening on the inherent pKa

Most of the switches of a titration end in rejection, and at a pH far from a site's p$K_\mathrm{a}$
almost all of them do: the chemical term of the acceptance alone already decides the outcome. The
two-step scheme of Chen and Roux (2015), which NAMD implements, runs the switch only after a cheap
Metropolis test on that term with an *inherent* p$K_\mathrm{a}$, and corrects the acceptance of the
switches that are run so that the sampled ensemble is unchanged. Protonica offers it through
{class}`~protonica.prescreen.InherentPKaPrescreen`:

```python
from protonica.prescreen import InherentPKaPrescreen

sim = CpHSimulation(topology, system, integrator, sites,
                    prescreen=InherentPKaPrescreen())
```

With the defaults the inherent p$K_\mathrm{a}$ of every site is its reference value and the first
stage runs a change with probability $\min\{1, 10^{-\sum_i \nu_i (\mathrm{pH} - \mathrm{p}K_{a,i})}\}$,
i.e. a deprotonation two units below the p$K_\mathrm{a}$ runs one switch in a hundred, while a
favorable change always runs. A move stopped there is a rejection and gets the usual rejected-move
velocity protocol. Two settings tune it:

- `leniency_kT` (default 0) relaxes the first stage by a factor $e^{c}$. Zero is the scheme of the
  literature; a product of two Metropolis factors is never larger than the single test on their sum,
  so at zero leniency the two stages give away acceptance whenever the chemical term and the work of
  the switch pull in opposite directions. A leniency
  restores the one-piece test for the changes whose chemical term is within $c$ of zero, and one to
  two $k_\mathrm{B}T$ recovers most of what is lost at a small cost in switches run.
- `inherent_pka` sets per-site values, keyed by site index, either one value per site or one per
  proton name for a residue with several channels (histidine). The true p$K_\mathrm{a}$ of the site
  is the most efficient choice, and a per-site estimate from the equilibration is worth passing in;
  any value is exact. Keep the values fixed during production.

```python
prescreen = InherentPKaPrescreen(leniency_kT=1.0, inherent_pka={3: 6.2, 10: {"HD1": 6.0, "HE2": 6.8}})
```

The pre-screen never changes what is sampled; it changes how many switches are run, which
`sim.prescreen_rate` reports next to `sim.acceptance_rate` (the counts themselves are
`sim.titration.n_attempts`, `n_switches` and `n_accepted`); `sim.switch_acceptance_rate`, the
acceptance per switch actually run, is then the number that diagnoses the switch protocol. It
applies to single-site changes and proton transfers alike and to both engines, and it pays off where
the switch is expensive and the sites sit away from their p$K_\mathrm{a}$: in a sweep over a protein
at neutral pH it removes most of the switches at almost no loss of acceptance. The construction and
its exactness are set out in {doc}`../theory/ncmc-detailed-balance`.

## What the integrator contributes

The settings above shape the switch, and the integrator carries a few of its own. Its Langevin
parameters govern the structural MD between sweeps, and `vv_stepsize` (from
{func}`~protonica.integrator.createCpHMDIntegrator`) is the step used inside the switch. The Langevin
temperature also fixes the temperature that enters the acceptance criterion. Because there is no
separate runtime temperature setter, changing the temperature requires rebuilding the integrator and
the simulation.

One thing happens to the integrator on the way in. The switch itself runs inside the switching
propagator, which advances the charges and accumulates the work in its own program rather than from
Python, and that program has to be written for the protocol in force and for the sites of this system.
{class}`~protonica.cphsimulation.CpHSimulation` therefore rebuilds the integrator it is given, keeping
every setting, and the rebuilt one is what runs. Nothing needs to be passed for this, but the
integrator held by the caller is consequently not the integrator in use, so reach for it through
{attr}`sim.compoundIntegrator <protonica.cphsimulation.CpHSimulation.compoundIntegrator>`. A
`CompoundIntegrator` assembled by hand cannot be reproduced this way and is used exactly as given,
its switches driven from Python. The arrangement is described in {doc}`../theory/parameter-offsets`;
it costs nothing in accuracy and saves three force evaluations per segment, which is a few percent of
a switch at the default propagation length and up to 2.5 times for a very short one.

### Random number seeds

A run draws random numbers in three places, and each is seeded in its own way.

The dynamics draw theirs inside OpenMM. Set the seed on the structural integrator before the
simulation is built, as for any OpenMM run:

```python
integrator = createCpHMDIntegrator(langevin_temperature=298.15 * u.kelvin)
integrator.getIntegrator(0).setRandomNumberSeed(12345)
```

The simulation puts that seed on the switching propagator as well, and on an Andersen thermostat if
the `System` has one, because OpenMM does not seed them one by one. On the Reference platform they
draw from one generator, which the last of them to be initialized seeds, and the GPU platforms refuse
to create a Context from two different seeds. Two different seeds among them are refused for the same
reason. A barostat is in the same position on the Reference and CPU platforms: its box moves come
from a generator the integrators seed after it, so the integrators' seed decides them and a seed set
on the barostat has no effect.

The starting velocities are drawn when the script asks for them, from a fresh seed unless it gives
one: `sim.context.setVelocitiesToTemperature(temperature, 12345)`.

The Monte Carlo side, that is which state each site proposes, in which order, and the accept or
reject decisions, draws from Python's `random` module, so `random.seed(n)` before the run fixes it.
OpenMM's `Modeller` draws from the same module when it places hydrogens and ions, so a `random.seed(n)`
before the structure is built fixes that too. The exchange decisions of a replica-exchange run have
their own seed (see {doc}`replica-exchange`).

One seed gives one sequence of random numbers, wherever it is used. Replicas that all set the same
seed are driven by the same noise, and so is a run continued from a saved state under the seed of the
job before it. Give every replica, and every such continuation, a seed of its own (the seed plus the
replica's rank, say). A checkpoint is different: it holds the state of OpenMM's random number
generator, so a run continued from a checkpoint draws the numbers the uninterrupted run would have
drawn, whatever seed is set.

One thing a seed does not reach: the velocities redrawn after a rejected move under
`rejection_velocities="reinitialize"`, which OpenMM draws from fresh entropy each time. And a seed
fixes the random numbers, not the arithmetic: a trajectory repeats bit for bit on the Reference
platform, or on the CPU platform with one thread, and only statistically elsewhere (see
{doc}`../theory/finite-precision`). On the Reference platform it also has to be the only simulation
in the process: every Context created there seeds the one generator all of them draw from.

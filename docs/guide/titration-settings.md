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

The acceptance criterion combines the solution pH, each residue's experimental model-compound pKa, and a
calibrated reference free energy $\Delta G_\text{ref}$ (see {doc}`../theory/acceptance-criterion`). Two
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
non-water atom fixed so that only the solvent responds, which is the strict protocol assumed by the
calibration. Setting it to `"titratable"` freezes only the residues that host a titrating site and lets
the bulk protein, the ions, and the water all relax. This is the smallest freeze that still keeps the
proposal's detailed balance valid. Letting the whole system relax is not offered, because it would break
that balance. The choice affects the switch alone, since ordinary structural MD always moves every atom.

## The switch and the acceptance rate

The nonequilibrium switch carries a site between protonation states along a linear charge path, divided
into a number of perturbation steps, each followed by a stretch of MD propagation so that the
surroundings relax as the charges change. The two counts are set on the simulation:

```python
sim = CpHSimulation(topology, system, integrator, sites,
                    perturbation_steps=400, propagation_steps=50)
```

`perturbation_steps` is the number of perturbation steps along the charge path, 400 by default, and
`propagation_steps` is the number of MD steps taken after each of them, 50 by default. For full control,
or to change the perturbation itself, a configured {class}`~protonica.ncmc.NCMCDriver` can be passed
instead of the two shortcuts, and the two forms are mutually exclusive:

```python
from protonica.ncmc import NCMCDriver, PropagationKernel

sim = CpHSimulation(topology, system, integrator, sites,
                    ncmc_driver=NCMCDriver(n_segments=400,
                                           propagation_kernel=PropagationKernel(steps_per_segment=50)))
```

A longer switch, whether through more perturbation steps or more propagation after each, changes the
charges more gradually and dissipates less work, which raises the acceptance rate at a proportional
increase in cost. A shorter switch is cheaper but accepts less often, and `propagation_steps=0` gives an
instantaneous switch with no relaxation.

The integrator is separate. Its Langevin parameters govern the structural MD between sweeps, and
`vv_stepsize` (from {func}`~protonica.integrator.createCpHMDIntegrator`) is the step used inside the
switch. The Langevin temperature also fixes the temperature that enters the acceptance criterion.
Because there is no separate runtime temperature setter, changing the temperature requires rebuilding
the integrator and the simulation.

The health of a run is read from {attr}`~protonica.cphsimulation.CpHSimulation.acceptance_rate`, and it
is the first diagnostic to consult. A low rate usually means the switch dissipates too much work for the
compute spent, and lengthening the switch is the lever to raise it. A rate that remains low even for a
generous switch is more often a sign that the reference energy is incorrect for the force field in use,
which is a calibration question (see {doc}`calibration`). When a rejected move restores the previous
state, `rejection_velocities` decides what happens to the velocities. The default, `"reverse"`, flips
the momenta, whereas `"reinitialize"` redraws them from the Maxwell-Boltzmann distribution.

# Testing the switch

A change of a protonation state is a nonequilibrium switch, and the work of this switch decides whether the
change is accepted ({doc}`../theory/ncmc-switching`). The acceptance criterion assumes that each switch starts
from equilibrium and that it is reversible. If one of these assumptions is not true, the populations of a run
are wrong, and nothing in the run shows it.

The default switch was tested in this way for the residues of amber10 in TIP3P water. Repeat the test if you
change something that it depends on:

- You use an engine or an integrator with other settings.
- You use a force field of your own.
- Your site is next to something that follows the charge more slowly than water does. This can be a metal ion or
  a side chain that has to turn.

## Crooks' theorem

Run the switch from the protonated to the deprotonated state and back, each time from the equilibrium of the
state in which it starts. The work values $W$ of the two directions are then related by

$$
RT \ln \frac{P_\mathrm{f}(W)}{P_\mathrm{r}(-W)} \;=\; W - \Delta G ,
$$

so the left side, plotted against the work, is a line of slope 1. It crosses zero at the free energy difference
between the two states. {func}`~protonica.calibration.crooksTest` makes this test for two states of a site:

```python
from openmm.app import PDBFile
from openmm.unit import bar
from protonica import DATA_DIR, CpHForceField
from protonica.calibration import (buildSolvatedModelCompound, channelEdges,
                                   crooksTest)

simulation = buildSolvatedModelCompound(
    PDBFile(str(DATA_DIR / "pdbs" / "ACE-CYS-NME.pdb")),
    CpHForceField("amber10-constph.xml", "tip3p.xml"),
    pressure=1.0*bar, equilibrationSteps=50000)      # relax the box first
edges, side = channelEdges(simulation.titrationSites[0], "default")
protonated, deprotonated = edges[0]
works = crooksTest(simulation, protonated, deprotonated)
works.printReport()
works.plot("crooks.png")
```

You can use any simulation with an NCMC engine, including that of a protein. Its box must have relaxed at
constant pressure. Otherwise the free energy belongs to a different density than that of the table. The test
makes no moves, so the pH and the reference energies do not matter.

At the end, the simulation is restored to the state that it had before. A second call would therefore start from
the same configuration. To get more switches, use more chains (`chains=`), or run some dynamics between two
calls.

The test takes 22 ns of dynamics, which is 20 minutes on a GH200 for a model compound. The following report is
for a system whose free energy is known exactly. It is a charge that changes in a harmonic well next to a fixed
charge ($-120.94$ kJ/mol):

```text
━━━ Crooks' theorem, 1600 forward and 1600 reverse switches ━━━
  slope                   1.03 ± 0.03   1, as expected
  free energy          -120.92 ± 0.12 kJ/mol
  dissipated              8.15 forward, 10.77 reverse (kJ/mol)
  accepted                17.0 ± 0.5 % where both states are equally likely
```

```{figure} ../_static/crooks-example.png
:alt: Two histograms of work values that cross at the free energy, and points that lie on a line of slope 1
:width: 100%

The work values of both directions, compared with the theorem. The line has a slope of 1. It is not fitted, so the points have to lie on it.
```

**The slope** has to be 1 within its error. The report says so, and it takes into account that an error from a
few chains is itself uncertain (`works.obeyed`). The slope is calculated with a logistic regression of the
direction on the work, and not with a line through the points of the figure. A fit to histograms gives 0.7 to
0.9 even if the work values obey the theorem.

**The free energy** has to agree with the result of {func}`~protonica.calibration.chargingFreeEnergyMBAR` for
the same two states. This function never runs a switch. For a channel with one pair of states, its result is the
reference energy of the table.

The next figure shows the same switch when it starts too early, one step after the charge was changed. The free
energy is wrong by 15 kJ/mol, and its error does not show this. The slope does:

```{figure} ../_static/crooks-too-early.png
:alt: The same picture with points on a line that is much flatter than slope 1
:width: 100%

Switches that do not start from equilibrium.
```

If the slope is not 1, first raise `equilibrationSteps`. If the slope then returns to 1, something in your
system needs this long to follow the charge. The switch itself is right, but a run has to be long compared with
this time. If the slope stays wrong, the switch itself is probably not reversible. The reason can be a
propagator of your own, or constraints that are solved too loosely.

A slope of 1 is necessary, but it is not sufficient. Each switch of the test is taken back, so the test cannot
show what a run does after it has accepted a switch. If you use a propagator of your own, also check that a
switch that runs backwards leads back to its starting point ({doc}`../theory/ncmc-detailed-balance`).

The error is calculated from the scatter between chains. By default there are 16 chains in each direction.
They follow one another in one trajectory, and each of them starts with 0.1 ns of equilibration. The error
therefore does not include slower motions, such as a side chain that turns once in some nanoseconds or a metal
ion that changes its shell. If your system has such motions, run the test in several jobs that start from
different structures. Each job writes its work values with `works.save("crooks_1.npz")`.
`CrooksTest.load("crooks_*.npz")` then combines them and treats each job as one chain.

## How long a switch should be

A longer switch dissipates less work and is accepted more often, but it costs more.
{func}`~protonica.calibration.scanSwitch` compares engines by the number of moves that they accept for the same
amount of computed dynamics. Every engine starts from the same configurations, so only the switch is different:

```python
from protonica.calibration import scanSwitch

engines = {f"{0.8 * steps:g} ps": NCMCEngine(propagationSteps=steps)
           for steps in (12, 24, 50, 100)}

def make(engine):
    system = forcefield.createSystem(modeller.topology, nonbondedMethod=PME,
                                     constraints=HBonds)
    system.addForce(MonteCarloBarostat(1*bar, 298.15*kelvin))
    integrator = LangevinMiddleIntegrator(298.15*kelvin, 1/picosecond, 2*femtosecond)
    simulation = CpHSimulation(modeller.topology, system, integrator,
                               modeller.getTitrationSites(), engine=engine)
    simulation.context.setPeriodicBoxVectors(*box)    # from a run with a relaxed box
    simulation.context.setPositions(positions)
    return simulation

scan = scanSwitch(make, engines, protonated, deprotonated)
```

The length of a switch is set by `propagationSteps`. The default of 400 `perturbationSteps` is not changed (see
[the switch and the acceptance rate](titration-settings.md#the-switch-and-the-acceptance-rate)).

The function prints a line for each engine and returns a {class}`~protonica.calibration.CrooksTest` for each.
For the charge in the well, with lengths that suit a small system, the output is:

```text
  switch       length   dissipated (kJ/mol)      accepted  per ns          slope
  10 steps    0.02 ps         8.21,  11.46      18 ± 1 %   824.4    1.06 ± 0.08
  40 steps    0.08 ps         6.15,   8.44      25 ± 2 %   896.2    0.88 ± 0.10
  160 steps   0.32 ps         0.27,   0.32      80 ± 1 %  1547.2    0.83 ± 0.15
```

The column `per ns` shows how many changes of state a run accepts in a nanosecond of computed dynamics, at the
pH at which both states are equally likely. The switch with the highest number is the best choice.

This number applies to runs with the simulations that `make` returns. It depends on their number of steps
between two sweeps (`titrationInterval`) and on their number of sites, because the sites share these steps. If
there is more dynamics between two switches, the switch itself may also be longer. If your run has other values,
pass them: `scanSwitch(..., titrationInterval=1000, numSites=18)`.

If a switch dissipates almost nothing, all of its work values are similar and say little about the slope. In
this case, look at the error of the slope. If the time step is too long, a switch can become unstable. Both
functions count such a switch as rejected and report how many there were. A real run ends at the first of them.

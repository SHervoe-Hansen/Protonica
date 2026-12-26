# Testing the switch

A change of a protonation state is a nonequilibrium switch, and the work that it took decides whether it is accepted
({doc}`../theory/ncmc-switching`). The acceptance criterion takes two things for granted: that each switch starts from equilibrium, and that
it is reversible. If one of them is not so, the populations of a run are wrong, and nothing in the run says so.

The default switch has been put to this test with the residues of amber10 in TIP3P water. Do it yourself when you change what it rests on: an engine or an integrator with
other settings, a force field of your own, or a site beside something that follows the charge more slowly than water does, such as a
metal ion or a side chain that has to turn.

## Crooks' theorem

Run the switch from the protonated to the deprotonated state and back, each time from the equilibrium of the state that it starts in. The works $W$ of
the two directions are then related at every value,

$$
RT \ln \frac{P_\mathrm{f}(W)}{P_\mathrm{r}(-W)} \;=\; W - \Delta G ,
$$

so the left side against the work is a line of slope 1 that crosses zero at the free energy between the two states. {func}`~protonica.calibration.crooksTest`
does this for two states of a site:

```python
from openmm.app import PDBFile
from openmm.unit import bar
from protonica import DATA_DIR, CpHForceField
from protonica.calibration import (buildSolvatedModelCompound, channelEdges,
                                   crooksTest)

simulation = buildSolvatedModelCompound(
    PDBFile(str(DATA_DIR / "pdbs" / "ACE-CYS-NME.pdb")),
    CpHForceField("amber10-constph.xml", "tip3p.xml"),
    pressure=1.0*bar, equilibrationSteps=50000)      # a box that has relaxed
edges, side = channelEdges(simulation.titrationSites[0], "default")
protonated, deprotonated = edges[0]
works = crooksTest(simulation, protonated, deprotonated)
works.printReport()
works.plot("crooks.png")
```

Any simulation with an NCMC engine will do, that of a protein as well. Its box has to have relaxed at constant pressure, or the free energy is that of another
density than the table's. It is put back as it was at the end. No move is made, so the pH and the reference energies do not matter. The test is 20 ns of dynamics, half
an hour on a GH200 for a compound. This is what comes out for a system whose free
energy is known exactly, a charge that changes in a harmonic well beside a fixed one ($-120.94$ kJ/mol):

```text
━━━ Crooks' theorem, 1600 switches forward and 1600 back ━━━
  slope                   1.03 ± 0.03   1, as it has to be
  free energy          -120.92 ± 0.12 kJ/mol
  dissipated              8.15 forward, 10.77 back (kJ/mol)
  accepted                17.0 ± 0.5 % where both states are equally likely
```

```{figure} ../_static/crooks-example.png
:alt: Two histograms of works that cross at the free energy, and points that lie on a line of slope 1
:width: 100%

The works of both directions, and what the theorem demands of them. The line has slope 1 and is not fitted: the points have to lie on it.
```

**The slope** has to be 1 within its error. It comes from a logistic regression of the direction on the work, and not from a line through the
points of the figure: a fit to histograms gives 0.7 to 0.9 for works that obey the theorem. **The free energy** has to be the one that
{func}`~protonica.calibration.chargingFreeEnergyMBAR` finds for the same two states, which never runs a switch. For a channel with one pair of states it is
the reference energy of the table.

Here is the same switch begun too early, one step after the charge was changed. The free energy is wrong by 15 kJ/mol, and its error does not
show it. The slope does:

```{figure} ../_static/crooks-too-early.png
:alt: The same picture with points on a line that is much flatter than slope 1
:width: 100%

Switches that do not start from equilibrium.
```

If the slope is off, raise `equilibrationSteps` first. A slope that comes back to 1 says that something needs that long to follow the
charge: the switch is right, and a run has to be long against that time. A slope that stays off points to the switch itself, one that is not
reversible: a propagator of your own, or constraints that are solved too loosely.

A slope of 1 is necessary and not sufficient. Each switch of the test is taken back, so it says nothing of what a run does with a switch that it accepts. For a
propagator of your own, check as well that a switch run backwards leads back to where it began ({doc}`../theory/ncmc-detailed-balance`).

The error comes from the scatter between chains, eight in each direction unless you say otherwise. They follow one another in one trajectory, each after 0.1 ns of
equilibration, so the error knows nothing of slower motions: of a side chain that turns once in some nanoseconds, or a metal ion that changes its shell. For these
run the test in several jobs that begin from different structures. Each writes its works with `works.save("crooks_1.npz")`, and
`CrooksTest.load("crooks_*.npz")` puts them together and takes each job for one chain.

## How long a switch should be

A longer switch dissipates less and is accepted more often, and it costs more. {func}`~protonica.calibration.scanSwitch` compares engines by what
counts, the accepted moves for the dynamics that they cost. Every engine starts from the same configurations, so the engines differ by the switch alone:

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
    simulation.context.setPeriodicBoxVectors(*box)    # of a run whose box has relaxed
    simulation.context.setPositions(positions)
    return simulation

scan = scanSwitch(make, engines, protonated, deprotonated)
```

(The length of a switch is set by `propagationSteps`. The 400 `perturbationSteps` of the default stay, see
[the switch and the acceptance rate](titration-settings.md#the-switch-and-the-acceptance-rate).)

It prints a line for each engine and returns a {class}`~protonica.calibration.CrooksTest` for each. For the charge in the well, with the lengths of a small
system:

```text
  switch       length   dissipated (kJ/mol)      accepted  per ns          slope
  10 steps    0.02 ps         8.21,  11.46      18 ± 1 %   824.4    1.06 ± 0.08
  40 steps    0.08 ps         6.15,   8.44      25 ± 2 %   896.2    0.88 ± 0.10
  160 steps   0.32 ps         0.27,   0.32      80 ± 1 %  1547.2    0.83 ± 0.15
```

`per ns` is the number of changes of state that a run accepts in a nanosecond of computed dynamics, at the pH where both states are equally likely. The switch with the
highest number is worth most. The number is that of a run of the simulations that `make` gives: with their steps between two sweeps (`titrationInterval`) and their number
of sites, which share these steps. The more dynamics there is between two switches anyway, the longer a switch may be. For a run of another kind, say so:
`scanSwitch(..., titrationInterval=1000, numSites=18)`.

A switch that dissipates almost nothing has works that are all
alike, and they say little of its slope: look at the error. A switch with too long a time step can come apart. It counts as refused, and both functions
say how many did; a run ends at the first of them.

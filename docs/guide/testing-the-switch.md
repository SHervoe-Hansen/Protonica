# Testing the switch

A change of a protonation state is a nonequilibrium switch, and the work of this switch decides whether the
change is accepted ({doc}`../theory/ncmc-switching`). This is exact if the switch is time-reversible. A switch
that starts from the end point with reversed velocities then runs back on the same path. A fast switch can be
time-reversible too, although it dissipates work. If a switch is not time-reversible, the populations of a run
are wrong, and nothing in the run shows it.

The default switch was tested in the way that is described here ({ref}`the results <the-default-switch>`).
Repeat the test if you change something that it depends on:

- You use an engine, an integrator or constraints with other settings.
- You use a force field or a residue of your own.

Make this test with a model compound, even if you want to titrate a protein. The switch is the same, and the
slow motions of a protein would disturb the test.

## Crooks' theorem

Run the switch from the protonated to the deprotonated state and back, each time from the equilibrium of the
state in which it starts. The work values $W$ of the two directions are then related by

$$
RT \ln \frac{P_\mathrm{f}(W)}{P_\mathrm{r}(-W)} \;=\; W - \Delta G ,
$$

so the left side, plotted against the work, is a line of slope 1. It crosses zero at the free energy difference
between the two states. {func}`~protonica.calibration.crooksTest` makes this test for two states of a site:

```python
from math import radians
from openmm import CustomTorsionForce
from openmm.app import PDBFile
from openmm.unit import bar
from protonica import DATA_DIR, CpHForceField
from protonica.calibration import (buildSolvatedModelCompound, channelEdges,
                                   crooksTest)

simulation = buildSolvatedModelCompound(
    PDBFile(str(DATA_DIR / "pdbs" / "ACE-CYS-NME.pdb")),
    CpHForceField("amber10-constph.xml", "tip3p.xml"), pressure=1.0*bar)

# Hold the backbone and the side chain in a common conformation.
before, residue, after = [{atom.name: atom.index for atom in one.atoms()}
                          for one in list(simulation.topology.residues())[:3]]
hold = CustomTorsionForce("100*(1 - cos(theta - target))")    # in kJ/mol
hold.addPerTorsionParameter("target")
for atoms, target in (
        ((before["C"], residue["N"], residue["CA"], residue["C"]), -75),    # phi
        ((residue["N"], residue["CA"], residue["C"], after["N"]), 145),     # psi
        ((residue["N"], residue["CA"], residue["CB"], residue["SG"]), -65)):  # chi1
    hold.addTorsion(*atoms, [radians(target)])
simulation.system.addForce(hold)
simulation.context.reinitialize(preserveState=True)
simulation.step(50000)             # relax the box and the compound

edges, side = channelEdges(simulation.titrationSites[0], "default")
protonated, deprotonated = edges[0]
works = crooksTest(simulation, protonated, deprotonated)
works.printReport()
works.plot("crooks.png")
```

To test your own engine, pass it to `buildSolvatedModelCompound` with `engine=`, and use the time step and the
constraints of your run (`timestep=`, `constraints=`). For another residue, change the name of the structure and
the angles of the side chain. An aspartate, for example, has the angles N-CA-CB-CG and CA-CB-CG-OD1. The values
that we used for all residues are in the {ref}`last section <the-default-switch>`.

The box must have relaxed at constant pressure. Otherwise the free energy belongs to a different density than
that of the table. The test makes no moves, so the pH and the reference energies do not matter.

At the end, the simulation is restored to the state that it had before. A second call would therefore start from
the same configuration. To get more switches, use more chains (`chains=`), or run some dynamics between two
calls.

The test takes 22 ns of dynamics, which is 20 minutes on a GH200 for a model compound. The following report is
for a system whose free energy is known exactly. It is a charge that changes in a harmonic well next to a fixed
charge ($-120.94$ kJ/mol):

```text
━━━ Crooks' theorem, 1600 forward and 1600 reverse switches ━━━
  slope                   1.03 ± 0.03   1 within its error
  free energy          -120.92 ± 0.12 kJ/mol
  dissipated              8.15 forward, 10.77 reverse (kJ/mol)
  accepted                17.0 ± 0.5 % where both states are equally likely
```

```{figure} ../_static/crooks-example.png
:alt: Two histograms of work values that cross at the free energy, and points that lie on a line of slope 1
:width: 100%

The work values of both directions, compared with the theorem. The line has a slope of 1. It is not fitted, so the points have to lie on it.
```

**The slope** has to be 1 within its error. It is calculated with a logistic regression of the direction on the
work, and not with a line through the points of the figure. A fit to histograms gives 0.7 to 0.9 even if the
work values obey the theorem.

**The error** comes from the scatter between the chains. By default there are 16 chains in each direction, and
the error is about 0.1. The report says that the slope is not 1 if the difference is larger than can be expected
from so few chains (`works.obeyed`). The default settings find a switch with a slope of 0.6 in 95 % of all
tests, but one with a slope of 0.8 only in 20 %. With four times as many switches (`numSamples=48`), the second
number is 85 %.

**The free energy** has to agree with the result of {func}`~protonica.calibration.chargingFreeEnergyMBAR` for
the same simulation and the same two states. This function never runs a switch. In the example, the result
belongs to one conformation. Without the restraint, and for a channel with one pair of states, it is the
reference energy of the table.

A slope of 1 is necessary, but it is not sufficient. Each switch of the test is taken back, so the test cannot
show what a run does after it has accepted a switch. If you use a propagator of your own, also check that a
short switch of up to 0.5 ps leads back to its starting point when it runs backwards
({doc}`../theory/ncmc-detailed-balance`). A long switch does not lead back even if it is right, because the
rounding errors grow ({doc}`../theory/finite-precision`).

## If the slope is not 1

There are two possible reasons, and only one of them is a fault of the switch.

**The switches did not start from equilibrium.** The theorem needs this, but the acceptance of a move does not.
Each chain begins with 0.1 ns of dynamics after the state has changed. This is enough for the water, but not
always for the molecule. The free energy of the deprotonation depends on the conformation. For the capped
cysteine, it differs by 3 to 7 kJ/mol between the rotamers of the side chain and the regions of the backbone,
and each of them lasts for 0.1 ns or longer. If the two directions visit different conformations, the slope can
be far from 1. Without the restraint, nine runs with 100 to 250 switches in each direction gave slopes between
0.63 and 1.55. With the restraint, ten runs with 100 switches gave slopes between 0.83 and 1.27, and one common
slope for all ten is 1.07 ± 0.04.

If you do not know the slow motions of your compound, raise `equilibrationSteps`. A slope that then returns to 1
shows that something needs this long to follow the charge. The switch is right, but a run has to be long
compared with this time.

**The switch is not time-reversible.** The slope then stays wrong, however long the equilibration is. The reason
can be a propagator of your own, which must also preserve the volume of phase space, or constraints that are
solved too loosely.

The next figure shows an extreme example of the first case. The switch is the same as in the figure above, but
it starts one step after the charge was changed. The free energy is wrong by 15 kJ/mol, and its error does not
show this. The slope does:

```{figure} ../_static/crooks-too-early.png
:alt: The same picture with points on a line that is much flatter than slope 1
:width: 100%

Switches that do not start from equilibrium.
```

## Several jobs

The chains of one call follow one another in one trajectory, so their scatter does not include slower motions.
For a better error, run the test in several jobs with the same restraint. Each job writes its work values with
`works.save("crooks_1.npz")`. `CrooksTest.load("crooks_*.npz")` then combines them and treats each job as one
chain.

Combine only jobs that have the same conformation. The free energy depends on the conformation, so the slope of
the combined work values is too small, even if each job alone gives 1. For the cysteine, the runs in two
rotamers gave 1.11 ± 0.06 and 1.02 ± 0.07, but together they gave 0.57 ± 0.08.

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

(the-default-switch)=
## The default switch

The default switch of 40 ps passes the test for the six titratable residues of both force fields. Each residue
was capped and held at $\phi = -75°$, $\psi = 145°$ and in a common rotamer of its side chain (Lovell et al.,
*Proteins* **40**, 389, 2000). Each slope comes from at least 400 switches in each direction, in four or more
independent runs on a GH200:

| Residue | Side chain | amber10 in TIP3P | ff19SB in OPC |
|---|---|---|---|
| Aspartate | −65°, −15° | 1.01 ± 0.09 | 1.12 ± 0.08 |
| Cysteine | −65° | 1.11 ± 0.06 | 1.01 ± 0.05 |
| Glutamate | −65°, 180°, −10° | 1.07 ± 0.07 | 0.96 ± 0.06 |
| Histidine | −65°, −70° | 0.98 ± 0.08 | 0.89 ± 0.05 |
| Lysine | −65°, 180°, 180°, 180° | 1.01 ± 0.08 | 1.00 ± 0.07 |
| Tyrosine | −65°, −85° | 1.06 ± 0.09 | 0.99 ± 0.08 |

The angles of the side chain start with N-CA-CB-CG (N-CA-CB-SG for cysteine) and follow the chain. The last atom
is OD1 for aspartate, OE1 for glutamate, ND1 for histidine, NZ for lysine and CD1 for tyrosine. The histidine
loses the proton at NE2. The acids have one proton with four possible positions, and they lose it from the first
of them (state 1).

One common slope for all 50 runs is 1.02 ± 0.02. OPC water moves more slowly than TIP3P water, so the same
switch dissipates about twice as much work in ff19SB. Where both states are equally likely, 30 to 45 % of its
switches were accepted. In amber10, it was 48 to 60 %.

The residues of amber10 were also tested without the restraint, with 1600 switches of each residue in each
direction. The common slope is then 0.95 ± 0.03. It is slightly below 1, probably because of the slow
conformations. The free energies agree with those of the calibration to within 0.5 kJ/mol, which is less than
0.1 pKa units. The calibration never runs a switch, so this is an independent test of both.

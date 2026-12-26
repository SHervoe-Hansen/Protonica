# Quickstart

A constant-pH simulation of one amino acid in water. A Protonica script is an OpenMM script in which the force
field, the modeller and the simulation are Protonica's. This one is
`examples/model_compound_titration/titrate_model_compound.py`; it needs no other file and runs from any folder.

```{literalinclude} ../examples/model_compound_titration/titrate_model_compound.py
:language: python
:start-at: from openmm import *
```

The aspartate is simulated at its pKa, 4.0, where it holds its proton half of the time. The protonated
fraction that the script prints should come out near one half, with the scatter of a run this short.

Most of the work is in the attempts to change the state. Each is a switch of 40 ps of its own, in which the charges
change step by step while the residue and the water follow ({doc}`concepts`). The script makes about 360 of them in its 520 sweeps: at
the others the state that is drawn is the one that the aspartate has, and nothing is run. The nanosecond of dynamics
therefore takes nearly eight million steps in all. That is about twenty minutes on a fast GPU and some hours on a few CPU
cores. To see it run first, take a zero off the last two `run()` calls.

## A titration curve

A pKa takes the fractions at several pH values. The pH of a simulation can be changed at any time, and every record holds
the one it was made at, so one run can go through them all. Put this in the place of the end of the script, from the
reporter on:

```python
simulation.reporters.append(ProtonationReporter("titration.pro", 1000))
for pH in (2.0, 3.0, 4.0, 5.0, 6.0):
    simulation.pH = pH
    simulation.run(500_000)

curves = TitrationCurves.fromLogs("titration.pro")
curves.printTable()                     # the pKa and its error
curves.plot("titration.png")            # the curve; this one needs matplotlib
```

This takes nearly five times as long as the script above: an hour and a half on a fast GPU, and more than a day on a few
CPU cores. The first 40 % of the records at each pH are left out of the fractions, since the site has to settle at the
new pH first (`burnin=` of {meth}`~protonica.analysis.TitrationCurves.fromLogs` sets that part).

Let the pH go from two units below the pKa that you expect to two units above it, in steps of one unit or less. Beyond that
the curve is flat and tells nothing of the pKa. In a shell, `protonica analyze titration.pro` gives the same table
and, with `--out-prefix titration`, the same figure.

With a protein, every pH gets a run of its own and a log of its own, side by side on as many GPUs, and the analysis takes the
logs together: `protonica analyze "states_pH_*.pro"`, say.

## What is new in it

If you know OpenMM, you know most of this script; {doc}`guide/coming-from-openmm` goes through the differences
one by one.

`from protonica import *`
: brings the classes that a script is written with, as `from openmm.app import *` does. {doc}`api/protonica`
  lists them.

{class}`~protonica.cphforcefield.CpHForceField`
: is OpenMM's `ForceField` with the protonation states of the titratable residues. It finds its own files by
  name, as OpenMM finds `tip3p.xml` ({doc}`guide/force-fields`).

{class}`~protonica.modeller.CpHModeller`
: is OpenMM's `Modeller` with two methods more. `addTitratableHydrogens()` takes the place of `addHydrogens()`.
  `getTitrationSites()` returns the sites, after the last change to the structure.

{class}`~protonica.cphsimulation.CpHSimulation`
: is OpenMM's `Simulation`, given the sites and the pH. `step(n)` runs `n` steps of dynamics and never changes a
  protonation state. `run(n)` runs `n` steps as well, and makes a titration sweep every `titrationInterval` of
  them, in which each site gets one chance to change its state.

{class}`~protonica.reporters.ProtonationReporter`
: records the protonation states, as a trajectory reporter records the coordinates.

{class}`~protonica.analysis.TitrationCurves`
: turns the records back into protonated fractions and, from three pH values or more, into titration curves
  and pKa. In a shell, `protonica analyze states.pro` prints the fractions of this run.

```{important}
The reference free energies $\Delta G_\text{ref}$ ship calibrated for the amber10/TIP3P combination used here, at
298.15 K and 1 bar, so this run is quantitative as written. They ship for ff19SB in OPC water as well (see
{doc}`guide/force-fields`). For another force field or water model, calibrate
$\Delta G_\text{ref}$ for that combination first (see {doc}`guide/calibration`).
```

## A protein

With another structure the same script titrates a protein. Its last two lines print the first site alone;
`protonica analyze states.pro` prints them all. {doc}`guide/running-cphmd` explains the choices, and
the `examples/` folder has two complete scripts for lysozyme, one for a run at each pH
(`examples/anniversary_hewl/`) and one for {doc}`pH replica exchange <guide/replica-exchange>`
(`examples/protein_ph_remd/`). In the box of a protein the pKa come out too high by an amount that is known, and that the
analysis takes off (see {ref}`protein-box-offset`).

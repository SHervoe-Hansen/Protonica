# Quickstart

This page runs a constant-pH simulation of one amino acid in water. A Protonica script is an OpenMM script in
which the force field, the modeller and the simulation come from Protonica. The script below is
`examples/model_compound_titration/titrate_model_compound.py`. It needs no other file, and you can run it from
any folder.

```{literalinclude} ../examples/model_compound_titration/titrate_model_compound.py
:language: python
:start-at: from openmm import *
```

The aspartate is simulated at its pKa of 4.0, where it has its proton half of the time. The script prints the
protonated fraction, which should be close to one half. Expect some scatter, because the run is short.

Most of the computing time goes into the attempts to change the state. Each attempt is a separate switch of 40
ps, in which the charges change step by step while the residue and the water follow ({doc}`concepts`). The
script makes 520 sweeps and about 360 attempts. In the other sweeps, the state that is drawn is the one that the
aspartate already has, and nothing is run.

One nanosecond of dynamics therefore takes nearly eight million steps in total. This is about twenty minutes on
a fast GPU and some hours on a few CPU cores. If you first want to see that everything runs, remove a zero from
the number of steps in the last two `run()` calls. The script then takes about half an hour on a few CPU cores,
but its result says little.

## A titration curve

To calculate a pKa, you need the protonated fraction at several pH values. One run can go through all of them,
because you can change the pH of a simulation at any time, and every record contains the pH at which it was
made. Replace the end of the script, from the line with the reporter onward, with the following:

```python
simulation.reporters.append(ProtonationReporter("titration.pro", 1000))
for pH in (2.0, 3.0, 4.0, 5.0, 6.0):
    simulation.pH = pH
    simulation.run(500_000)

curves = TitrationCurves.fromLogs("titration.pro")
curves.printTable()                     # pKa and error
curves.plot("titration.png")            # titration curve, needs matplotlib
```

This takes nearly five times as long as the script above. That is an hour and a half on a fast GPU, and more
than a day on a few CPU cores. At each pH, the analysis leaves out the first 40 % of the records, because the
site first has to settle at the new pH. You can change this fraction with the argument `burnin=` of
{meth}`~protonica.analysis.TitrationCurves.fromLogs`.

Choose pH values from two units below the pKa that you expect to two units above it, in steps of one unit or
less. Beyond this range the curve is flat and contains no information about the pKa. In a shell,
`protonica analyze titration.pro` gives the same table. With `--out-prefix titration` it also draws the same
figure.

For a protein, make a separate run with a separate log at every pH, side by side on as many GPUs. The analysis
then reads all logs together, for example with `protonica analyze "states_pH_*.pro"`.

## What is new in the script

If you know OpenMM, you know most of this script. {doc}`guide/coming-from-openmm` goes through the differences
one by one.

`from protonica import *`
: This imports the classes that you need in a script, as `from openmm.app import *` does for OpenMM.
  {doc}`api/protonica` lists them.

{class}`~protonica.cphforcefield.CpHForceField`
: This is the `ForceField` of OpenMM with the protonation states of the titratable residues. It finds
  Protonica's files by their names, as OpenMM finds `tip3p.xml` ({doc}`guide/force-fields`).

{class}`~protonica.modeller.CpHModeller`
: This is the `Modeller` of OpenMM with two more methods. `addTitratableHydrogens()` replaces `addHydrogens()`.
  `getTitrationSites()` returns the sites, and you call it after the last change to the structure.

{class}`~protonica.cphsimulation.CpHSimulation`
: This is the `Simulation` of OpenMM with the sites and the pH as additional arguments. `step(n)` runs `n` steps
  of dynamics and never changes a protonation state. `run(n)` also runs `n` steps, but makes a titration sweep
  every `titrationInterval` steps. In a sweep, each site gets one chance to change its state.

{class}`~protonica.reporters.ProtonationReporter`
: This reporter records the protonation states, as a trajectory reporter records the coordinates.

{class}`~protonica.analysis.TitrationCurves`
: This class turns the records into protonated fractions. With three or more pH values, it also gives titration
  curves and pKa values. In a shell, `protonica analyze states.pro` prints the fractions of this run.

```{important}
The reference free energies $\Delta G_\text{ref}$ that come with Protonica are calibrated for amber10 in TIP3P
water at 298.15 K and 1 bar. These are the conditions of this script, so its result is quantitative. A set for
ff19SB in OPC water is included as well (see {doc}`guide/force-fields`). For another force field or water model,
calibrate $\Delta G_\text{ref}$ for that combination first (see {doc}`guide/calibration`).
```

## A protein

With another structure, the same script titrates a protein. Its last two lines print only the first site, but
`protonica analyze states.pro` prints all of them. {doc}`guide/running-cphmd` explains the choices that you have
to make.

The `examples/` folder has two complete scripts for lysozyme. One makes a separate run at each pH
(`examples/anniversary_hewl/`), and the other uses {doc}`pH replica exchange <guide/replica-exchange>`
(`examples/protein_ph_remd/`). In the box of a protein, the pKa values are too high by a known amount, and the
analysis corrects them for it (see {ref}`protein-box-offset`).

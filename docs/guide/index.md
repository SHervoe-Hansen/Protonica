# User guide

The pages of this guide explain the main tasks. Read the {doc}`../quickstart` first, because it shows a complete
script.

- {doc}`coming-from-openmm` lists what is different from an OpenMM script.
- {doc}`running-cphmd` shows how to build your own system, how to run it, and how to read the results.
- {doc}`replica-exchange` shows how to couple runs at neighboring pH values by swapping their pH, and how to
  sort the trajectories into one for each pH.
- {doc}`titration-settings` describes the settings of the titration. These are the reference energies, the pKa
  values, the set of moves, and the nonequilibrium switch.
- {doc}`protonation-states` explains what the state indices mean, and how to read or preset them.
- {doc}`force-fields` helps you to choose a force field and a water model.
- {doc}`own-force-field` explains how to declare the protonation states in another force field.
- {doc}`calibration` shows how to fit $\Delta G_\text{ref}$ to a force field and a water model. You need this
  for quantitative pKa values.
- {doc}`testing-the-switch` shows how to test the nonequilibrium switch and how to find out how long it should
  be.
- {doc}`net-charge` explains how the change of the net charge is handled with Ewald summation, and which offset
  it gives to the pKa values of a protein.
- {doc}`hybrid-solvent` describes the hybrid scheme of Amber, which is the alternative to the nonequilibrium
  switch. It decides each move with Generalized Born energies and applies it at once. This is a legacy engine.
- {doc}`anniversary` presents the systems that are simulated each year on the birthday of the project. The first
  one is the titration of HEWL.

```{toctree}
:hidden:
:maxdepth: 1

coming-from-openmm
running-cphmd
replica-exchange
titration-settings
protonation-states
force-fields
own-force-field
calibration
testing-the-switch
net-charge
hybrid-solvent
anniversary
```

# User guide

The following pages walk through the main workflows. Read the {doc}`../quickstart` first for a complete
script.

{doc}`coming-from-openmm` lists what is different from an OpenMM script. {doc}`running-cphmd` takes a system of your
own through the build, the run, and reading the sampled results back. {doc}`replica-exchange` couples runs at
neighboring pH by swapping their pH, and sorts the trajectories it writes into one for each pH.
{doc}`titration-settings` covers what shapes the titration, namely the reference energies, the pKa values, the set
of moves, and the nonequilibrium switch. {doc}`protonation-states` explains what the state indices mean and how to
read or preset them. {doc}`force-fields` says which force field and water to take, and
{doc}`own-force-field` how the protonation states are declared in another one. {doc}`calibration` fits $\Delta G_\text{ref}$ to a
force field and water model, which is the prerequisite for quantitative pKa, and {doc}`testing-the-switch` puts the
nonequilibrium switch to the test and finds how long it should be. {doc}`net-charge` covers how the
net-charge change from (de)protonation is handled under Ewald, and the offset that it gives the pKa of a protein.
{doc}`hybrid-solvent` describes the alternative to
the nonequilibrium switch, Amber's hybrid scheme, which decides each move in Generalized Born and applies it
instantaneously; it is a legacy engine. {doc}`anniversary` presents the systems put through the code
each year on the project's birthday, of which year one is the HEWL titration.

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

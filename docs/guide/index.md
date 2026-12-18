# User guide

The following pages walk through the main workflows. Read the {doc}`../quickstart` first for the minimal
loop.

{doc}`running-cphmd` takes a system of your own, whether a model compound or a full protein, through
the build, the run, and reading the sampled results back. {doc}`titration-settings` covers what shapes
the titration, namely the reference scheme and reference energies, the pKa values, the set of moves,
and the nonequilibrium switch. {doc}`force-fields` explains how the protonation states are declared
next to any force field, with Amber ff19SB as the worked example. {doc}`hybrid-solvent` describes the alternative to the nonequilibrium switch, Amber's
hybrid scheme, which decides each move in Generalized Born and applies it instantaneously.
{doc}`replica-exchange` couples runs at neighbouring pH by swapping their pH, and sorts the
trajectories it writes into one for each pH.
{doc}`protonation-states` explains what the state indices mean and how to read or preset them.
{doc}`calibration` fits $\Delta G_\text{ref}$ to a force field and water model,
which is the prerequisite for quantitative pKa. {doc}`net-charge` covers how the net-charge change from
(de)protonation is handled under Ewald. {doc}`anniversary` presents the systems put through the code
each year on the project's birthday, of which year one is the HEWL titration.

```{toctree}
:hidden:
:maxdepth: 1

running-cphmd
titration-settings
force-fields
hybrid-solvent
replica-exchange
protonation-states
calibration
net-charge
anniversary
```

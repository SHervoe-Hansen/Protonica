# User guide

The following pages walk through the main workflows. Read the {doc}`../quickstart` first for the minimal
loop.

{doc}`running-cphmd` builds and runs constant-pH MD on your own system, whether a model compound or a
full protein, and reads the sampled results back. {doc}`titration-settings` covers the settings that
shape the titration, namely the reference scheme and reference energies, the pKa values, the set of
moves, and the nonequilibrium switch. {doc}`protonation-states` explains what the state indices mean and
how to read or preset them. {doc}`calibration` calibrates the reference free energies
$\Delta G_\text{ref}$ for a force field and water model, which is the prerequisite for quantitative pKa.
{doc}`net-charge` covers how the net-charge change from (de)protonation is handled under Ewald.
{doc}`anniversary` presents the annual anniversary systems, of which year one is the HEWL titration.

```{toctree}
:hidden:
:maxdepth: 1

running-cphmd
titration-settings
protonation-states
calibration
net-charge
anniversary
```

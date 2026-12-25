# Net-charge treatment

```{important}
This page states the current default and the direction of development. The alternative scheme below is
not yet implemented, and both will be documented more fully in a later release.
```

Removing or adding a proton changes the net charge of the simulation box, and under particle-mesh Ewald
that change must be accounted for. Protonica currently relies on the uniform Ewald neutralizing
background. The net charge is left in place and the Ewald sum supplies a compensating uniform
background, with no explicit ion added. This is the `charge_accumulation` scheme, and it is the
calibrated default (see {doc}`calibration` and {doc}`titration-settings`).

The net charge that the box has when the run starts is set when it is built. With `neutralize=True`
(OpenMM's default) {meth}`~protonica.modeller.CpHModeller.addSolvent` adds the ions that make it zero, and
it counts each titration site in the protonation state that it starts in: that of the pH the structure was
prepared for (`pH=` of {meth}`~protonica.modeller.CpHModeller.addTitratableHydrogens`, see
{doc}`protonation-states`), or the first state of its list without one. Lysozyme is given eighteen chloride
ions at pH 2, where its nine side-chain carboxylates start protonated, and nine without a `pH=`. With
`neutralize=False` no such ions are added, and the background takes up the whole charge.

A co-ion neutralization scheme, which keeps the box neutral with an explicit potassium ion that
co-titrates as the proton is added or removed, is planned for a future version. Each approach has its
own advantages and disadvantages, and both will be implemented and documented more fully in an upcoming
release of Protonica.

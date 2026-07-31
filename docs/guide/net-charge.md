# Net-charge treatment

```{important}
This page states the current default and the direction of development. The alternative
scheme below is not yet implemented, and both will be documented more fully in a later release.
```

Removing or adding a proton changes the net charge of the simulation box, and under particle-mesh Ewald
that change has to be accounted for. Protonica currently relies on the uniform Ewald neutralizing
background: the net charge is left in place and the Ewald sum supplies a compensating uniform
background, with no explicit ion added. This is the `charge_accumulation` scheme, and it is the
calibrated default (see {doc}`calibration` and {doc}`titration-settings`).

A co-ion neutralization scheme, which keeps the box neutral with an explicit potassium ion that
co-titrates as the proton is added or removed, is planned for a future version. Each approach has its
own advantages and disadvantages, and both will be implemented and documented more fully in an upcoming
release of Protonica.

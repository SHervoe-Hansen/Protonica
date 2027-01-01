# Theory

These pages derive the method behind Protonica. They explain how a change of the protonation state is proposed,
switched, and accepted or rejected, and how the reference free energies are calibrated.

- The {doc}`semi-grand ensemble <semi-grand-ensemble>` is the distribution that constant-pH molecular dynamics
  samples.
- The {doc}`acceptance criterion <acceptance-criterion>` is the test that keeps this sampling exact.
- {doc}`NCMC switching <ncmc-switching>` replaces the instantaneous titration with a nonequilibrium switch. A
  separate page gives the full {doc}`detailed-balance argument <ncmc-detailed-balance>` for the deterministic
  switch that Protonica uses.
- {doc}`Parameter offsets <parameter-offsets>` are the mechanism that delivers the switching parameter to the
  engine. The page also explains why this delivery is exact.
- {doc}`Finite precision <finite-precision>` describes how floating-point arithmetic and the chaotic nature of
  molecular dynamics affect the idealized argument.
- {doc}`Move selection <move-selection>` explains which changes are proposed.
- The {doc}`reference free energies <dgref-calibration>` are needed for the acceptance criterion. This page
  explains how they are obtained.
- {doc}`The ff19SB parameters <ff19sb-parameters>` describes where the charges and the other terms of the
  constant-pH ff19SB come from.

```{toctree}
:maxdepth: 1

semi-grand-ensemble
acceptance-criterion
ncmc-switching
parameter-offsets
finite-precision
move-selection
dgref-calibration
ff19sb-parameters
```

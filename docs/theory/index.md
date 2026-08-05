# Theory

The method behind Protonica: how a protonation-state change is proposed, switched, and accepted, and how
the reference free energies are calibrated.

{doc}`semi-grand-ensemble` sets up the ensemble that constant-pH molecular dynamics samples, and
{doc}`acceptance-criterion` derives the test that keeps the sampling exact. {doc}`ncmc-switching`
replaces the instantaneous titration with a nonequilibrium switch, and the full detailed-balance
argument is given in {doc}`ncmc-detailed-balance`. The two pages that follow concern how that switch is
realized in practice. {doc}`parameter-offsets` describes the mechanism that delivers the switching
parameter to the engine and why the delivery is exact, whereas {doc}`finite-precision` examines what
floating-point arithmetic and the chaotic nature of molecular dynamics do to the idealized argument.
{doc}`move-selection` covers which changes are proposed, and {doc}`dgref-calibration` the reference free
energies the criterion requires.

```{toctree}
:maxdepth: 1

semi-grand-ensemble
acceptance-criterion
ncmc-switching
parameter-offsets
finite-precision
move-selection
dgref-calibration
```

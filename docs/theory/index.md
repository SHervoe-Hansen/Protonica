# Theory

The method behind Protonica: how a protonation-state change is proposed, switched, and accepted, and how
the reference free energies are calibrated.

The {doc}`semi-grand ensemble <semi-grand-ensemble>` sets up the distribution that constant-pH
molecular dynamics samples, and the {doc}`acceptance criterion <acceptance-criterion>` derives the test
that keeps the sampling exact. {doc}`NCMC switching <ncmc-switching>` replaces the instantaneous
titration with a nonequilibrium switch, and the full {doc}`detailed-balance argument
<ncmc-detailed-balance>` is given for the deterministic switch used here. The two pages that follow
concern how that switch is realized in practice. {doc}`Parameter offsets <parameter-offsets>` describes
the mechanism that delivers the switching parameter to the engine and why the delivery is exact,
whereas {doc}`finite precision <finite-precision>` examines what floating-point arithmetic and the
chaotic nature of molecular dynamics do to the idealized argument. {doc}`Move selection
<move-selection>` covers which changes are proposed, and {doc}`reference free energies
<dgref-calibration>` how the quantities the criterion requires are obtained. {doc}`The ff19SB parameters
<ff19sb-parameters>` says where the charges and terms of the constant-pH ff19SB come from.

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

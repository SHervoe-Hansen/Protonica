# Reference free energies

The chemical bias in the {doc}`acceptance criterion <acceptance-criterion>` requires one number per
titratable proton, namely the *reference free energy* $\Delta G_\text{ref}$ of (de)protonating the
*model compound* in bulk solvent. This page defines that quantity, sets out how it is estimated, how
several microstates are combined into one value when a residue's protons do not correspond one to one
with its experimental $\mathrm{p}K_a$, and how it is calibrated.

## Definition

$$
\Delta G_\text{ref} \;=\; G(\mathrm{A}^-) - G(\mathrm{AH})
\;=\; -k_\mathrm{B}T \,\ln \frac{Z_\text{ref}(\mathrm{A}^-)}{Z_\text{ref}(\mathrm{AH})},
$$

which is the free energy of the deprotonated state relative to the protonated state of the model
compound. It is a *relative* free energy referenced to the protonated form. The proton's standard
chemical potential is carried separately by the experimental $\mathrm{p}K_a$ term, which is exactly the
split the {doc}`acceptance criterion <acceptance-criterion>` makes when it eliminates
$\mu^\circ_{\mathrm{H}^+}$.

That page writes the same quantity $\Delta G^\text{ref}_{\mathrm{A}^-}$, naming the deprotonated form in
the subscript so that the direction stays visible where its sign enters an acceptance. The two notations
denote one number and are used interchangeably below, with the subscript retained wherever the direction
is at issue.

In this model every atom exists in every state, a proton that has left as a dummy without charge, so the
(de)protonation is a change of parameters. In amber10 only the charges change. In ff19SB a few atoms change their type
as well, and with it their Lennard-Jones and bonded parameters. A proton that gains or loses its Lennard-Jones well sits
inside that of the atom it is bonded to, so there is no softcore and no endpoint singularity.
$\Delta G_\text{ref}$ is the free energy of that change along the straight path the {doc}`NCMC switch
<ncmc-switching>` drives. As the charges make up nearly all of it, it is called the *charging* free energy below.

## The environmental correction and the acceptance criterion

The reference free energy is not used on its own. It enters the {doc}`acceptance criterion
<acceptance-criterion>` as one part of the free-energy change that drives a titration. Take a single
site being protonated, which is $\nu_i = +1$ in the notation of that page, the deprotonation direction
being the same expression with its sign reversed. That effective free energy separates into two
physically distinct contributions,

$$
\Delta G_\text{eff} =
\underbrace{k_\mathrm{B}T \ln 10\,(\mathrm{pH} - \mathrm{p}K_a^\text{ref})}_{\text{reference reaction}}
\;+\;
\underbrace{\Delta U + \Delta G^\text{ref}_{\mathrm{A}^-}}_{\text{environmental correction}} .
$$

The first term is what the (de)protonation would cost for the isolated model compound in bulk solvent,
fixed entirely by its experimental $\mathrm{p}K_a$. The second is the correction for the site sitting in
its real environment rather than in bulk. Here $\Delta G^\text{ref}_{\mathrm{A}^-}$ is the model
compound's bulk deprotonation free energy, the quantity this page calibrates, and $\Delta U$ is the
additional energy change the surroundings impose. Their sum is the environmental term the
{doc}`acceptance criterion <acceptance-criterion>` weights, and it is what a constant-pH simulation
reports as the shifted, in-environment $\mathrm{p}K_a$ of the site.

The reference energy therefore plays one specific role. It is the bulk baseline against which $\Delta U$
measures the environment, so that a known model-compound $\mathrm{p}K_a$ and a computed $\Delta U$
together fix the site's titration in place. Building the reference in this way also cancels the
standard-state proton chemical potential $\mu^\circ_{\mathrm{H}^+}$, which a classical force field
cannot evaluate. That cancellation is worked through in the {doc}`acceptance criterion
<acceptance-criterion>`.

## The charging free energy

The charging free energy is computed from equilibrium molecular dynamics at a set of $\lambda$ windows
and combined with a dependency-free multistate Bennett acceptance ratio (MBAR) estimator, requiring no
`pymbar` dependency. Each retained frame's reduced potential is recorded in every window rather than
only in its neighbors, and the estimate carries an autocorrelation-aware block-bootstrap uncertainty
together with the adjacent-window overlap. A hysteretic or under-converged window then appears as low
overlap and an honestly large error rather than as a deceptively tight pairwise value, and a sequential
BAR estimate on the same frames is returned as a cross-check.

Because a single proton carries charge, the $\lambda$ path changes the net charge of the box, and the
value therefore depends on how that net charge is treated under particle-mesh Ewald, and on the box: on the number of
water molecules per volume in it above all. The shipped calibration uses the uniform Ewald neutralizing background, in
boxes of 2.3 nm. {doc}`../guide/net-charge` describes the treatment, and the offset that it has in the box of a
protein.

## Combining microstates under one experimental pKa

Experiment supplies a single $\mathrm{p}K_a$ for each titratable group, but the force field usually
represents that one protonated form with several microstates, and there is no reason for their charging
free energies to be equal. The protonated carboxylate is the clearest case. The proton can sit on either
oxygen in a syn or anti orientation, giving four microstates that share the one deprotonated endpoint
and the one experimental $\mathrm{p}K_a$, yet each has its own $\Delta G_{\text{ref},i}$. Selecting a
single representative would bias the result whenever the rotamers differ in energy.

The number that belongs in the acceptance criterion is the free energy of the whole macrostate, and it
follows directly from the partition-function definition above. The macrostate is the union of its
microstates, so its protonated partition function is their sum,
$Z_\text{ref}(\mathrm{AH}) = \sum_i Z_\text{ref}(\mathrm{AH}_i)$, with every term referenced to the one
deprotonated state $Z_\text{ref}(\mathrm{A}^-)$. Writing each microstate through its own reference
energy, $Z_\text{ref}(\mathrm{AH}_i) = Z_\text{ref}(\mathrm{A}^-)\,e^{+\Delta G_{\text{ref},i}/k_\mathrm{B}T}$,
and substituting into the definition gives the macrostate reference energy as a log-sum-exp over the
microstates,

$$
\Delta G_\text{ref}^\text{phys}
= -k_\mathrm{B}T \ln \frac{Z_\text{ref}(\mathrm{A}^-)}{\sum_i Z_\text{ref}(\mathrm{AH}_i)}
= k_\mathrm{B}T \,\ln \sum_i e^{+\Delta G_{\text{ref},i}/k_\mathrm{B}T}.
$$

The exponent is positive rather than the textbook $-k_\mathrm{B}T\ln\sum_i e^{-G_i/k_\mathrm{B}T}$,
because the reference energy is defined in the deprotonation direction, with the protonated partition
function in the denominator. This log-sum-exp is the *physical* macrostate value: when the microstates
are equivalent it collapses to $\Delta G + k_\mathrm{B}T \ln N$, the $N$ interchangeable rotamers
stabilizing the protonated macrostate by the configurational entropy $-k_\mathrm{B}T \ln N$.

**The stored reference divides that degeneracy out.** {doc}`Move selection <move-selection>` keeps the
sampled macrostate populations degeneracy-free by construction — the proposal chooses a macrostate
uniformly and then a microstate uniformly *within* it, and the uncorrected within-target $1/g$ factor
is exactly what divides the representational degeneracy out of the acceptance. The reference paired
with that kernel must be degeneracy-free too, so Protonica stores the **Boltzmann average**
(log-mean-exp):

$$
\Delta G_\text{ref}^\text{macro}
= k_\mathrm{B}T \,\ln \frac{1}{N}\sum_i e^{+\Delta G_{\text{ref},i}/k_\mathrm{B}T}
= \Delta G_\text{ref}^\text{phys} - k_\mathrm{B}T \ln N .
$$

In the degenerate limit this returns $\Delta G$ exactly — one reference value per experimental
$\mathrm{p}K_a$, independent of how many microstates represent the form — and away from it the average
is dominated by the most stable protonated microstate (largest $\Delta G_{\text{ref},i}$). The syn and
anti rotamers need not, and do not, share a $\Delta G_{\text{ref},i}$; their Boltzmann weights carry
the real split, and only the OD1/OD2 mirror pairs are required to agree (the calibration's symmetry
QC).

```{warning}
The kernel and the combination are two halves of one contract, and each is only correct with the
other. Pairing the degeneracy-dividing kernel with the entropy-*including* sum removes the rotamer
entropy twice: every carboxylate then titrates $k_\mathrm{B}T\ln 4 = 3.44\ \mathrm{kJ/mol}$
($0.60\ \mathrm{p}K_a$) too acidic — measured at $23$–$27\sigma$ by the $\mathrm{pH}=\mathrm{p}K_a$
validation when exactly that mismatch shipped briefly in 2026-09 (histidine, whose tautomers are
distinct singleton macrostates, was unaffected — which is what localized it). When comparing the
stored value against an external macrostate-resolved measurement (MBAR over the lumped state, a
Crooks estimate of the macrostate edge, another code's reference), add $k_\mathrm{B}T \ln N$ back;
per-microstate comparisons need no offset.
```

## The calibration target

$\Delta G_\text{ref}$ is calibrated so that, at $\mathrm{pH} = \mathrm{p}K_a$, the model compound sits at
50% protonated. That choice makes $\Delta G_\text{ref}$ cancel the force field's own protonation free
energy, so the model compound obeys Henderson-Hasselbalch exactly. A refinement step (`refineRounds=`, of
which there is none by default) moves the estimate toward the fixed point,

$$
\Delta G_\text{ref}' \;=\; \Delta G_\text{ref} \;+\; k_\mathrm{B}T \,\ln\!\frac{f}{1-f},
$$

where $f$ is the observed protonated fraction at $\mathrm{pH} = \mathrm{p}K_a$. A residue with more than
one channel is calibrated one channel at a time, each at its own $\mathrm{p}K_a$, and $f$ is taken of the
samples in the channel's own two forms, HIP and HIE for `HD1` of a histidine: their ratio is one at the
$\mathrm{p}K_a$ of the channel whatever the populations of the other forms are.

Because $\Delta G_\text{ref}$ depends on the solvent model, it must be calibrated per force field and
water model. Protonica ships values calibrated for amber10/TIP3P and for ff19SB/OPC under the default
Ewald-background scheme. Any other force field or water model is calibrated in the same way.

```{note}
For the side chains the oxygen-swap check is an exact null and therefore the calibration's sharpest
self-test: the two microstates that differ only in which carboxyl oxygen carries the proton are related
by the residue's local symmetry, so their reference energies must agree. Both carboxylates of the
amber10/TIP3P set pass it with margin, each pair agreeing to better than 0.04 kJ/mol against a
Šidák-corrected 2.5 sigma threshold, as recorded in `metadata.calibration.microstate_symmetry_check`. In
the ff19SB/OPC set aspartate passes; glutamate's anti pair differs by 0.16 kJ/mol, just over the
threshold but within the realistic errors of the last paragraph. An earlier amber10/TIP3P release
carried a GL4 anti pair that missed the check by about 1.3 kJ/mol; recalibrating at constant pressure
removed it, and an independent Crooks measurement of the same edges agrees with the current values.

At a C terminus the two placements are close to mirror images but not exactly. OpenMM orders the atoms
of ff19SB's improper torsion on the carboxyl carbon by their place in the residue template, so it is
(CA, O, C, OXT) whichever oxygen carries the proton. That alone makes the acid with its proton on O more
stable by 0.1 to 0.3 kJ/mol (measured in vacuum), which is what the pairs of `CTERM` and `CTERM_GLY`
show (0.17 to 0.21 kJ/mol) and why the check flags them. The same term acts in the model compound and in
a protein, so it cancels from a $\mathrm{p}K_a$. The pairs of `CTERM_PRO` differ by 0.5 to 0.6 kJ/mol;
about 0.35 kJ/mol of that is not explained by the improper and is probably incomplete sampling. If the
values of one oxygen are right, it shifts the released value by 0.03 pKa units; the titration of the
compound at $\mathrm{pH} = \mathrm{p}K_a$ found it $-0.02 \pm 0.05$ off.

Read the quoted uncertainties generously. The bootstrap is autocorrelation-aware but the window energy
differences carry a slow *conformational* component, on nanosecond scales that no short-lag estimate
sees, so the reported standard errors under-cover by roughly a factor of two; run-to-run scatter between
independent calibrations is the honest gauge. The macrostate value is in any case insensitive to how a
symmetric pair splits, since the log-mean-exp above depends on the pair's combined weight rather than on
its division between the two.
```

```{seealso}
The estimator is `chargingFreeEnergyMBAR` (with the underlying `mbar` and `bar`) in
{mod}`protonica.calibration`. The microstate combination is `macrostateChargingFreeEnergy` and
`boltzmannCombineReferenceEnergies`, and the fixed-point refinement is `refineReferenceEnergy`. The
calibration workflow is {doc}`../guide/calibration`, and the net-charge treatment the values are tied to
is {doc}`../guide/net-charge`.
```

# Reference free energies

The chemical bias in the {doc}`acceptance criterion <acceptance-criterion>` requires one number per titratable
proton. This is the *reference free energy* $\Delta G_\text{ref}$, the free energy of deprotonating the *model
compound* in bulk solvent. This page defines the quantity and describes how it is estimated and calibrated. It
also explains how several microstates are combined into one value when the protons of a residue do not
correspond one to one with its experimental $\mathrm{p}K_a$.

## Definition

$$
\Delta G_\text{ref} \;=\; G(\mathrm{A}^-) - G(\mathrm{AH})
\;=\; -k_\mathrm{B}T \,\ln \frac{Z_\text{ref}(\mathrm{A}^-)}{Z_\text{ref}(\mathrm{AH})},
$$

which is the free energy of the deprotonated state relative to the protonated state of the model compound. It is
a *relative* free energy, and the protonated form is its reference. The standard chemical potential of the
proton is not included. It is contained in the separate term with the experimental $\mathrm{p}K_a$. The
{doc}`acceptance criterion <acceptance-criterion>` makes exactly this split when it eliminates
$\mu^\circ_{\mathrm{H}^+}$.

That page writes the same quantity as $\Delta G^\text{ref}_{\mathrm{A}^-}$. The subscript names the deprotonated
form, so that the direction stays visible where the sign enters an acceptance. The two notations denote the same
number. Both are used below, and the subscript is kept wherever the direction is important.

In this model, every atom exists in every state. A proton that has left is a dummy without charge, so
protonation and deprotonation are only changes of the parameters. In amber10 only the charges change. In ff19SB
a few atoms also change their type, and with it their Lennard-Jones and bonded parameters. A proton that gains
or loses its Lennard-Jones well lies inside the well of the atom to which it is bonded. Therefore no softcore
potential is needed, and there is no endpoint singularity.

$\Delta G_\text{ref}$ is the free energy of this change along the straight path that the
{doc}`NCMC switch <ncmc-switching>` follows. The charges make up nearly all of it, so it is called the *charging*
free energy below.

## The environmental correction and the acceptance criterion

The reference free energy is not used on its own. It enters the
{doc}`acceptance criterion <acceptance-criterion>` as one part of the free-energy change that drives a
titration. Consider the protonation of a single site, which is $\nu_i = +1$ in the notation of that page. For a
deprotonation, the expression is the same with the opposite sign. The effective free energy separates into two
physically distinct contributions,

$$
\Delta G_\text{eff} =
\underbrace{k_\mathrm{B}T \ln 10\,(\mathrm{pH} - \mathrm{p}K_a^\text{ref})}_{\text{reference reaction}}
\;+\;
\underbrace{\Delta U + \Delta G^\text{ref}_{\mathrm{A}^-}}_{\text{environmental correction}} .
$$

The first term is the cost of the protonation for the isolated model compound in bulk solvent. It is fixed
entirely by the experimental $\mathrm{p}K_a$. The second term corrects for the fact that the site is in its real
environment and not in bulk solvent. In this term, $\Delta G^\text{ref}_{\mathrm{A}^-}$ is the deprotonation
free energy of the model compound in bulk, which is the quantity that this page calibrates. $\Delta U$ is the
additional energy change that the surroundings impose. The sum of the two is the environmental term in the
{doc}`acceptance criterion <acceptance-criterion>`. A constant-pH simulation reports it as the shifted
$\mathrm{p}K_a$ of the site in its environment.

The reference energy therefore has one specific role. It is the bulk baseline against which $\Delta U$ measures
the environment. A known $\mathrm{p}K_a$ of the model compound and a computed $\Delta U$ then together determine
the titration of the site in its environment. This construction also cancels the standard-state chemical
potential of the proton, $\mu^\circ_{\mathrm{H}^+}$, which a classical force field cannot evaluate. The
{doc}`acceptance criterion <acceptance-criterion>` shows this cancellation in detail.

## The charging free energy

The charging free energy is computed from equilibrium molecular dynamics at a set of $\lambda$ windows, which
are combined with a multistate Bennett acceptance ratio (MBAR) estimator. The estimator is part of Protonica and
does not need the package `pymbar`. For each retained frame, the reduced potential is recorded in every window
and not only in the neighboring ones. The uncertainty comes from a block bootstrap that takes the
autocorrelation into account. The overlap of adjacent windows is reported as well.

A window with hysteresis or poor convergence then shows a low overlap and a large error, as it should. A
pairwise estimate could give a deceptively small error instead. A sequential BAR estimate from the same frames
is returned as a cross-check.

A single proton carries a charge, so the net charge of the box changes along the $\lambda$ path. The value
therefore depends on how this net charge is treated under particle-mesh Ewald. It also depends on the box, and
above all on the number of water molecules per volume in it. The values that come with Protonica were calibrated
with the uniform neutralizing background of the Ewald sum, in boxes of 2.3 nm for the side chains and 2.9 nm for
the chain ends. {doc}`../guide/net-charge` describes this treatment and the offset that it causes in the box of
a protein.

## Combining microstates under one experimental pKa

Experiment supplies a single $\mathrm{p}K_a$ for each titratable group. The force field, however, usually
represents the one protonated form with several microstates, and their charging free energies do not have to be
equal. The protonated carboxylate is the clearest case. The proton can sit on either oxygen, in a syn or an anti
orientation. This gives four microstates that share the one deprotonated endpoint and the one experimental
$\mathrm{p}K_a$, but each of them has its own $\Delta G_{\text{ref},i}$. Selecting a single one of them as the
representative would bias the result whenever the rotamers differ in energy.

The acceptance criterion needs the free energy of the whole macrostate. It follows directly from the definition
above. The macrostate is the union of its microstates, so its protonated partition function is their sum,
$Z_\text{ref}(\mathrm{AH}) = \sum_i Z_\text{ref}(\mathrm{AH}_i)$. Every term refers to the one deprotonated
state $Z_\text{ref}(\mathrm{A}^-)$. We express each microstate through its own reference energy,
$Z_\text{ref}(\mathrm{AH}_i) = Z_\text{ref}(\mathrm{A}^-)\,e^{+\Delta G_{\text{ref},i}/k_\mathrm{B}T}$. Inserted
into the definition, this gives the reference energy of the macrostate as a log-sum-exp over the microstates,

$$
\Delta G_\text{ref}^\text{phys}
= -k_\mathrm{B}T \ln \frac{Z_\text{ref}(\mathrm{A}^-)}{\sum_i Z_\text{ref}(\mathrm{AH}_i)}
= k_\mathrm{B}T \,\ln \sum_i e^{+\Delta G_{\text{ref},i}/k_\mathrm{B}T}.
$$

The exponent is positive, unlike in the textbook formula $-k_\mathrm{B}T\ln\sum_i e^{-G_i/k_\mathrm{B}T}$. The
reason is that the reference energy is defined in the deprotonation direction, with the protonated partition
function in the denominator. This log-sum-exp is the *physical* value of the macrostate. If the microstates are
equivalent, it becomes $\Delta G + k_\mathrm{B}T \ln N$. The $N$ interchangeable rotamers then stabilize the
protonated macrostate by the configurational entropy $-k_\mathrm{B}T \ln N$.

**The stored reference divides this degeneracy out.** As described under {doc}`move selection <move-selection>`,
the sampled macrostate populations are degeneracy-free by construction. The proposal chooses a macrostate
uniformly and then a microstate uniformly *within* it. The factor $1/g$ within the target is left uncorrected,
and this is exactly what divides the degeneracy of the representation out of the acceptance. The reference that
is used with this proposal must be degeneracy-free too. Protonica therefore stores the **Boltzmann average**
(log-mean-exp),

$$
\Delta G_\text{ref}^\text{macro}
= k_\mathrm{B}T \,\ln \frac{1}{N}\sum_i e^{+\Delta G_{\text{ref},i}/k_\mathrm{B}T}
= \Delta G_\text{ref}^\text{phys} - k_\mathrm{B}T \ln N .
$$

In the degenerate limit, this returns exactly $\Delta G$. There is then one reference value per experimental
$\mathrm{p}K_a$, and it does not depend on how many microstates represent the form. Away from this limit, the
average is dominated by the most stable protonated microstate, which has the largest $\Delta G_{\text{ref},i}$.
The syn and anti rotamers do not have to share a $\Delta G_{\text{ref},i}$, and in fact they do not. Their
Boltzmann weights contain the real split. Only the mirror pairs of OD1 and OD2 are required to agree, and the
calibration checks this symmetry.

```{warning}
The proposal and the combination of the microstates belong together, and each of them is correct only with the
other. If the proposal that divides the degeneracy out is used with the sum that *includes* the entropy, the
entropy of the rotamers is removed twice. Every carboxylate then titrates
$k_\mathrm{B}T\ln 4 = 3.44\ \mathrm{kJ/mol}$ ($0.60\ \mathrm{p}K_a$) too acidic. The validation at
$\mathrm{pH}=\mathrm{p}K_a$ detects this error with a significance of $23\sigma$ to $27\sigma$. Histidine is not
affected, because each of its tautomers is a distinct macrostate with a single microstate.

Be careful when you compare the stored value with an external measurement that resolves only the macrostates.
Examples are MBAR over the lumped state, a Crooks estimate of the edge between the macrostates, and the reference
energy of another code. In these cases, add $k_\mathrm{B}T \ln N$ to the stored value. If the $N$ microstates belong
to the deprotonated form, as for an N-terminal proline, subtract it instead. A comparison of single microstates
needs no offset.
```

## The calibration target

$\Delta G_\text{ref}$ is calibrated so that the model compound is 50 % protonated at
$\mathrm{pH} = \mathrm{p}K_a$. With this choice, $\Delta G_\text{ref}$ cancels the protonation free energy of
the force field itself, so the model compound obeys the Henderson-Hasselbalch equation exactly. An optional
refinement step (`refineRounds=`, zero by default) moves the estimate toward this fixed point,

$$
\Delta G_\text{ref}' \;=\; \Delta G_\text{ref} \;+\; k_\mathrm{B}T \,\ln\!\frac{f}{1-f},
$$

where $f$ is the observed protonated fraction at $\mathrm{pH} = \mathrm{p}K_a$. A residue with more than one
channel is calibrated one channel at a time, each at its own $\mathrm{p}K_a$. The fraction $f$ is then taken
only from the samples in the two forms of the channel. For `HD1` of a histidine, these are HIP and HIE. The
ratio of the two forms is one at the $\mathrm{p}K_a$ of the channel, whatever the populations of the other forms
are.

$\Delta G_\text{ref}$ depends on the solvent model, so it must be calibrated for each combination of force field
and water model. Protonica comes with values for amber10/TIP3P and for ff19SB/OPC under the default
Ewald-background scheme. Any other force field or water model is calibrated in the same way.

```{note}
For the side chains, the oxygen-swap check compares two microstates that differ only in the carboxyl oxygen that
carries the proton. The two are related by the local symmetry of the residue, so their reference energies must
agree exactly. This makes the check the sharpest self-test of the calibration. Both carboxylates of the
amber10/TIP3P set pass it with a margin. Each pair agrees to better than 0.04 kJ/mol, with a Šidák-corrected
threshold of 2.5 sigma, as recorded in `metadata.calibration.microstate_symmetry_check`. An independent Crooks
measurement of the same edges agrees with these values. The check also reacts to the conditions of the sampling.
In a calibration that was not at constant pressure, the anti pair of GL4 missed it by about 1.3 kJ/mol.

In the ff19SB/OPC set, aspartate passes the check. The anti pair of glutamate differs by 0.16 kJ/mol. This is just
over the threshold but within the realistic errors that the last paragraph of this note describes.

At a C terminus, the two placements are close to mirror images, but not exactly. OpenMM orders the atoms of the
ff19SB improper torsion on the carboxyl carbon by their place in the residue template. The order is therefore
(CA, O, C, OXT), whichever oxygen carries the proton. This alone makes the acid with its proton on O more stable
by 0.1 to 0.3 kJ/mol (measured in vacuum). The pairs of `CTERM` and `CTERM_GLY` show this difference (0.17 to 0.21
kJ/mol), and the check therefore flags them. The same term acts in the model compound and in a protein, so it
cancels from a $\mathrm{p}K_a$.

The pairs of `CTERM_PRO` differ by 0.5 to 0.6 kJ/mol. About 0.35 kJ/mol of this is not explained by the improper
torsion and is probably due to incomplete sampling. If the values of one oxygen are right, the released value is
shifted by 0.03 pKa units. The titration of the compound at $\mathrm{pH} = \mathrm{p}K_a$ gave a deviation of
$-0.02 \pm 0.05$.

The quoted uncertainties are too optimistic. The bootstrap accounts for the autocorrelation, but the energy
differences between the windows also have a slow *conformational* component. It acts on nanosecond scales that
an estimate at short lags does not see. The reported standard errors are therefore too small by roughly a factor
of two, and the scatter between independent calibrations is the better measure. In any case, the macrostate
value is insensitive to how a symmetric pair splits. The log-mean-exp above depends on the combined weight of
the pair and not on its division between the two.
```

```{seealso}
The estimator is `chargingFreeEnergyMBAR`, with the underlying functions `mbar` and `bar`, in
{mod}`protonica.calibration`. The microstates are combined by `macrostateChargingFreeEnergy` and
`boltzmannCombineReferenceEnergies`, and the fixed-point refinement is `refineReferenceEnergy`. The workflow of a
calibration is described in {doc}`../guide/calibration`. The values are tied to the treatment of the net charge
that is described in {doc}`../guide/net-charge`.
```

# The acceptance criterion of an instantaneous titration

The {doc}`semi-grand ensemble <semi-grand-ensemble>` gives the equilibrium distribution over
protonation states. A constant-pH simulation samples that distribution by proposing changes to the
protonation state vector $\mathbf{n}$ and accepting or rejecting each change against it. The
simplest scheme changes the protonation state *instantaneously*, at fixed solute and solvent
coordinates, and decides the move with a Metropolis criterion. This page derives that criterion.
{doc}`NCMC switching <ncmc-switching>` subsequently relaxes the instantaneous assumption.

## The probability ratio of a move

Consider a transition $\mathbf{n} \to \mathbf{n}'$ that changes the occupancy of one or more sites, with

$$
\nu_i = n_i' - n_i, \qquad \Delta U = U(\psi,\mathbf{X},\mathbf{n}') - U(\psi,\mathbf{X},\mathbf{n}).
$$

From the semi-grand density $P(\psi,\mathbf{X},\mathbf{n}) \propto e^{-\beta U(\psi,\mathbf{X},\mathbf{n})}
\prod_i e^{\beta\mu_{\mathrm{H}^+} n_i}$, evaluated at fixed coordinates, the ratio of the two states is

$$
\frac{P(\mathbf{n}')}{P(\mathbf{n})} = \exp\!\Big[-\beta\Big(\Delta U - \sum_i \mu_{\mathrm{H}^+}\nu_i\Big)\Big].
$$

The proton chemical potential enters through the solution pH. Writing the proton activity as
$\mathrm{pH} = -\log_{10} a_{\mathrm{H}^+}$ gives

$$
\mu_{\mathrm{H}^+} = \mu^\circ_{\mathrm{H}^+} - k_\mathrm{B}T \ln 10\; \mathrm{pH},
$$

so that

$$
\frac{P(\mathbf{n}')}{P(\mathbf{n})} = \exp\!\Big[-\beta\Big(\Delta U - \sum_i \nu_i \mu^\circ_{\mathrm{H}^+}
+ k_\mathrm{B}T \ln 10\; \mathrm{pH} \sum_i \nu_i \Big)\Big].
$$

The standard-state chemical potential $\mu^\circ_{\mathrm{H}^+}$ is not accessible in a classical
simulation. It carries the free energy of forming and breaking the covalent bond and of solvating a bare
proton, none of which the force field represents. It must therefore be removed.

## Eliminating the standard state with a reference compound

We introduce a reference system, a model compound whose titratable site has a known experimental
$\mathrm{p}K_a^\text{ref}$. By construction its protonation equilibrium obeys Henderson-Hasselbalch, so
the free energy separating its deprotonated and protonated populations is

$$
-k_\mathrm{B}T \ln \frac{P^\text{ref}(n_i = 0)}{P^\text{ref}(n_i = 1)}
= -k_\mathrm{B}T \ln 10\; (\mathrm{pH} - \mathrm{p}K^\text{ref}_{a,i}).
$$

The same ratio, evaluated from the semi-grand distribution of the reference compound, is

$$
-k_\mathrm{B}T \ln \frac{P^\text{ref}(n_i = 0)}{P^\text{ref}(n_i = 1)}
= \mu^\circ_{\mathrm{H}^+} - k_\mathrm{B}T \ln 10\; \mathrm{pH} + \Delta G^\text{ref}_{\mathrm{A}^-,i},
$$

where $\Delta G^\text{ref}_{\mathrm{A}^-,i}$ is the deprotonation free energy of the model compound in
bulk solvent (defined and calibrated under {doc}`reference free energies <dgref-calibration>`). Equating
the experimental and statistical-mechanical expressions eliminates the standard state,

$$
\mu^\circ_{\mathrm{H}^+} = k_\mathrm{B}T \ln 10\; \mathrm{p}K^\text{ref}_{a,i} - \Delta G^\text{ref}_{\mathrm{A}^-,i}.
$$

Every unknown the simulation cannot compute is now folded into two quantities supplied from outside the
run, namely the model-compound $\mathrm{p}K_a$ from experiment and $\Delta G^\text{ref}$ from a separate
reference calculation. The same result may be read as a free-energy decomposition, in which
$\Delta U + \Delta G^\text{ref}$ is the environmental correction that carries the model compound's bulk
titration into the site's environment. That decomposition is laid out under {doc}`reference free
energies <dgref-calibration>`.

## The Metropolis criterion

To sample the target distribution the move is constructed to satisfy detailed balance,

$$
\frac{P_\text{acc}(\mathbf{n} \to \mathbf{n}')}{P_\text{acc}(\mathbf{n}' \to \mathbf{n})}
= \frac{P(\psi,\mathbf{X},\mathbf{n}')}{P(\psi,\mathbf{X},\mathbf{n})}\;
\frac{q(\mathbf{n}' \to \mathbf{n})}{q(\mathbf{n} \to \mathbf{n}')},
$$

with $q$ the proposal distribution. For a symmetric proposal, $q(\mathbf{n}\to\mathbf{n}') =
q(\mathbf{n}'\to\mathbf{n})$, the proposal ratio drops out and the Metropolis choice applies.
Substituting $\mu^\circ_{\mathrm{H}^+}$ back into the probability ratio gives the acceptance probability
of an instantaneous titration,

$$
P_\text{acc}(\mathbf{n} \to \mathbf{n}') = \min\!\left\{1,\; \exp\!\left[-\beta\left(\Delta U
+ \sum_i \nu_i \Big[ k_\mathrm{B}T \ln 10\,(\mathrm{pH} - \mathrm{p}K^\text{ref}_{a,i}) + \Delta G^\text{ref}_{\mathrm{A}^-,i} \Big]\right)\right]\right\}.
$$

Both quantities in the bracket are model-compound properties supplied before the run, and the
superscript is worth keeping in view. The criterion takes the experimental $\mathrm{p}K_a$ of the
isolated model compound as input, never the $\mathrm{p}K_a$ of the site in the protein, which is the
quantity the simulation exists to predict.

The driving force for a protonation change is thus the offset between the solution pH and the model
compound's $\mathrm{p}K^\text{ref}_a$, corrected by an environmental contribution. The configurational
energy change $\Delta U$, together with the reference term $\Delta G^\text{ref}$, measures how the
surroundings shift the protonation free energy relative to that model compound. It is exactly this shift
that a constant-pH simulation reports as the effective $\mathrm{p}K_a$ of a site in its environment.

The criterion above assumes the state is toggled instantaneously, so $\Delta U$ is the energy change at
frozen coordinates. In explicit solvent a sudden change of charge is almost always rejected, because the
solvent has had no opportunity to respond. {doc}`NCMC switching <ncmc-switching>` therefore replaces the
instantaneous $\Delta U$ with the work accumulated over a gradual switch, recovering a usable acceptance
rate while preserving this same criterion. The assumption of symmetric proposals is likewise revisited
under {doc}`move selection <move-selection>`, once the microstate degeneracy is brought into the
proposal ratio.

```{seealso}
The chemical bias summed over the changing protons is `protonation_bias`, and the assembled Metropolis
test is `_acceptMove`, both in {mod}`protonica.titration` (the instantaneous $\Delta U$ becomes the NCMC
work $W$ once switching is enabled). The experimental $\mathrm{p}K_a$ live in
`protonica/data/pKa.json` and the reference energies in `protonica/data/reference_energies/`.
```

# The acceptance criterion of an instantaneous titration

The {doc}`semi-grand ensemble <semi-grand-ensemble>` gives the equilibrium distribution over the protonation
states. A constant-pH simulation samples this distribution. It proposes changes of the protonation state vector
$\mathbf{n}$ and accepts or rejects each change according to the distribution. In the simplest scheme, the
protonation state changes *instantaneously*, at fixed coordinates of the solute and the solvent, and a
Metropolis criterion decides whether the move is accepted. This page derives that criterion. The page on
{doc}`NCMC switching <ncmc-switching>` then removes the assumption that the change is instantaneous.

## The probability ratio of a move

Consider a transition $\mathbf{n} \to \mathbf{n}'$ that changes the occupancy of one or more sites, with

$$
\nu_i = n_i' - n_i, \qquad \Delta U = U(\psi,\mathbf{X},\mathbf{n}') - U(\psi,\mathbf{X},\mathbf{n}).
$$

The semi-grand density is $P(\psi,\mathbf{X},\mathbf{n}) \propto e^{-\beta U(\psi,\mathbf{X},\mathbf{n})}
\prod_i e^{\beta\mu_{\mathrm{H}^+} n_i}$. At fixed coordinates, the ratio of the two states is therefore

$$
\frac{P(\mathbf{n}')}{P(\mathbf{n})} = \exp\!\Big[-\beta\Big(\Delta U - \sum_i \mu_{\mathrm{H}^+}\nu_i\Big)\Big].
$$

The proton chemical potential enters through the pH of the solution. With the definition
$\mathrm{pH} = -\log_{10} a_{\mathrm{H}^+}$, where $a_{\mathrm{H}^+}$ is the proton activity, it is

$$
\mu_{\mathrm{H}^+} = \mu^\circ_{\mathrm{H}^+} - k_\mathrm{B}T \ln 10\; \mathrm{pH},
$$

so that

$$
\frac{P(\mathbf{n}')}{P(\mathbf{n})} = \exp\!\Big[-\beta\Big(\Delta U - \sum_i \nu_i \mu^\circ_{\mathrm{H}^+}
+ k_\mathrm{B}T \ln 10\; \mathrm{pH} \sum_i \nu_i \Big)\Big].
$$

The standard-state chemical potential $\mu^\circ_{\mathrm{H}^+}$ is not accessible in a classical simulation. It
contains the free energy of forming and breaking the covalent bond and of solvating a bare proton, and the force
field represents none of these. It therefore has to be eliminated.

## Eliminating the standard state with a reference compound

We introduce a reference system. This is a model compound whose titratable site has a known experimental
$\mathrm{p}K_a^\text{ref}$. By construction, its protonation equilibrium obeys the Henderson-Hasselbalch
equation. The free energy that separates its deprotonated and protonated populations is therefore

$$
-k_\mathrm{B}T \ln \frac{P^\text{ref}(n_i = 0)}{P^\text{ref}(n_i = 1)}
= -k_\mathrm{B}T \ln 10\; (\mathrm{pH} - \mathrm{p}K^\text{ref}_{a,i}).
$$

The semi-grand distribution of the reference compound gives another expression for the same ratio,

$$
-k_\mathrm{B}T \ln \frac{P^\text{ref}(n_i = 0)}{P^\text{ref}(n_i = 1)}
= \mu^\circ_{\mathrm{H}^+} - k_\mathrm{B}T \ln 10\; \mathrm{pH} + \Delta G^\text{ref}_{\mathrm{A}^-,i},
$$

where $\Delta G^\text{ref}_{\mathrm{A}^-,i}$ is the deprotonation free energy of the model compound in bulk
solvent. The page on {doc}`reference free energies <dgref-calibration>` describes its definition and its
calibration. We set the experimental and the statistical-mechanical expression equal and solve for the standard
state,

$$
\mu^\circ_{\mathrm{H}^+} = k_\mathrm{B}T \ln 10\; \mathrm{p}K^\text{ref}_{a,i} - \Delta G^\text{ref}_{\mathrm{A}^-,i}.
$$

Everything that the simulation cannot compute is now contained in two quantities that come from outside the run.
The $\mathrm{p}K_a$ of the model compound is known from experiment, and $\Delta G^\text{ref}$ comes from a
separate reference calculation. The same result can also be read as a decomposition of the free energy. In this
picture, $\Delta U + \Delta G^\text{ref}$ is an environmental correction, which carries the bulk titration of
the model compound into the environment of the site. This decomposition is described under
{doc}`reference free energies <dgref-calibration>`.

## The Metropolis criterion

To sample the target distribution, the move is constructed such that it satisfies detailed balance,

$$
\frac{P_\text{acc}(\mathbf{n} \to \mathbf{n}')}{P_\text{acc}(\mathbf{n}' \to \mathbf{n})}
= \frac{P(\psi,\mathbf{X},\mathbf{n}')}{P(\psi,\mathbf{X},\mathbf{n})}\;
\frac{q(\mathbf{n}' \to \mathbf{n})}{q(\mathbf{n} \to \mathbf{n}')},
$$

where $q$ is the proposal distribution. For a symmetric proposal,
$q(\mathbf{n}\to\mathbf{n}') = q(\mathbf{n}'\to\mathbf{n})$, the ratio of the proposals cancels and the
Metropolis choice applies. We insert the expression for $\mu^\circ_{\mathrm{H}^+}$ into the probability ratio
and obtain the acceptance probability of an instantaneous titration,

$$
P_\text{acc}(\mathbf{n} \to \mathbf{n}') = \min\!\left\{1,\; \exp\!\left[-\beta\left(\Delta U
+ \sum_i \nu_i \Big[ k_\mathrm{B}T \ln 10\,(\mathrm{pH} - \mathrm{p}K^\text{ref}_{a,i}) + \Delta G^\text{ref}_{\mathrm{A}^-,i} \Big]\right)\right]\right\}.
$$

The $\mathrm{p}K_a$ and the reference free energy in the inner brackets are both properties of the model
compound, as their superscript indicates, and both are supplied before the run. The input of the criterion is
the experimental $\mathrm{p}K_a$ of the isolated model compound. It is never the $\mathrm{p}K_a$ of the site in
the protein, because this is the quantity that the simulation has to predict.

The driving force of a protonation change is therefore the difference between the pH of the solution and the
$\mathrm{p}K^\text{ref}_a$ of the model compound, corrected by a contribution of the environment. The
configurational energy change $\Delta U$ and the reference term $\Delta G^\text{ref}$ together measure how much
the surroundings shift the protonation free energy relative to the model compound. A constant-pH simulation
reports exactly this shift, as the effective $\mathrm{p}K_a$ of a site in its environment.

The criterion above assumes that the state changes instantaneously, so $\Delta U$ is the energy change at frozen
coordinates. In explicit solvent, such a sudden change of the charges is almost always rejected, because the
solvent has no time to respond. {doc}`NCMC switching <ncmc-switching>` therefore replaces the instantaneous
$\Delta U$ with the work that is accumulated during a gradual switch. This gives a usable acceptance rate and
preserves the same criterion. The assumption of symmetric proposals is discussed again under
{doc}`move selection <move-selection>`, where the microstate degeneracy enters the ratio of the proposals.

```{seealso}
The function `protonationBias` calculates the chemical bias, summed over the protons that change. The complete
Metropolis test is `_acceptMove`. Both are in {mod}`protonica.titration`. With NCMC switching, the work $W$ takes
the place of the instantaneous $\Delta U$. The experimental $\mathrm{p}K_a$ values are in
`protonica/data/pKa.json`, and the reference energies are in `protonica/data/reference_energies/`.
```

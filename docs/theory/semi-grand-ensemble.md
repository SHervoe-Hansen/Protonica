# The semi-grand ensemble of protons

In a classical force field the chemical bonds are harmonic, so bonds neither form nor break during a
simulation and every titratable group is locked into whichever protonation state it was assigned at
the outset. Reproducing an experimental pH requires more than a single fixed assignment, because a
titratable group held near its p$K_\text{a}$ populates both its protonated and its deprotonated form.
What is needed is an ensemble in which protons are free to leave and rejoin the solute, exchanged with
a reservoir at a fixed chemical potential.

## From the grand canonical ensemble

Consider a system of three species, each able to exchange with a reservoir: the solute (coordinates
$\psi$, number $N_s$), the solvent (coordinates $\mathbf{X}$, number $N_w$), and the protons
(coordinates $\mathbf{R}$, number $N_{\mathrm{H}^+}$). The grand canonical partition function is

$$
\Omega(\mu_s,\mu_w,\mu_{\mathrm{H}^+},V,T) = \sum_{N_s,N_w,N_{\mathrm{H}^+}} \int d\psi \int d\mathbf{X}
\int d\mathbf{R}\; \frac{1}{N_s!\,N_w!\,N_{\mathrm{H}^+}!}\,
e^{-\beta U(\psi,\mathbf{X},\mathbf{R}) + \beta\mu_s N_s + \beta\mu_w N_w + \beta\mu_{\mathrm{H}^+} N_{\mathrm{H}^+}}.
$$

This ensemble lets the number of every species fluctuate and carries the protons as explicit
particles. Neither is convenient for a molecular simulation: we do not want the solute or solvent
count to vary, and explicit protons would have to form and break covalent bonds, which the force field
cannot represent.

## The protonation state vector

We therefore fix the solute and solvent numbers and retain only the proton chemical potential as a
free variable. This defines the semi-grand canonical ensemble,

$$
\Xi(\mu_{\mathrm{H}^+}; N_s, N_w, V, T) = \sum_{N_{\mathrm{H}^+}} \int d\psi\,d\mathbf{X}\,d\mathbf{R}\;
\frac{1}{N_{\mathrm{H}^+}!}\, e^{-\beta U(\psi,\mathbf{X},\mathbf{R}) + \beta\mu_{\mathrm{H}^+} N_{\mathrm{H}^+}}.
$$

The explicit protons are removed by replacing their coordinates with site occupancies. We introduce
the protonation state vector

$$
\mathbf{n} = \{n_i\}_{i=1}^{N_\text{sites}}, \qquad n_i \in \{0,1\}, \qquad
N_{\mathrm{H}^+} = \sum_{i=1}^{N_\text{sites}} n_i,
$$

in which $n_i = 1$ marks site $i$ as protonated and $n_i = 0$ as deprotonated, with the number of
titratable sites $N_\text{sites}$ held fixed. Each vector $\mathbf{n}$ labels a region
$\Omega_\mathbf{n}$ of proton configuration space, namely the proton coordinates consistent with that
pattern of occupancies. These regions are disjoint ($\Omega_\mathbf{n} \cap \Omega_{\mathbf{n}'} =
\varnothing$ for $\mathbf{n} \neq \mathbf{n}'$) and complete (their union is the whole space), so every
proton configuration maps to exactly one protonation state, and no proton exists outside this mapping.

Because the total number of titratable sites is fixed while their protonated and deprotonated
composition fluctuates, this is properly a *semi-grand* ensemble, denoted $(\Delta\mu, V, T)$: the
conjugate variable is not an absolute chemical potential but the difference between the two site forms,
$\Delta\mu = \mu_\mathrm{AH} - \mu_{\mathrm{A}^-}$, which the final section identifies with the proton
chemical potential $\mu_{\mathrm{H}^+}$ already appearing above.

## Integrating out the proton coordinates

Because the regions partition the space, the integral over proton coordinates splits into a sum over
protonation states,

$$
\int d\mathbf{R} = \sum_{\mathbf{n}} \int_{\Omega_\mathbf{n}} d\mathbf{R},
$$

and we define an effective, constrained free energy $U(\psi,\mathbf{X},\mathbf{n})$, a potential of
mean force over the proton coordinates, by integrating the proton degrees of freedom out of each
region,

$$
e^{-\beta U(\psi,\mathbf{X},\mathbf{n})} \equiv \int_{\Omega_\mathbf{n}} d\mathbf{R}\;
\frac{1}{N_{\mathrm{H}^+}!}\, e^{-\beta U(\psi,\mathbf{X},\mathbf{R})}.
$$

The indistinguishability factor $1/N_{\mathrm{H}^+}!$ is absorbed into this definition: protons remain
fundamentally indistinguishable even once confined to discrete sites, and the factorial corrects for
swapping them between occupied sites.

The momentum integrations underlying these configurational integrals contribute thermal de Broglie
factors, but they are identical for every protonation state: the titratable protons are represented as
dummy atoms of fixed mass with state-invariant bonded terms, so masses and bonded contributions do not
change on (de)protonation. Being state-invariant, these kinetic prefactors cancel in every ratio and
are dropped throughout, which is also why the reference free energy of the following pages carries no
kinetic contribution.

Substituting back, and using $N_{\mathrm{H}^+} = \sum_i n_i$ to factor the chemical-potential weight
over sites, the semi-grand partition function becomes a sum over protonation states alone,

$$
\Xi = \sum_{\mathbf{n}} \int d\psi\,d\mathbf{X}\; e^{-\beta U(\psi,\mathbf{X},\mathbf{n})}
\prod_{i} e^{\beta\mu_{\mathrm{H}^+} n_i}.
$$

The product over sites is exact rather than a mean-field factorization: it is simply
$e^{\beta\mu_{\mathrm{H}^+}\sum_i n_i}$, linear in the occupancies, so every site-site coupling is
retained in the effective free energy $U(\psi,\mathbf{X},\mathbf{n})$.

The explicit proton coordinates are gone; a protonation state is now the occupancy vector
$\mathbf{n}$, and the associated probability density is

$$
P(\psi,\mathbf{X},\mathbf{n}) = \frac{1}{\Xi}\, e^{-\beta U(\psi,\mathbf{X},\mathbf{n})}
\prod_i e^{\beta\mu_{\mathrm{H}^+} n_i}.
$$

## The proton chemical potential and constant pH

It remains to identify the semi-grand variable $\Delta\mu$ with a measurable quantity. The dissociation

$$
\mathrm{AH} \rightleftharpoons \mathrm{A}^- + \mathrm{H}^+
$$

is the ordinary acid-base equilibrium of the titratable group, so at equilibrium the chemical
potentials of the two site forms and the released proton balance,
$\mu_\mathrm{AH} = \mu_{\mathrm{A}^-} + \mu_{\mathrm{H}^+}$. The change in chemical potential on
deprotonation is therefore exactly the proton chemical potential,

$$
\Delta\mu = \mu_\mathrm{AH} - \mu_{\mathrm{A}^-} = \mu_{\mathrm{H}^+}.
$$

The proton chemical potential is in turn set by the solution pH. Writing the proton activity as
$\mathrm{pH} = -\log_{10} a_{\mathrm{H}^+}$,

$$
\mu_{\mathrm{H}^+} = \mu^\circ_{\mathrm{H}^+} - k_\mathrm{B}T \ln 10\; \mathrm{pH},
$$

so choosing a pH fixes the single thermodynamic variable of the ensemble. This is what makes it a
*constant-pH* ensemble: the distribution over protonation states is controlled entirely by the solution
pH through $\mu_{\mathrm{H}^+}$, and a simulation that samples the ensemble at a fixed pH is by
construction constant-pH molecular dynamics. Each fixed $\mathbf{n}$ is an ordinary $NVT$ ensemble with
its own conformational distribution, and the simulation moves between them as the occupancies change.
The {doc}`acceptance-criterion` derives the rule that generates those moves, and in doing so replaces
the standard-state $\mu^\circ_{\mathrm{H}^+}$ with the experimentally anchored $\mathrm{p}K_a$.

```{seealso}
The occupancy vector $\mathbf{n}$ is realized site by site as the
{class}`~protonica.titration_data.TitrationSite` objects (each $n_i$ an occupancy of one site), and the
sampling of $\mathbf{n}$ at fixed $\mu_{\mathrm{H}^+}$ is driven by {mod}`protonica.titration`. The
rule that sets the state populations is derived in {doc}`acceptance-criterion`.
```

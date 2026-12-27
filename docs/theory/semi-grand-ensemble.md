# The semi-grand ensemble of protons

In a classical force field the chemical bonds are harmonic, so bonds neither form nor break during a simulation.
Every titratable group therefore keeps the protonation state that it was given at the start. Near its
$\mathrm{p}K_a$, however, a titratable group populates both its protonated and its deprotonated form. A single
fixed assignment is then not enough to reproduce an experiment at a given pH. We need an ensemble in which
protons can leave the solute and join it again, in exchange with a reservoir at a fixed chemical potential.

## From the grand canonical ensemble

Consider a system of three species, each of which can exchange with a reservoir. These are the solute
(coordinates $\psi$, number $N_s$), the solvent (coordinates $\mathbf{X}$, number $N_w$), and the protons
(coordinates $\mathbf{R}$, number $N_{\mathrm{H}^+}$). The grand canonical partition function is

$$
\begin{aligned}
\Omega(\mu_s,\mu_w,\mu_{\mathrm{H}^+},V,T) = {} & \sum_{N_s,N_w,N_{\mathrm{H}^+}} \frac{1}{N_s!\,N_w!\,N_{\mathrm{H}^+}!}
\int d\psi \int d\mathbf{X} \int d\mathbf{R} \\
& \times e^{-\beta U(\psi,\mathbf{X},\mathbf{R}) + \beta\mu_s N_s + \beta\mu_w N_w + \beta\mu_{\mathrm{H}^+} N_{\mathrm{H}^+}},
\end{aligned}
$$

where $\beta = 1/k_\mathrm{B}T$ is the inverse temperature, as in all pages of the theory section. In this
ensemble the number of every species fluctuates, and the protons are explicit particles. Neither property is
convenient for a molecular simulation. The numbers of solute and solvent molecules should stay fixed. Explicit
protons would have to form and break covalent bonds, which the force field cannot represent.

## The protonation state vector

We therefore fix the numbers of solute and solvent molecules and keep only the proton chemical potential as a
free variable. This defines the semi-grand canonical ensemble,

$$
\Xi(\mu_{\mathrm{H}^+}; N_s, N_w, V, T) = \sum_{N_{\mathrm{H}^+}} \int d\psi\,d\mathbf{X}\,d\mathbf{R}\;
\frac{1}{N_{\mathrm{H}^+}!}\, e^{-\beta U(\psi,\mathbf{X},\mathbf{R}) + \beta\mu_{\mathrm{H}^+} N_{\mathrm{H}^+}}.
$$

The explicit protons are removed by replacing their coordinates with the occupancies of sites. We introduce the
protonation state vector

$$
\mathbf{n} = \{n_i\}_{i=1}^{N_\text{sites}}, \qquad n_i \in \{0,1\}, \qquad
N_{\mathrm{H}^+} = \sum_{i=1}^{N_\text{sites}} n_i,
$$

where $n_i = 1$ means that site $i$ is protonated and $n_i = 0$ means that it is deprotonated. The number of
titratable sites $N_\text{sites}$ is fixed. Each entry records whether a site is occupied by a proton, so within
this ensemble $\mathbf{n}$ is equivalent to an occupancy vector. The literature uses both names for it.

Each vector $\mathbf{n}$ labels a region $\Omega_\mathbf{n}$ of the proton configuration space. The region
contains the proton coordinates that are consistent with this pattern of occupancies. The regions are disjoint
($\Omega_\mathbf{n} \cap \Omega_{\mathbf{n}'} = \varnothing$ for $\mathbf{n} \neq \mathbf{n}'$). They are also
complete, which means that their union is the whole space. Every proton configuration therefore belongs to
exactly one protonation state, and no proton exists outside this mapping.

In this construction, a *site* is a single position that can bind a proton, which is why $n_i$ is binary. A
titratable residue can have more than one site. Histidine has two, the $\delta$ and $\varepsilon$ nitrogens of
its ring. They have different reference $\mathrm{p}K_a$ values and therefore enter as two independent entries.
In the doubly protonated form, both entries are one. A carboxylate has a single binding position, although the
force field can place its one bound proton in several ways.

The moves that are described under {doc}`move selection <move-selection>` combine the binding positions of a
residue again and propose changes residue by residue. That page also treats the several placements of one
proton, which it calls the microstate degeneracy. In every acceptance expression of the following pages,
however, the index $i$ runs over binding positions, and each position has one $\mathrm{p}K_a$ and one reference
free energy.

The total number of titratable sites is fixed, while the numbers of protonated and deprotonated sites fluctuate.
The ensemble is therefore a *semi-grand* ensemble, denoted $(\Delta\mu, V, T)$. The conjugate variable is not an
absolute chemical potential but the difference between the two forms of a site,
$\Delta\mu = \mu_\mathrm{AH} - \mu_{\mathrm{A}^-}$. The last section of this page shows that this difference is
the proton chemical potential $\mu_{\mathrm{H}^+}$ that appears above.

## Integrating out the proton coordinates

The regions partition the space, so the integral over the proton coordinates splits into a sum over protonation
states,

$$
\int d\mathbf{R} = \sum_{\mathbf{n}} \int_{\Omega_\mathbf{n}} d\mathbf{R},
$$

and we can integrate the proton degrees of freedom out of each region. This defines an effective, constrained
free energy $U(\psi,\mathbf{X},\mathbf{n})$, which is a potential of mean force over the proton coordinates,

$$
e^{-\beta U(\psi,\mathbf{X},\mathbf{n})} \equiv \int_{\Omega_\mathbf{n}} d\mathbf{R}\;
\frac{1}{N_{\mathrm{H}^+}!}\, e^{-\beta U(\psi,\mathbf{X},\mathbf{R})}.
$$

The factor $1/N_{\mathrm{H}^+}!$ for indistinguishable particles is absorbed into this definition. Protons
remain indistinguishable even when they are confined to discrete sites, and the factorial corrects for
exchanging them between occupied sites.

The integrals over the momenta contribute thermal de Broglie factors to these configurational integrals. The
factors are the same for every protonation state, because they depend only on the masses and the constraints. A
titratable proton keeps both when it becomes a dummy atom. The kinetic prefactors therefore cancel exactly in
every ratio, and we leave them out everywhere. For the same reason, the reference free energy of the following
pages has no kinetic contribution. Only the potential energy $U$ changes with the state. This concerns the
charges, and in a force field such as `ff19sb` also some Lennard-Jones and bonded parameters.

We now insert this definition into the partition function and use $N_{\mathrm{H}^+} = \sum_i n_i$ to factor the
weight of the chemical potential over the sites. The semi-grand partition function becomes a sum over
protonation states alone,

$$
\Xi = \sum_{\mathbf{n}} \int d\psi\,d\mathbf{X}\; e^{-\beta U(\psi,\mathbf{X},\mathbf{n})}
\prod_{i} e^{\beta\mu_{\mathrm{H}^+} n_i}.
$$

The product over the sites is exact and not a mean-field factorization. It is equal to
$e^{\beta\mu_{\mathrm{H}^+}\sum_i n_i}$, whose exponent is linear in the occupancies. Every coupling between
sites is therefore still contained in the effective free energy $U(\psi,\mathbf{X},\mathbf{n})$.

The explicit proton coordinates have now disappeared. A protonation state is given by the protonation state
vector $\mathbf{n}$, and the probability density is

$$
P(\psi,\mathbf{X},\mathbf{n}) = \frac{1}{\Xi}\, e^{-\beta U(\psi,\mathbf{X},\mathbf{n})}
\prod_i e^{\beta\mu_{\mathrm{H}^+} n_i}.
$$

## The proton chemical potential and constant pH

We still have to relate the semi-grand variable $\Delta\mu$ to a measurable quantity. The dissociation

$$
\mathrm{AH} \rightleftharpoons \mathrm{A}^- + \mathrm{H}^+
$$

is the ordinary acid-base equilibrium of the titratable group. At equilibrium, the chemical potentials of the
two forms of the site and of the released proton balance,
$\mu_\mathrm{AH} = \mu_{\mathrm{A}^-} + \mu_{\mathrm{H}^+}$. The change in chemical potential upon protonation
is therefore exactly the proton chemical potential,

$$
\Delta\mu = \mu_\mathrm{AH} - \mu_{\mathrm{A}^-} = \mu_{\mathrm{H}^+}.
$$

The proton chemical potential, in turn, is set by the pH of the solution. With the definition
$\mathrm{pH} = -\log_{10} a_{\mathrm{H}^+}$, where $a_{\mathrm{H}^+}$ is the proton activity, it is

$$
\mu_{\mathrm{H}^+} = \mu^\circ_{\mathrm{H}^+} - k_\mathrm{B}T \ln 10\; \mathrm{pH},
$$

so the choice of a pH fixes the single thermodynamic variable of the ensemble. This makes it a *constant-pH*
ensemble. The distribution over the protonation states is controlled entirely by the pH of the solution, through
$\mu_{\mathrm{H}^+}$. A simulation that samples the ensemble at a fixed pH is therefore constant-pH molecular
dynamics by construction.

For each fixed $\mathbf{n}$, the system is an ordinary $NVT$ ensemble with its own distribution of
conformations. The simulation moves between these ensembles when the occupancies change. The page on the
{doc}`acceptance criterion <acceptance-criterion>` derives the rule for these moves. It also replaces the
standard-state chemical potential $\mu^\circ_{\mathrm{H}^+}$ with the $\mathrm{p}K_a$, which is known from
experiment.

```{seealso}
In the code, the protonation state vector $\mathbf{n}$ is represented by the
{class}`~protonica.titration_data.TitrationSite` objects, and each $n_i$ is the occupancy of one site. The
module {mod}`protonica.titration` samples $\mathbf{n}$ at fixed $\mu_{\mathrm{H}^+}$. The rule that sets the
populations of the states is derived in the {doc}`acceptance criterion <acceptance-criterion>`.
```

# The semi-grand ensemble of protons

In a classical force field the chemical bonds are harmonic, so bonds neither form nor break during a
simulation. Every titratable group is therefore locked into whichever protonation state it was assigned
at the outset. Because a titratable group held near its $\mathrm{p}K_a$ populates both its protonated and
its deprotonated form, reproducing an experimental pH requires more than a single fixed assignment.
What is required instead is an ensemble in which protons are free to leave and rejoin the solute,
exchanged with a reservoir held at a fixed chemical potential.

## From the grand canonical ensemble

Consider a system of three species, each able to exchange with a reservoir: the solute (coordinates
$\psi$, number $N_s$), the solvent (coordinates $\mathbf{X}$, number $N_w$), and the protons
(coordinates $\mathbf{R}$, number $N_{\mathrm{H}^+}$). The grand canonical partition function is

$$
\begin{aligned}
\Omega(\mu_s,\mu_w,\mu_{\mathrm{H}^+},V,T) = {} & \sum_{N_s,N_w,N_{\mathrm{H}^+}} \frac{1}{N_s!\,N_w!\,N_{\mathrm{H}^+}!}
\int d\psi \int d\mathbf{X} \int d\mathbf{R} \\
& \times e^{-\beta U(\psi,\mathbf{X},\mathbf{R}) + \beta\mu_s N_s + \beta\mu_w N_w + \beta\mu_{\mathrm{H}^+} N_{\mathrm{H}^+}},
\end{aligned}
$$

in which $\beta = 1/k_\mathrm{B}T$ is the inverse temperature, a convention kept throughout the theory
section. This ensemble allows the number of every species to fluctuate and carries the protons as
explicit particles. Neither feature is convenient for a molecular simulation. The solute and solvent counts
should remain fixed, and explicit protons would have to form and break covalent bonds, which the force
field cannot represent.

## The protonation state vector

We therefore fix the solute and solvent numbers and retain only the proton chemical potential as a free
variable. This defines the semi-grand canonical ensemble,

$$
\Xi(\mu_{\mathrm{H}^+}; N_s, N_w, V, T) = \sum_{N_{\mathrm{H}^+}} \int d\psi\,d\mathbf{X}\,d\mathbf{R}\;
\frac{1}{N_{\mathrm{H}^+}!}\, e^{-\beta U(\psi,\mathbf{X},\mathbf{R}) + \beta\mu_{\mathrm{H}^+} N_{\mathrm{H}^+}}.
$$

The explicit protons are removed by replacing their coordinates with site occupancies. We introduce the
protonation state vector

$$
\mathbf{n} = \{n_i\}_{i=1}^{N_\text{sites}}, \qquad n_i \in \{0,1\}, \qquad
N_{\mathrm{H}^+} = \sum_{i=1}^{N_\text{sites}} n_i,
$$

in which $n_i = 1$ marks site $i$ as protonated and $n_i = 0$ as deprotonated, with the number of
titratable sites $N_\text{sites}$ held fixed. Because each entry records whether a site is occupied by a
proton, $\mathbf{n}$ is within this ensemble equivalent to an occupancy vector, and the two names are
used interchangeably in the literature. Each vector $\mathbf{n}$ labels a region
$\Omega_\mathbf{n}$ of proton configuration space, namely the proton coordinates consistent with that
pattern of occupancies. These regions are disjoint ($\Omega_\mathbf{n} \cap \Omega_{\mathbf{n}'} =
\varnothing$ for $\mathbf{n} \neq \mathbf{n}'$) and complete, in the sense that their union is the whole
space. Consequently every proton configuration maps to exactly one protonation state, and no proton
exists outside this mapping.

A *site* in this construction is a single proton-binding position, which is what makes $n_i$ binary, and
a titratable residue need not present exactly one. Histidine presents two, its $\delta$ and
$\varepsilon$ ring nitrogens, which carry different reference $\mathrm{p}K_a$ values and therefore enter
as two independent entries, with the doubly protonated form having both set to one. A carboxylate
presents a single binding position, although the force field may place its one bound proton in any of
several equivalent positions. The moves of {doc}`move selection <move-selection>` gather the binding
positions of a residue back together and propose changes residue by residue, calling that second
multiplicity the microstate degeneracy, but the index $i$ in every acceptance expression of the
following pages runs over binding positions, one $\mathrm{p}K_a$ and one reference free energy apiece.

The total number of titratable sites is fixed while their protonated and deprotonated composition
fluctuates, so this is properly a *semi-grand* ensemble, denoted $(\Delta\mu, V, T)$. The conjugate
variable is not an absolute chemical potential but the difference between the two site forms,
$\Delta\mu = \mu_\mathrm{AH} - \mu_{\mathrm{A}^-}$, which the final section identifies with the proton
chemical potential $\mu_{\mathrm{H}^+}$ already appearing above.

## Integrating out the proton coordinates

Because the regions partition the space, the integral over proton coordinates splits into a sum over
protonation states,

$$
\int d\mathbf{R} = \sum_{\mathbf{n}} \int_{\Omega_\mathbf{n}} d\mathbf{R},
$$

and we define an effective, constrained free energy $U(\psi,\mathbf{X},\mathbf{n})$, a potential of mean
force over the proton coordinates, by integrating the proton degrees of freedom out of each region,

$$
e^{-\beta U(\psi,\mathbf{X},\mathbf{n})} \equiv \int_{\Omega_\mathbf{n}} d\mathbf{R}\;
\frac{1}{N_{\mathrm{H}^+}!}\, e^{-\beta U(\psi,\mathbf{X},\mathbf{R})}.
$$

The indistinguishability factor $1/N_{\mathrm{H}^+}!$ is absorbed into this definition. Protons remain
fundamentally indistinguishable even once confined to discrete sites, and the factorial corrects for
swapping them between occupied sites.

The momentum integrations underlying these configurational integrals contribute thermal de Broglie
factors, but these factors are identical for every protonation state: they depend on the masses and the
constraints alone, and a titratable proton keeps both when it becomes a dummy atom. The kinetic
prefactors therefore cancel exactly in every ratio and are dropped throughout. This is also the reason
the reference free energy of the following pages carries no kinetic contribution. What does change with
the state belongs to the potential energy $U$: the charges, and in a force field such as `ff19sb` some
Lennard-Jones and bonded parameters too.

Substituting back, and using $N_{\mathrm{H}^+} = \sum_i n_i$ to factor the chemical-potential weight
over sites, the semi-grand partition function becomes a sum over protonation states alone,

$$
\Xi = \sum_{\mathbf{n}} \int d\psi\,d\mathbf{X}\; e^{-\beta U(\psi,\mathbf{X},\mathbf{n})}
\prod_{i} e^{\beta\mu_{\mathrm{H}^+} n_i}.
$$

The product over sites is exact rather than a mean-field factorization. It is simply
$e^{\beta\mu_{\mathrm{H}^+}\sum_i n_i}$, which is linear in the occupancies, so every site-site coupling
is retained in the effective free energy $U(\psi,\mathbf{X},\mathbf{n})$.

The explicit proton coordinates are now absent. A protonation state is the protonation state vector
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

is the ordinary acid-base equilibrium of the titratable group. At equilibrium the chemical potentials of
the two site forms and the released proton therefore balance,
$\mu_\mathrm{AH} = \mu_{\mathrm{A}^-} + \mu_{\mathrm{H}^+}$. The change in chemical potential upon
protonation is consequently exactly the proton chemical potential,

$$
\Delta\mu = \mu_\mathrm{AH} - \mu_{\mathrm{A}^-} = \mu_{\mathrm{H}^+}.
$$

The proton chemical potential is in turn set by the solution pH. Writing the proton activity as
$\mathrm{pH} = -\log_{10} a_{\mathrm{H}^+}$,

$$
\mu_{\mathrm{H}^+} = \mu^\circ_{\mathrm{H}^+} - k_\mathrm{B}T \ln 10\; \mathrm{pH},
$$

so that choosing a pH fixes the single thermodynamic variable of the ensemble. This is what makes it a
*constant-pH* ensemble. The distribution over protonation states is controlled entirely by the solution
pH through $\mu_{\mathrm{H}^+}$, and a simulation that samples the ensemble at a fixed pH is by
construction constant-pH molecular dynamics. Each fixed $\mathbf{n}$ is an ordinary $NVT$ ensemble with
its own conformational distribution, and the simulation moves between these ensembles as the occupancies
change. The {doc}`acceptance criterion <acceptance-criterion>` derives the rule that generates those
moves, and in doing so replaces the standard-state $\mu^\circ_{\mathrm{H}^+}$ with the experimentally
anchored $\mathrm{p}K_a$.

```{seealso}
The protonation state vector $\mathbf{n}$ is realized site by site as the
{class}`~protonica.titration_data.TitrationSite` objects (each $n_i$ an occupancy of one site), and the
sampling of $\mathbf{n}$ at fixed $\mu_{\mathrm{H}^+}$ is driven by {mod}`protonica.titration`. The rule
that sets the state populations is derived in the {doc}`acceptance criterion <acceptance-criterion>`.
```

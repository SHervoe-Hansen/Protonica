# Delivering the switch: parameter offsets

The {doc}`NCMC switch <ncmc-switching>` introduces a switching parameter $\lambda$ that carries the
titrating atoms' nonbonded parameters from their old-state values to their new-state values, and
accumulates the work done by each parameter update. It says nothing about how that update reaches
the molecular dynamics engine, which is the subject of this page. The delivery merits separate
treatment for two reasons. First, it is where nearly all of the switch's bookkeeping overhead
formerly resided. Second, the work estimator is valid only if the delivery reproduces the two
endpoints exactly and interpolates linearly between them.

## The direct route, and what it costs

The obvious implementation writes the interpolated parameters into the `NonbondedForce` and pushes them
to the running context once per segment:

```python
for atom in titrating_atoms:                                     # write the interpolated values
    nonbonded.setParticleParameters(atom.index, charge, sigma, epsilon)
nonbonded.updateParametersInContext(context)                     # once per segment
```

This is correct, and it is the approach taken by the constant-pH reference implementations. However,
`updateParametersInContext` is expensive out of all proportion to the handful of charges that actually
change. Each call re-uploads the complete base-parameter arrays to the device, recomputes the
Lennard-Jones long-range dispersion correction on the host, and invalidates the molecule bookkeeping,
which may reorder atoms and rebuild the neighbor list. The profiling in the OpenMM feature request that
introduced parameter offsets (issue #1980) attributed roughly 30% of a constant-pH NCMC move to this
call. A switch is several hundred segments long, so that cost is incurred several hundred times per
attempted titration.

## Parameter offsets

OpenMM provides a second route. A global parameter can be attached to a particle or to an exception
with a fixed offset scale, after which the effective parameters become an affine function of the global
parameters. Writing $\boldsymbol\lambda = (\lambda_1, \dots, \lambda_L)$ for the global values and
$c_{i,k}$ for the fixed scale of global $k$ on particle $i$, each effective parameter $\theta_i$, being
a charge, a sigma, or an epsilon, is

$$
\theta_i(\boldsymbol\lambda) = \theta_i^\text{base} + \sum_k \lambda_k\, c_{i,k},
$$

or, stacking every particle and exception into a single vector,
$\boldsymbol\theta(\boldsymbol\lambda) = \boldsymbol\theta^\text{base} + C\,\boldsymbol\lambda$. The
offset matrix $C$ is registered once, before the context is created, and is never modified thereafter.
Driving the switch is then only a matter of moving $\boldsymbol\lambda$, which requires a call to
`Context.setParameter`: a host-side check over the globals, a small upload of their values, and a device
kernel that recomputes the effective parameters. There is no base-parameter upload, no dispersion
recompute, and no molecule invalidation.

## Why the delivery is exact

The affine structure is what makes this more than an optimization. For any two global settings
$\boldsymbol\lambda$ and $\boldsymbol\lambda'$ and any $t \in [0,1]$,

$$
\boldsymbol\theta\big((1-t)\,\boldsymbol\lambda + t\,\boldsymbol\lambda'\big)
= \boldsymbol\theta^\text{base} + C\big((1-t)\,\boldsymbol\lambda + t\,\boldsymbol\lambda'\big)
= (1-t)\,\boldsymbol\theta(\boldsymbol\lambda) + t\,\boldsymbol\theta(\boldsymbol\lambda').
$$

A straight line in global-parameter space is therefore *exact* linear interpolation of every particle
and exception parameter, and it reproduces both endpoints exactly at $t = 0$ and $t = 1$. That is
precisely the protocol assumed by the work sum of the {doc}`NCMC switch <ncmc-switching>`. The offset
route is consequently not an approximation of the direct one, since it computes the same $\lambda$ path
by a different mechanism. All that is required is one setting $\mathbf{e}_s$ of the globals for each
protonation state $s$ whose image $\boldsymbol\theta(\mathbf{e}_s)$ is that state's exact parameters.

## One global per extra state

The encoding that supplies those settings, and the single idea that makes fixed offsets sufficient for
multi-state residues, is to use one global parameter per *extra* state of a site rather than one global
per site. Choose a reference state $r$, which Protonica takes to be state 0 of each site, and set the
force's base parameters to that state, so that $\boldsymbol\theta^\text{base} = \boldsymbol\theta_r$.
For every other state $s$, add one global $\lambda_s$ carrying the offset
$\boldsymbol\theta_s - \boldsymbol\theta_r$ on every changing atom and every switchable scaled 1-4
exception. Then

$$
\boldsymbol\theta(\boldsymbol\lambda)
= \boldsymbol\theta_r + \sum_{s \neq r} \lambda_s \big( \boldsymbol\theta_s - \boldsymbol\theta_r \big),
$$

so that the reference state corresponds to all globals at zero, $\mathbf{e}_r = \mathbf{0}$, and state
$s$ corresponds to $\mathbf{e}_s$, the setting with $\lambda_s = 1$ and the site's other globals at
zero. A site with $S$ states uses $S - 1$ globals, and its states occupy the vertices of a simplex in
that global space.

| Residue           | States                                        | Globals ($S-1$) |
|-------------------|-----------------------------------------------|-----------------|
| Cys, Tyr, Lys     | 2                                             | 1               |
| His               | 3 (HIP and the two neutral tautomers)         | 2               |
| Asp, Glu          | 5 (deprotonated and 4 protonated microstates) | 4               |

The two-state residues are simply the smallest instance of the scheme, so no part of the code has to
special-case the number of states.

## The switch as a walk on the simplex

```{figure} ../_static/parameter-offset-simplex.svg
:alt: A two-state site is a line segment with the reference state at one end, and a three-state histidine is a triangle whose vertices are HIP, HID and HIE, with each switch walking one edge.
:width: 100%

Protonation states are the vertices of a simplex in global-parameter space. The reference state (state
0) sits at the origin, where every one of the site's globals is zero. A switch between any two states is
a straight-line walk along the edge joining their vertices, which by the affine property is exact linear
interpolation of the underlying charges and 1-4 exceptions.
```

Because the vertices are the states, the geometry classifies the transitions. Switches to or from the
reference state ramp a single global from 0 to 1 or back. This covers every two-state residue and every
carboxylate move between the deprotonated form and one of its protonated microstates. Switches between
two non-reference states instead cross-fade two globals, with $\lambda_s$ ramping from 1 to 0 while
$\lambda_u$ ramps from 0 to 1, and the midpoint is the exact blend
$\tfrac12 \boldsymbol\theta_s + \tfrac12 \boldsymbol\theta_u$. A
histidine tautomer interconversion and a carboxylate microstate swap are both of this kind. A
proton-transfer move is two such walks performed at once, with the donor traversing its edge and the
acceptor traversing its edge, each in its own site's globals.

## Two consequences of the encoding

The first concerns how a protonation state is read back.

```{warning}
Under offsets the live state is $\boldsymbol\theta^\text{base} + C\boldsymbol\lambda$, and the base
parameters remain pinned at the
reference state for the whole run. `getParticleParameters` and `getExceptionParameters` therefore
return the *reference* state rather than the state the system currently occupies, whatever switches
have taken place. Read the current state from the global parameters through `Context.getParameter`, or
reconstruct it as the base plus the sum of the active offsets. This is the most common source of
confusion when working on the code, and the test suite carries a helper for it
(`protonica/tests/_offset_reads.py`).
```

The second is that a long-standing workaround becomes unnecessary. OpenMM freezes the partition of
exceptions into excluded and non-excluded at context creation, and an exception that is zero in both
chargeProd and epsilon is locked as a pure exclusion for the lifetime of the context. A carboxylate
dummy proton has exactly this form in the deprotonated state and a nonzero 1-4 term once protonated, so
the partition would forbid ever switching it on. Earlier versions seeded the partition with nonzero
values before creating the context and corrected them afterwards. Offsets remove that requirement,
because OpenMM keeps an exception in the non-excluded set if its base parameters are nonzero *or* it
carries any offset. Every switchable 1-4 exception carries one by construction, so it remains live even
when its reference-state value is exactly zero.

## What offsets do and do not carry

The device kernel recomputes the effective parameters on every step, and with them the Ewald self-energy
and the neutralizing-plasma term that a net-charge change requires under PME. Changing net charge
through offsets is therefore handled correctly, which matters because a titration is precisely such a
change (see {doc}`../guide/net-charge` for the convention and its consequences).

The one term OpenMM does not recompute from offsets is the Lennard-Jones long-range dispersion
correction, which is evaluated once from the base parameters. This omission is immaterial for the
shipped model, in which protonation changes only charge and never sigma or epsilon. The correction is
then identical in every state and cancels from every energy difference, from every work increment, and
hence from the acceptance. A future model that made the Lennard-Jones parameters state-dependent would
need to disable the correction on the offset path.

## Practical consequences

The saving per segment is fixed, because it removes one parameter re-upload, so the benefit is largest
when the propagation per segment is short and the re-upload dominates. Measured on CUDA with solvated
hen egg-white lysozyme (23084 atoms, 19 titratable sites), the switch is 3.9 times faster with no
propagation and 2.5 times faster at one MD step per segment. At the default of 50 steps per segment the
molecular dynamics dominates the cost, so the same fixed saving should amount to only a few percent of
the switch, although that regime was not measured directly. The speedup grows with system size, as
expected from a cost proportional to the particle count.

What remains, once the re-upload is gone, is not bookkeeping at all: it is three force/energy
evaluations per segment. Two of them are the potential energies the work increment is built from, whose
forces the switch then throws away, and the third is the first velocity kick of the propagation, which
cannot reuse the forces from the previous segment because the parameter change invalidated them. The
Python side of a segment, by contrast, measures about 5 microseconds against a segment cost of 31
milliseconds. Those three evaluations are what the
[on-device switch](#running-the-switch-inside-the-integrator) removes.

## The encoding also fixes the shape of $U(\lambda)$

The affine structure has a second consequence, which is about the switch rather than its delivery. The
Coulomb energy is *bilinear* in the charges, and under offsets the charges are affine in
$\boldsymbol\lambda$, so at fixed coordinates the potential energy along a switch edge is exactly a
quadratic polynomial,

$$
U(\lambda) = A(\mathbf{x}) + B(\mathbf{x})\,\lambda + C(\mathbf{x})\,\lambda^2 .
$$

This holds for every term a protonation change touches, the real-space Coulomb sum, the PME reciprocal
sum, the Ewald self-energy, the exclusion corrections, and the neutralizing-plasma term, because each is
a quadratic form in the charges. It relies on protonation changing only charge: were sigma or epsilon
$\lambda$-dependent, the Lennard-Jones terms would make $U$ a degree-13 polynomial instead. In the
shipped model no state of any site differs from its reference in sigma or epsilon, for particles or for
1-4 exceptions, so the quadratic form is exact and measurably so: a quadratic fit to $U(\lambda)$ on
solvated lysozyme leaves a residual of $10^{-4}$ kJ/mol, which is mixed-precision noise.

The corollary is that the work of one segment of width $d$ is exactly $d\,U'(\lambda) + d^2 C$, so the
price of a coarse $\lambda$ grid is $O(1/M)$ in the number of segments $M$ and nothing else about the
split enters. The $\lambda$ grid therefore stops mattering once $M$ is large, and a perturbation step
being cheap does *not* mean a switch should be divided into ever more segments. Measured across 4000
switches on solvated lysozyme and on a model compound (`dev/protocol_scan/`), the excess is about
$170\ \mathrm{kJ/mol}\,/\,M$ — the same in both, although their values of $C$ differ 3.4-fold, so the
$d^2C$ term sets the scale but the surviving contribution is the discretization error of the
$d\,U'(\lambda)$ sum along the trajectory. That is $0.2\,k_\mathrm{B}T$ at the default of 400 segments
and reaches $1\,k_\mathrm{B}T$ only around $M \approx 70$: keep a few hundred segments and spend any
further budget on propagation instead.

## Running the switch inside the integrator

The three surplus evaluations can be removed, but only by moving the whole segment into the NCMC
propagator's own program, where the energies the work needs are the force evaluations the propagation
performs. Building the compound integrator with the titration sites and the propagation length,

```python
integrator = createCpHMDIntegrator(titration_sites=sites, steps_per_segment=50)
```

gives a propagator that carries one whole segment per `step()`: it reads $U(\lambda_k, \mathbf{x}_k)$,
advances every switching global, reads $U(\lambda_{k+1}, \mathbf{x}_k)$, accumulates the difference as
work, and propagates. A switch is then a single `step(n_segments)` call. The first energy read is free
because the previous segment's last force evaluation already computed it, and the second is the
evaluation the first velocity kick needs anyway, so the work accumulation and the $\lambda$ advance cost
nothing: measured on solvated lysozyme the switch runs at 617 microseconds per MD step against 611 for
the bare velocity-Verlet propagator.

Two details of that program are load-bearing rather than incidental, and both are documented at
{func}`protonica.integrator._createNCMCPropagator`. The propagation is *written out*
`steps_per_segment` times rather than looped, because OpenMM decides per program step whether a force
evaluation must also compute the energy and errs on the side of computing both whenever any path from
that step reaches an `energy` read, including the path that wraps into the next call; a program holding
a single propagation step therefore computes the energy on every step and gives back the entire saving.
And the protocol coordinate is `ncmc_index/ncmc_nseg` rather than an accumulated sum, so the last
segment lands on $\lambda = 1$ exactly and the globals reach the target vertex to the last bit.

Because the program is built around a specific `steps_per_segment` and a specific set of globals, the
propagator is tied to one protocol and one system; {class}`~protonica.cphsimulation.CpHSimulation`
checks the fit when it is constructed. Omitting either argument gives the plain propagator and the
segment-by-segment Python loop, which is what a caller-supplied `CompoundIntegrator` gets.

Measured on CUDA, one single-site switch on solvated lysozyme, against the host-driven path:

| MD steps per segment | speedup      |
|---------------------:|-------------:|
| 0                    | 2.5x         |
| 1                    | 1.9x         |
| 2                    | 1.6x         |
| 5                    | 1.3x         |
| 20                   | 1.1x         |
| 50 (the default)     | 1.02 to 1.06x |

The gain is largest exactly where the surplus evaluations are a large fraction of a segment, and the
figures are the same on a 716-particle model compound as on a 20627-particle protein, since what is
being counted is force evaluations rather than particles. The saving is a fixed three evaluations per
segment against the `steps_per_segment` the propagation performs, so it should be
$3.4/(3.4 + \text{steps per segment})$ of the switch on any hardware; at the default that is 6%, and
the measured range reflects how hard a few percent is to resolve against clock variation on a
13-second switch rather than a real spread.

```{seealso}
The encoding is implemented by `ProtonationLambdas` in {mod}`protonica.offsets`, which registers the
globals and offsets at build time and returns the values that select a vertex (`set_state`,
`set_state_vector`) or a point along an edge (`interpolated`, or `edge` for the affine coefficients the
on-device switch replays). {mod}`protonica.cphsimulation` registers it before the context is created,
{mod}`protonica.protonation` uses it for discrete state changes, and {mod}`protonica.ncmc` drives it
along the switch, either segment by segment or through the propagator built by
{func}`~protonica.integrator.createCpHMDIntegrator`.
```

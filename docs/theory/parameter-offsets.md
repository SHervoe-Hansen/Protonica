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
for atom in titrating_atoms:                    # write the interpolated values
    nonbonded.setParticleParameters(atom.index, charge, sigma, epsilon)
nonbonded.updateParametersInContext(context)    # once per segment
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

```{raw} html
<figure class="align-center">
```
```{raw} html
:file: ../_static/parameter-offset-simplex.svg
```
```{raw} html
<figcaption>
<p>The protonation states of a site are the vertices of a simplex in the space of its global parameters, given in
parentheses. State 0, the reference, sits at the origin, where every one of the site's globals is zero. A switch
between any two states is a straight walk along the edge that joins them, which by the affine property is an exact
linear interpolation of the charges and 1-4 exceptions.</p>
</figcaption>
</figure>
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
correction. It is evaluated once, when the context is created, from the parameters of the states that the
sites start in. The states of `amber10-constph.xml` differ in charge alone, so the correction is identical in
every state and cancels from every energy difference, from every work increment, and hence from the
acceptance. In `ff19SB-constph.xml` a few atoms change sigma or epsilon as well, and the correction stays that of
the initial states. It is then off by at most 0.05 kJ/mol per site at a 0.9 nm cutoff, and the calibration of the
reference energies is off by the same amount (see {doc}`ff19sb-parameters`).

Offsets carry nonbonded parameters only. Where the states differ in bonded terms too, as those of ff19SB do,
{mod}`protonica.stateterms` puts these terms into custom forces that read the same globals, so that one setting of
$\boldsymbol\lambda$ moves everything that depends on the protonation state.

## Practical consequences

The saving per segment is fixed, because it removes one parameter re-upload, so the benefit is largest
when the propagation per segment is short and the re-upload dominates. Measured on CUDA with solvated
hen egg-white lysozyme (23084 atoms at 1.2 nm padding, 19 titratable sites), the switch is 3.9 times
faster with no propagation and 2.5 times faster at one MD step per segment. At the default of 50 steps
per segment the molecular dynamics dominates the cost, so the same fixed saving should amount to only
a few percent of the switch, although that regime was not measured directly. The speedup grows with
system size, as expected from a cost proportional to the particle count.

What remains, once the re-upload is gone, is not bookkeeping at all: it is three force/energy
evaluations per segment. Two of them are the potential energies the work increment is built from, whose
forces the switch then throws away, and the third is the first velocity kick of the propagation that
follows the perturbation, which cannot reuse the forces from before it because the parameter change
invalidated them. The
Python side of a segment, by contrast, measures about 5 microseconds against a segment cost of 31
milliseconds. Those three evaluations are what
[fusing the segment into the propagator](#fusing-the-segment-into-the-propagator) removes.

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
a quadratic form in the charges. It relies on protonation changing only charge, as it does in
`amber10-constph.xml`: no state of any site differs from its reference in sigma or epsilon, for particles or for
1-4 exceptions, so the quadratic form is exact and measurably so. A quadratic fit to $U(\lambda)$ on
solvated lysozyme leaves a residual of $10^{-4}$ kJ/mol, which is mixed-precision noise.

With `ff19SB-constph.xml` the Lennard-Jones and bonded parameters of a few atoms change too, and $U$ is a polynomial
of higher degree. It stays close to a parabola: in solvated model compounds the largest distance from one along an
edge is 0.4 kJ/mol for aspartate and 0.05 kJ/mol for histidine, cysteine and lysine.

(segments-of-a-switch)=
**How many segments a switch needs.** The work of one segment of width $d$ is $d\,U'(\lambda) + d^2 C$, so the
price of a coarse $\lambda$ grid is $O(1/M)$ in the number of segments $M$ and nothing else about the
split enters. The $\lambda$ grid therefore stops mattering once $M$ is large, and a perturbation step
being cheap does *not* mean a switch should be divided into ever more segments. Measured across 4000
switches on a 20627-atom build of the same protein and on a model compound, with the solute held fixed, the
excess is about $170\ \mathrm{kJ/mol}\,/\,M$, and the same in both although their values of $C$ differ
3.4-fold, so the $d^2C$ term sets the scale while the surviving contribution is the discretization
error of the $d\,U'(\lambda)$ sum along the trajectory. That is $0.2\,k_\mathrm{B}T$ at the default of
400 segments and reaches $1\,k_\mathrm{B}T$ only around $M \approx 70$, which makes the number of
segments a floor to clear rather than a quantity to tune. At 10 segments the switch dissipates 18 kJ/mol
more. Above about 400 there is nothing left to gain: every split from 1 to 250 MD steps per segment gave
the same work and the same acceptance.

A finer split costs, however. In that scan each segment carried two force evaluations with their energies, together
about the price of one MD step: 615 microseconds against 625 on solvated lysozyme, and 280 against 275 on the model
compound. A switch is then priced at its MD steps plus its segments. At the default this adds 2 %, 400 segments
beside 20 000 MD steps. The same 40 ps divided into 20 000 perturbations of one MD step each, the arrangement of Chen
and Roux, cost about twice as much for the same acceptance. In the other direction, 80 perturbations of 250 steps save
1.6 %, while the dissipation of the coarse path rises from 0.17 to 0.86 $k_\mathrm{B}T$. The default lies between the
two, and what is left to choose is the length of the switch ({doc}`../guide/titration-settings`). (The program of
[the next section](#fusing-the-segment-into-the-propagator) removes most of the price of a segment.)

## Fusing the segment into the propagator

Those three evaluations are a property of where the segment runs rather than of the delivery. Driven
from the host, the two energies the work increment needs are separate reads whose forces are then
discarded, and the propagation that follows cannot reuse them. Executed inside the switching
propagator's own program they are instead the evaluations the propagation performs anyway. A perturbation
at the coordinates $\mathbf{x}$ reads $U(\lambda_k, \mathbf{x})$, which the last force evaluation of the
propagation before it already computed, advances every switching global, reads
$U(\lambda_{k+1}, \mathbf{x})$, which is the evaluation that the first velocity kick of the propagation after it
requires, and accumulates the difference. (That holds in the middle of a segment, where the default order has the
perturbation, as well as at its start.) The work accumulation and
the $\lambda$ advance then cost nothing measurable, and a switch costs what its own dynamics costs:
measured on solvated lysozyme it runs at 617 microseconds per MD step against 611 for the bare
velocity-Verlet propagator.

Generality over sites needs no per-move rebuild, and for the same reason that makes the delivery exact.
Every global's path along an edge is affine in the protocol coordinate, so two coefficients per global
specify any move whatever, and the program can be fixed once when the integrator is built. The
coordinate itself is taken as $k/M$ rather than accumulated by addition, so the last segment lands on
$\lambda = 1$ exactly and the globals reach the target vertex to the last bit. The remaining details of
that program, in particular why its propagation is written out rather than looped, are load-bearing and
documented at `_createNCMCPropagator` in {mod}`protonica.integrator`.

This is an arrangement rather than a method. Both routes run the same protocol and accumulate the same
work, and with the propagation off the fused route accumulates it the more accurately of the two, since
consecutive segments reuse one cached energy instead of rounding two. What it saves is three
evaluations against the MD steps the propagation performs, so it is worth most where a segment is
cheapest: measured on CUDA against the host-driven route, 2.5 times with no propagation,
1.9 at one MD step per segment, 1.3 at five, and a few percent at the default of fifty, where the
molecular dynamics is nearly the whole cost.

Because the program is written for one protocol and one set of sites, it can only be built once both
are known, which is when the simulation is constructed rather than when the caller builds the
integrator. {class}`~protonica.cphsimulation.CpHSimulation` therefore rebuilds the propagator it is
given, and the switch runs this way whether or not the caller knew to ask (see
{doc}`../guide/titration-settings`).

A System with virtual sites, such as a four-site water (OPC, TIP4P-Ew), needs the program written
differently on the Reference and CPU platforms. Their `CustomIntegrator` places virtual sites only at
the end of each `step()` call, so every force evaluation after the first drift of a fused segment would
see the M sites, which carry those waters' negative charge, where their parent atoms were at the start
of the call; switches in OPC ended in NaN coordinates within a segment. For such a System on those
platforms, or on an unnamed one, the propagator takes one MD step per call, with every force evaluated
before the call's only drift (the closing half-kick of each velocity-Verlet step moves to the start of
the next call), so a switch of $M$ segments of $n$ steps is $Mn + 1$ calls running the same arithmetic in
the same order. The GPU platforms place virtual sites whenever the program applies constraints, so they
keep the fused segment.

```{seealso}
The encoding is implemented by `ProtonationLambdas` in {mod}`protonica.offsets`, which registers the
globals and offsets at build time and returns the values that select a vertex (`setState`,
`setStateVector`) or a point along an edge (`interpolated`, or `edge` for the affine coefficients the
on-device switch replays). {mod}`protonica.cphsimulation` registers it before the context is created,
{mod}`protonica.protonation` uses it for discrete state changes, and {mod}`protonica.ncmc` drives it
along the switch, either segment by segment or through the propagator built by
{func}`~protonica.integrator.createCpHMDIntegrator`.
```

# Delivering the switch: parameter offsets

The {doc}`NCMC switch <ncmc-switching>` uses a switching parameter $\lambda$ that takes the nonbonded parameters
of the titrating atoms from their old-state values to their new-state values. It accumulates the work done by
each parameter update. This page describes how such an update reaches the molecular dynamics engine. The
delivery has a page of its own for two reasons. First, if it is done in the obvious way, it causes nearly all of
the bookkeeping overhead of a switch. Second, the work estimator is valid only if the delivery reproduces the
two endpoints exactly and interpolates linearly between them.

## The direct route, and what it costs

The obvious implementation writes the interpolated parameters into the `NonbondedForce` and sends them to the
running context once per segment:

```python
for atom in titrating_atoms:                    # set the interpolated values
    nonbonded.setParticleParameters(atom.index, charge, sigma, epsilon)
nonbonded.updateParametersInContext(context)    # once per segment
```

This is correct, and the reference implementations of constant-pH MD work in this way. However,
`updateParametersInContext` is very expensive compared with the small number of charges that actually change.
Each call uploads the complete arrays of the base parameters to the device again. It recomputes the long-range
dispersion correction of the Lennard-Jones potential on the host. It also invalidates the bookkeeping of the
molecules, which may reorder atoms and rebuild the neighbor list.

Parameter offsets were introduced in OpenMM after a feature request (issue #1980). According to the profiling in
this request, the call takes roughly 30 % of a constant-pH NCMC move. A switch is several hundred segments long,
so this cost occurs several hundred times per attempted titration.

## Parameter offsets

OpenMM provides a second route. A global parameter can be attached to a particle or to an exception with a fixed
offset scale. The effective parameters are then an affine function of the global parameters. We write
$\boldsymbol\lambda = (\lambda_1, \dots, \lambda_L)$ for the values of the globals and $c_{i,k}$ for the fixed
scale of global $k$ on particle $i$. Each effective parameter $\theta_i$, which is a charge, a sigma, or an
epsilon, is then

$$
\theta_i(\boldsymbol\lambda) = \theta_i^\text{base} + \sum_k \lambda_k\, c_{i,k},
$$

or, with every particle and exception stacked into a single vector,
$\boldsymbol\theta(\boldsymbol\lambda) = \boldsymbol\theta^\text{base} + C\,\boldsymbol\lambda$. The offset
matrix $C$ is registered once, before the context is created, and it is never modified afterwards. To drive the
switch, only $\boldsymbol\lambda$ has to change, and this requires only a call to `Context.setParameter`. OpenMM
then checks the globals on the host, uploads their values, and runs a device kernel that recomputes the
effective parameters. The base parameters are not uploaded, the dispersion correction is not recomputed, and the
molecules are not invalidated.

## Why the delivery is exact

The affine structure makes the second route more than an optimization. For any two settings $\boldsymbol\lambda$
and $\boldsymbol\lambda'$ of the globals and any $t \in [0,1]$,

$$
\boldsymbol\theta\big((1-t)\,\boldsymbol\lambda + t\,\boldsymbol\lambda'\big)
= \boldsymbol\theta^\text{base} + C\big((1-t)\,\boldsymbol\lambda + t\,\boldsymbol\lambda'\big)
= (1-t)\,\boldsymbol\theta(\boldsymbol\lambda) + t\,\boldsymbol\theta(\boldsymbol\lambda').
$$

A straight line in the space of the global parameters is therefore an *exact* linear interpolation of every
particle and exception parameter. It reproduces both endpoints exactly at $t = 0$ and $t = 1$. This is precisely
the protocol that the work sum of the {doc}`NCMC switch <ncmc-switching>` assumes. The offset route is therefore
not an approximation of the direct one. It computes the same $\lambda$ path with a different mechanism. It only
needs one setting $\mathbf{e}_s$ of the globals for each protonation state $s$, such that
$\boldsymbol\theta(\mathbf{e}_s)$ is exactly the set of parameters of that state.

## One global per extra state

These settings come from an encoding with one global parameter per *extra* state of a site, and not one global
per site. With this idea, fixed offsets are sufficient even for residues with more than two states. We choose a
reference state $r$, which is state 0 of each site in Protonica. The base parameters of the force are set to
this state, so that $\boldsymbol\theta^\text{base} = \boldsymbol\theta_r$. For every other state $s$, we add one
global $\lambda_s$. It has the offset $\boldsymbol\theta_s - \boldsymbol\theta_r$ on every atom that changes and
on every scaled 1-4 exception that can be switched. Then

$$
\boldsymbol\theta(\boldsymbol\lambda)
= \boldsymbol\theta_r + \sum_{s \neq r} \lambda_s \big( \boldsymbol\theta_s - \boldsymbol\theta_r \big),
$$

so the reference state corresponds to all globals at zero, $\mathbf{e}_r = \mathbf{0}$. State $s$ corresponds to
$\mathbf{e}_s$, the setting with $\lambda_s = 1$ and the other globals of the site at zero. A site with $S$
states uses $S - 1$ globals, and its states are the vertices of a simplex in the space of these globals.

| Residue           | States                                        | Globals ($S-1$) |
|-------------------|-----------------------------------------------|-----------------|
| Cys, Tyr, Lys     | 2                                             | 1               |
| His               | 3 (HIP and the two neutral tautomers)         | 2               |
| Asp, Glu          | 5 (deprotonated and 4 protonated microstates) | 4               |

The residues with two states are the smallest case of this scheme, so the code does not have to treat any number
of states as a special case.

## The switch as a walk on the simplex

```{raw} html
<figure class="align-center">
```
```{raw} html
:file: ../_static/parameter-offset-simplex.svg
```
```{raw} html
<figcaption>
<p>The protonation states of a site are the vertices of a simplex in the space of its global parameters. The values
of the globals are given in parentheses. State 0 is the reference and lies at the origin, where all globals of the
site are zero. A switch between any two states is a straight walk along the edge that joins them. By the affine
property, this is an exact linear interpolation of the charges and 1-4 exceptions.</p>
</figcaption>
</figure>
```

Because the vertices are the states, the geometry divides the transitions into two classes. A switch to or from
the reference state changes a single global from 0 to 1 or back. This covers every residue with two states, and
every move of a carboxylate between the deprotonated form and one of its protonated microstates. A switch
between two states that are not the reference changes two globals at the same time. While $\lambda_s$ goes from
1 to 0, $\lambda_u$ goes from 0 to 1, and the midpoint is the exact blend
$\tfrac12 \boldsymbol\theta_s + \tfrac12 \boldsymbol\theta_u$. The interconversion of the histidine tautomers
and the exchange of two carboxylate microstates are both of this kind.

A proton-transfer move consists of two such walks at the same time. The donor and the acceptor each walk along
an edge of their own, in the globals of their own site.

## Two consequences of the encoding

The first consequence concerns how a protonation state is read back.

```{warning}
With offsets, the current state is $\boldsymbol\theta^\text{base} + C\boldsymbol\lambda$, and the base parameters
stay at the reference state for the whole run. `getParticleParameters` and `getExceptionParameters` therefore
return the *reference* state and not the current state of the system, no matter which switches have taken place.
Read the current state from the global parameters with `Context.getParameter`, or reconstruct it as the base plus
the sum of the active offsets. This is the most common source of confusion when working on the code. The test
suite has a helper for it (`protonica/tests/_offset_reads.py`).
```

The second consequence is that the exceptions need no preparation before the context is created. OpenMM divides
the exceptions into excluded and non-excluded ones when it creates the context, and this division is then fixed.
An exception with zero in both chargeProd and epsilon is treated as a pure exclusion for the lifetime of the
context. The dummy proton of a carboxylate has exactly this form in the deprotonated state, but it has a nonzero
1-4 term once it is protonated. The fixed division would make it impossible to switch this term on. Without
offsets, the context would have to be created with nonzero values, which are corrected afterwards.

With offsets this is not necessary. OpenMM keeps an exception in the non-excluded set if its base parameters are
nonzero *or* if it has any offset. Every switchable 1-4 exception has an offset by construction, so it stays
active even if its value in the reference state is exactly zero.

## What offsets do and do not include

The device kernel recomputes the effective parameters on every step. With them, it recomputes the Ewald
self-energy and the neutralizing-plasma term that a change of the net charge requires under PME. A change of the
net charge through offsets is therefore handled correctly. This is important because a titration is precisely
such a change (see {doc}`../guide/net-charge` for the convention and its consequences).

There is only one term that OpenMM does not recompute from the offsets. This is the long-range dispersion
correction of the Lennard-Jones potential. It is evaluated once, when the context is created, from the
parameters of the states in which the sites start. The states of `amber10-constph.xml` differ only in their
charges, so the correction is identical in every state. It cancels from every energy difference and every work
increment, and therefore from the acceptance. In `ff19SB-constph.xml`, a few atoms also change sigma or epsilon,
and the correction remains that of the initial states. The error is at most 0.05 kJ/mol per site at a 0.9 nm
cutoff. The calibration of the reference energies has the same error (see {doc}`ff19sb-parameters`).

Offsets work only for nonbonded parameters. If the states also differ in bonded terms, as in ff19SB,
{mod}`protonica.stateterms` puts these terms into custom forces that read the same globals. One setting of
$\boldsymbol\lambda$ then moves everything that depends on the protonation state.

## Practical consequences

The saving per segment is fixed, because it is one upload of the parameters. The benefit is therefore largest
when there is little propagation per segment and the upload dominates the cost. It was measured on CUDA with
solvated hen egg-white lysozyme (23084 atoms at 1.2 nm padding, 19 titratable sites). The switch is 3.9 times
faster with no propagation and 2.5 times faster at one MD step per segment.

At the default of 50 steps per segment, the molecular dynamics dominates the cost. The same saving should then
amount to only a few percent of the switch, although this case was not measured directly. The speedup grows with
the system size, as expected for a cost that is proportional to the number of particles.

Without the upload, the remaining overhead is no longer bookkeeping. It consists of three evaluations of the
forces and the energy per segment. Two of them provide the potential energies for the work increment, and the
switch then discards their forces. The third one is for the first velocity kick of the propagation after the
perturbation. This kick cannot use the forces from before the perturbation, because the change of the parameters
has made them invalid. The Python part of a segment, in contrast, takes only about 5 microseconds, while the
whole segment takes 31 milliseconds. These three evaluations are removed by [fusing the segment into the
propagator](#fusing-the-segment-into-the-propagator).

## The encoding also fixes the shape of $U(\lambda)$

The affine structure has another consequence, which concerns the switch itself and not its delivery. The Coulomb
energy is *bilinear* in the charges, and with offsets the charges are affine in $\boldsymbol\lambda$. At fixed
coordinates, the potential energy along an edge is therefore exactly a quadratic polynomial,

$$
U(\lambda) = A(\mathbf{x}) + B(\mathbf{x})\,\lambda + C(\mathbf{x})\,\lambda^2 .
$$

This holds for every term that a protonation change affects, because each of them is a quadratic form in the
charges. These terms are the real-space Coulomb sum, the PME reciprocal sum, the Ewald self-energy, the
exclusion corrections, and the neutralizing-plasma term. The result requires that protonation changes only the
charges, as in `amber10-constph.xml`. There, no state of any site differs from its reference in sigma or
epsilon, neither for particles nor for 1-4 exceptions. The quadratic form is then exact, which a measurement
confirms. A quadratic fit to $U(\lambda)$ on solvated lysozyme leaves a residual of $10^{-4}$ kJ/mol, which is
mixed-precision noise.

With `ff19SB-constph.xml`, the Lennard-Jones and bonded parameters of a few atoms also change, and $U(\lambda)$
is no longer exactly quadratic. It stays close to a parabola. In solvated model compounds, the largest deviation
from a parabola along an edge is 0.4 kJ/mol for aspartate and 0.05 kJ/mol for histidine, cysteine and lysine.

(segments-of-a-switch)=
**How many segments a switch needs.** The work of one segment of width $d$ is $d\,U'(\lambda) + d^2 C$. The cost
of a coarse $\lambda$ grid is therefore $O(1/M)$ in the number of segments $M$, and no other property of the
split enters. Once $M$ is large, the $\lambda$ grid no longer matters. The low cost of a perturbation step is
therefore *not* a reason to divide a switch into ever more segments.

The excess work was measured with 4000 switches, on a 20627-atom build of lysozyme and on a model compound, with
the solute held fixed. It is about $170\ \mathrm{kJ/mol}\,/\,M$. The value is the same in both systems, although
their values of $C$ differ by a factor of 3.4. The $d^2C$ term therefore only sets the scale, and the
contribution that remains is the discretization error of the $d\,U'(\lambda)$ sum along the trajectory.

The excess is $0.2\,k_\mathrm{B}T$ at the default of 400 segments, and it reaches $1\,k_\mathrm{B}T$ only around
$M \approx 70$. The number of segments therefore has to be large enough, but it does not have to be tuned. At 10
segments, the switch dissipates 18 kJ/mol more. Above about 400 segments, there is nothing left to gain. For
splits from 1 to 250 MD steps per segment, the measurement found no difference in the work or in the acceptance.

A finer split has a cost, however. In this scan, each segment needed two force evaluations with their energies,
which together cost about as much as one MD step. The times were 615 microseconds for the evaluations and 625
for the step on solvated lysozyme, and 280 and 275 on the model compound. The cost of a switch is then its
number of MD steps plus its number of segments. At the default, the segments add 2 %, because there are 400
segments and 20,000 MD steps.

The same 40 ps can also be divided into 20,000 perturbations of one MD step each, as in the arrangement of Chen
and Roux. This cost about twice as much for the same acceptance. In the other direction, 80 perturbations of 250
steps save 1.6 %, but by the formula above the excess work rises from 0.17 to 0.86 $k_\mathrm{B}T$. The default
lies between the two. Only the length of the switch is then left to choose ({doc}`../guide/titration-settings`).
The program in [the next section](#fusing-the-segment-into-the-propagator) removes most of the cost of a
segment.

## Fusing the segment into the propagator

The three evaluations depend on where the segment runs, and not on the delivery of the parameters. If the host
drives the segment, the two energies for the work increment are separate reads. Their forces are discarded, and
the following propagation cannot use them again. If the segment runs inside the program of the switching
propagator, the propagation performs the same evaluations anyway.

A perturbation at the coordinates $\mathbf{x}$ first reads $U(\lambda_k, \mathbf{x})$, which the last force
evaluation of the propagation before it has already computed. It then advances every switching global and reads
$U(\lambda_{k+1}, \mathbf{x})$, which the first velocity kick of the propagation after it requires in any case.
The difference is added to the work. This is true in the middle of a segment, where the default order has the
perturbation, and also at its start.

The accumulation of the work and the advance of $\lambda$ then have no measurable cost, and a switch costs as
much as its own dynamics. On solvated lysozyme, it takes 617 microseconds per MD step, and the bare
velocity-Verlet propagator takes 611.

The program works for every site and does not have to be rebuilt for each move. The reason is the same as for
the exactness of the delivery. The path of every global along an edge is affine in the protocol coordinate, so
two coefficients per global specify any move. The program can therefore be fixed once, when the integrator is
built. The coordinate is calculated as $k/M$ and not accumulated by addition. The last segment therefore ends
exactly at $\lambda = 1$, and the globals reach the target vertex to the last bit. Some other details of the
program must not be changed either. In particular, its propagation is written out and not looped. The reasons
are documented at `_createNCMCPropagator` in {mod}`protonica.integrator`.

The fused segment is a different arrangement and not a different method. Both routes run the same protocol and
accumulate the same work. With the propagation off, the fused route is even the more accurate of the two,
because consecutive segments use one cached energy again instead of rounding two.

The fused route saves three evaluations per segment. This matters most if a segment has few MD steps. On CUDA,
the speedup over the host-driven route is 2.5 with no propagation, 1.9 at one MD step per segment, and 1.3 at
five. At the default of fifty, the gain is a few percent, because the molecular dynamics is nearly the whole
cost.

The program is written for one protocol and one set of sites, so it can be built only when both are known. This
is the case when the simulation is constructed, and not when the caller builds the integrator.
{class}`~protonica.cphsimulation.CpHSimulation` therefore rebuilds the propagator that it is given. The switch
runs in this way even if the caller does not ask for it (see {doc}`../guide/titration-settings`).

A System with virtual sites, such as one with a four-site water (OPC, TIP4P-Ew), needs a different form of the
program on the Reference and CPU platforms. The `CustomIntegrator` of these platforms places virtual sites only
at the end of each `step()` call. In a fused segment, every force evaluation after the first drift would
therefore see the M sites at the positions from the start of the call, although their parent atoms have moved.
The M sites have the negative charge of these waters, and switches in OPC would end in NaN coordinates within a
segment.

For such a System on these platforms, or if the platform is not named, the propagator takes one MD step per
call. Every force is then evaluated before the only drift of the call. To make this possible, the closing
half-kick of each velocity-Verlet step is moved to the start of the next call. A switch of $M$ segments of $n$
steps then takes $Mn + 1$ calls, which run the same arithmetic in the same order. The GPU platforms place the
virtual sites whenever the program applies constraints, so they keep the fused segment.

```{seealso}
The encoding is implemented by `ProtonationLambdas` in {mod}`protonica.offsets`. It registers the globals and
offsets when the simulation is built. Its methods `setState` and `setStateVector` select a vertex, and
`interpolated` returns the values at a point along an edge. The method `edge` returns the affine coefficients that
the switch on the device uses. {mod}`protonica.cphsimulation` registers the encoding before the context is
created, and {mod}`protonica.protonation` uses it for discrete changes of the state. {mod}`protonica.ncmc` uses it
for the switch, either segment by segment or through the propagator that
{func}`~protonica.integrator.createCpHMDIntegrator` builds.
```

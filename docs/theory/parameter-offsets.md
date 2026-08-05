# Delivering the switch: parameter offsets

The {doc}`ncmc-switching` introduces a switching parameter $\lambda$ that carries the titrating atoms'
nonbonded parameters from their old-state values to their new-state values, and accumulates the work
done by each parameter update. It says nothing about how that update reaches the molecular dynamics
engine, which is the subject of this page. The delivery is worth a page of its own for two reasons. It
is where nearly all of the switch's bookkeeping overhead used to sit, and the work estimator is valid
only if the delivery reproduces the two endpoints exactly and interpolates linearly in between.

## The direct route, and what it costs

The obvious implementation writes the interpolated parameters into the `NonbondedForce` and pushes them
to the running context once per segment:

```python
for atom in titrating_atoms:                                     # write the interpolated values
    nonbonded.setParticleParameters(atom.index, charge, sigma, epsilon)
nonbonded.updateParametersInContext(context)                     # once per segment
```

This is correct, and it is what the constant-pH reference implementations do, but
`updateParametersInContext` is expensive out of all proportion to the handful of charges that actually
changed. Each call re-uploads the complete base-parameter arrays to the device, recomputes the
Lennard-Jones long-range dispersion correction on the host, and invalidates the molecule bookkeeping
(which may reorder atoms and rebuild the neighbor list). The profiling in the OpenMM feature request
that introduced parameter offsets (issue #1980) attributed roughly 30% of a constant-pH NCMC move to
it. A switch is several hundred segments long, so that cost is paid several hundred times per attempted
titration.

## Parameter offsets

OpenMM offers a second route. A global parameter can be attached to a particle or to an exception with
a fixed offset scale, after which the effective parameters become an affine function of the global
parameters. Writing $g = (g_1, \dots, g_K)$ for the global values and $c_{i,k}$ for the fixed scale of
global $k$ on particle $i$, each effective parameter (charge, sigma, epsilon) is

$$
p_i(g) = p_i^\text{base} + \sum_k g_k\, c_{i,k},
$$

or, stacking every particle and exception into a single vector, $P(g) = P^\text{base} + C\,g$. The
offset matrix $C$ is registered once, before the context is created, and is never touched again.
Driving the switch is then only a matter of moving $g$, which is a call to `Context.setParameter`: a
host-side check over the globals, a small upload of their values, and a device kernel that recomputes
the effective parameters. There is no base-parameter upload, no dispersion recompute, and no molecule
invalidation.

## Why the delivery is exact

Affineness is what makes this more than an optimization. For any two global settings $g_a$ and $g_b$
and any $t \in [0,1]$,

$$
P\big((1-t)\,g_a + t\,g_b\big) = P^\text{base} + C\big((1-t)\,g_a + t\,g_b\big)
= (1-t)\,P(g_a) + t\,P(g_b).
$$

A straight line in global-parameter space is therefore *exact* linear interpolation of every particle
and exception parameter, and it reproduces both endpoints exactly at $t = 0$ and $t = 1$. That is
precisely the protocol assumed by the work sum of the {doc}`ncmc-switching`, so the offset route is not
an approximation of the direct one: it computes the same $\lambda$ path by a different mechanism. All
that is needed is a global setting $g_s$ for each protonation state $s$ whose image $P(g_s)$ is that
state's exact parameters.

## One global per extra state

The encoding that supplies those settings, and the one idea that makes fixed offsets sufficient for
multi-state residues, is to use one global parameter per *extra* state of a site rather than one global
per site. Choose a reference state $r$ (Protonica uses state 0 of each site, whatever it happens to be)
and set the force's base parameters to that state. For every other state $s$, add one global
$\lambda_s$ carrying the offset $P_s - P_r$ on every changing atom and every switchable scaled 1-4
exception. Then

$$
P(g) = P_r + \sum_{s \neq r} \lambda_s \big( P_s - P_r \big),
$$

so the reference state is all globals at zero, and state $s$ is $\lambda_s = 1$ with the site's other
globals at zero. A site with $M$ states uses $M - 1$ globals, and its states sit at the vertices of a
simplex in that global space.

| Residue           | States                                        | Globals ($M-1$) |
|-------------------|-----------------------------------------------|-----------------|
| Cys, Tyr, Lys     | 2                                             | 1               |
| His               | 3 (HIP and the two neutral tautomers)         | 2               |
| Asp, Glu          | 5 (deprotonated and 4 protonated microstates) | 4               |

The two-state residues are simply the smallest instance of the scheme, so nothing in the code has to
special-case the number of states.

## The switch as a walk on the simplex

```{figure} ../_static/parameter-offset-simplex.svg
:alt: A two-state site is a line segment with the reference state at one end, and a three-state histidine is a triangle whose vertices are HIP, HID and HIE, with each switch walking one edge.
:width: 100%

Protonation states are the vertices of a simplex in global-parameter space. The reference state (state
0) sits at the origin, where every one of the site's globals is zero. A switch between any two states
is a straight-line walk along the edge joining their vertices, which by the affine property is exact
linear interpolation of the underlying charges and 1-4 exceptions.
```

Because the vertices are the states, the geometry classifies the transitions:

Switches to or from the reference state ramp a single global from 0 to 1 or back. This covers every
two-state residue and every carboxylate move between the deprotonated form and one of its protonated
microstates.

Switches between two non-reference states cross-fade two globals, with $\lambda_s$ ramping from 1 to 0
while $\lambda_u$ ramps from 0 to 1. The midpoint is the exact blend $\tfrac12 P_s + \tfrac12 P_u$.
A histidine tautomer interconversion and a carboxylate microstate swap are of this kind.

A proton-transfer move is two of these walks at once, the donor traversing its edge and the acceptor
traversing its edge, each in its own site's globals.

## Two consequences worth knowing

The first is a change in how a protonation state is read back. Under offsets the live state is
$P^\text{base} + C g$, and the base parameters stay pinned at the reference state for the whole run.
`getParticleParameters` and `getExceptionParameters` therefore return the *reference* state, not the
state the system is currently in, whatever switches have taken place. The current state is read from
the global parameters instead (`Context.getParameter`), or reconstructed as base plus the sum of the
active offsets. This is the usual surprise when working on the code, and the test suite carries a small
helper for it (`protonica/tests/_offset_reads.py`).

The second is that a long-standing workaround disappears. OpenMM freezes the partition of exceptions
into excluded and non-excluded at context creation, and an exception that is zero in both chargeProd
and epsilon is locked as a pure exclusion for the lifetime of the context. A carboxylate dummy proton
has exactly this shape in the deprotonated state and a nonzero 1-4 term once protonated, so the
partition would forbid ever switching it on. Earlier versions seeded the partition with nonzero values
before creating the context and corrected them afterwards. Offsets remove the need: OpenMM keeps an
exception in the non-excluded set if its base parameters are nonzero *or* it carries any offset, and
every switchable 1-4 exception carries one by construction, so it stays live even when its
reference-state value is exactly zero.

## What offsets do and do not carry

The device kernel recomputes the effective parameters, and with them the Ewald self-energy and the
neutralizing-plasma term that a net-charge change requires under PME, on every step. Changing net
charge through offsets is therefore handled correctly, which matters because a titration is exactly
that (see {doc}`../guide/net-charge` for the convention and its consequences).

The one term OpenMM does not recompute from offsets is the Lennard-Jones long-range dispersion
correction, which is evaluated once from the base parameters. This is moot for the shipped model, in
which protonation changes only charge and never sigma or epsilon: the correction is then identical in
every state and cancels from every energy difference, every work increment, and hence from the
acceptance. A future model that made the Lennard-Jones parameters state-dependent would need to
disable the correction on the offset path.

## What it buys in practice

The saving per segment is fixed, since it removes one parameter re-upload, so the benefit is largest
when the propagation per segment is short and the re-upload dominates. Measured on CUDA with solvated
hen egg-white lysozyme (23084 atoms, 19 titratable sites), the switch is 3.9 times faster with no
propagation and 2.5 times faster at one MD step per segment. At the default of 50 steps per segment
the molecular dynamics dominates the cost, so the same fixed saving should amount to only a few
percent of the switch; that regime was not measured directly. The speedup grows with system size, as
expected from a cost proportional to the particle count.

The more interesting consequence is not the wall-clock saving at fixed settings. Because a perturbation
step is now nearly free, a switch can be divided into many more segments at almost no cost, and a finer
switch dissipates less work and is accepted more often (see {doc}`ncmc-detailed-balance`). The
budget is better spent on more segments than on fewer, more expensive ones.

```{seealso}
The encoding is implemented by `ProtonationLambdas` in {mod}`protonica.offsets`, which registers the
globals and offsets at build time and returns the values that select a vertex (`set_state`,
`set_state_vector`) or a point along an edge (`interpolated`). {mod}`protonica.cphsimulation` registers
it before the context is created, {mod}`protonica.protonation` uses it for discrete state changes, and
{mod}`protonica.ncmc` drives it along the switch.
```

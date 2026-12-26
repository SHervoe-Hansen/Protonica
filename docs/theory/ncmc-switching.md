# NCMC switching: a non-instantaneous titration

The {doc}`acceptance criterion <acceptance-criterion>` accepts or rejects a protonation change from
the energy difference $\Delta U$ evaluated at frozen coordinates. In explicit solvent this
assumption is fatal. The solvent around a titratable site is equilibrated to the site's current
charges, so changing them instantaneously leaves every neighboring water molecule oriented
incorrectly. Consequently $\Delta U$ is large and positive, and the move is almost always rejected.
Nonequilibrium candidate Monte Carlo (NCMC) removes this bottleneck by allowing the environment to
relax *while* the charges change, and it does so without sacrificing the exact sampling of the
previous page. It is best understood as a generalization of the instantaneous titration.

## A switching coordinate

Introduce a switching parameter $\lambda$ that interpolates the parameters of the titrating residue from
their old-state values at $\lambda = 0$ to their new-state values at $\lambda = 1$. The charges, for
example, vary linearly,

$$
q(\lambda) = (1-\lambda)\,q^{(0)} + \lambda\,q^{(1)},
$$

and so do the scaled 1-4 terms and whatever else the force field changes with the state: nothing in
`amber10`, some Lennard-Jones and bonded parameters in `ff19sb`. The instantaneous titration corresponds
to the single jump $\lambda: 0 \to 1$. NCMC instead drives $\lambda$ from 0 to 1 through a sequence of
$M$ small segments, and between the parameter updates it propagates the system so that the surroundings
can respond. A switch alternates between two operations:

1. **Perturbation.** Advance $\lambda_k \to \lambda_{k+1}$ and update the parameters, holding the
   coordinates fixed at $x_k$.
2. **Propagation.** Run a few steps of molecular dynamics at the new $\lambda_{k+1}$, relaxing the
   coordinates $x_k \to x_{k+1}$ (all of them, unless the engine is told to hold a part of the system fixed).

It begins and ends with half a propagation, so that it is the same sequence when it is read backwards.
(`segmentOrder="perturb-first"` begins with a perturbation instead; the equations below hold for both.)

## The accumulated work

Because the switch runs at finite speed, the system is never in equilibrium at intermediate $\lambda$,
and an energy difference no longer measures the cost of the move. What is tracked instead is the *work*
done on the system by the parameter changes. Only the perturbation steps, which change the potential at
fixed coordinates, perform this work. The propagation steps advance the coordinates under molecular
dynamics and contribute none. The protocol work accumulated over the switch is therefore

$$
W = \sum_{k=0}^{M-1} \Big[\, U_{\lambda_{k+1}}(x_k) - U_{\lambda_k}(x_k) \,\Big],
$$

each term being the change in potential energy from one parameter update, evaluated before the next
propagation step moves the coordinates.

```{raw} html
<figure class="align-center">
```
```{raw} html
:file: ../_static/ncmc-switch.svg
```
```{raw} html
<figcaption><p><span class="caption-text">A switch of five segments; the default has 400. The work is done at the steps of λ, and the surroundings follow between them.</span></p></figcaption>
</figure>
```

## The acceptance criterion, generalized

The move is accepted with the criterion of the previous page, with the instantaneous energy difference
replaced by the accumulated work, $\Delta U \to W$,

$$
P_\text{acc}(\mathbf{n} \to \mathbf{n}') = \min\!\left\{1,\; \exp\!\left[-\beta\left(W
+ \sum_i \nu_i \Big[ k_\mathrm{B}T \ln 10\,(\mathrm{pH} - \mathrm{p}K^\text{ref}_{a,i}) + \Delta G^\text{ref}_{\mathrm{A}^-,i} \Big]\right)\right]\right\}.
$$

The chemical bias is untouched, and only the measurement of the configurational cost has changed. That
this genuinely generalizes the instantaneous titration is seen by switching the propagation off. With no
propagation the coordinates never move, $x_k = x_0$ for every segment, and the work sum telescopes,

$$
W = \sum_{k=0}^{M-1} \Big[\, U_{\lambda_{k+1}}(x_0) - U_{\lambda_k}(x_0) \,\Big]
= U_{1}(x_0) - U_{0}(x_0) = \Delta U,
$$

recovering the instantaneous criterion exactly. Switching the propagation back on breaks the
telescoping. The environment now follows the changing charges segment by segment, so the accumulated
work remains small and its fluctuations are modest, and the exponential no longer drives the acceptance
to zero. The number of segments and the amount of propagation per segment therefore trade acceptance
against cost, but they do not change the distribution that is sampled. The two are not equivalent
levers, however. Because the parameter path is delivered so that $U(\lambda)$ is exactly quadratic at
fixed coordinates, the price of a coarse $\lambda$ grid falls as $1/M$ and is spent within a few
hundred segments, whereas the propagation sets the duration of the switch and is what buying a slower
one amounts to (see {doc}`parameter-offsets`).

## Why the switch is exact

Replacing $\Delta U$ with $W$ is not an approximation. The switch is a deterministic,
volume-preserving map of phase space whose time-reversal carries the work $-W$, and it is that
symmetry, rather than any property of the work distribution, that makes the Metropolis test satisfy
detailed balance for *any* switch length. The Crooks fluctuation theorem, which relates the work
distributions of the forward and time-reversed switches, rests on the same symmetry and quantifies
what a slower switch buys. Three ingredients of the implementation deliver the symmetry. First, the
propagation uses a symplectic (velocity Verlet) integrator, started from the synchronous velocities of
the structural sampling's half-step ones, and a rejected move restores the pre-switch configuration with
its momenta reversed, so the reverse switch is the exact time-reversal of the forward one (the
conversions and the reversal in the structural integrator's variables are in {doc}`ncmc-detailed-balance`). Second, each segment propagates half its steps before the perturbation and half
after it, so that the sequence of propagations read backwards is the same sequence and the reversed
protocol retraces the forward switch exactly; a segment that perturbs first retraces it only up to one
propagation block shifted by one segment (see {doc}`ncmc-detailed-balance`). Third, the proposal is as likely in
the one direction as in the other. That of a single site does not depend on the geometry. A proton transfer pairs
neighbors, so it is proposed only where the titrating residues are held fixed throughout the switch
({doc}`move-selection`). With all three in place, the switch length is only a question
of efficiency. A longer switch dissipates less work and
is accepted more often, a shorter switch is cheaper, and both sample the same constant-pH ensemble.
The full detailed-balance derivation, for the deterministic switch used here, is set out in
{doc}`ncmc-detailed-balance`.

```{seealso}
The switch is driven by {mod}`protonica.ncmc` (the driver that runs the segments and the work
accumulator) and propagated by the second integrator built in {mod}`protonica.integrator`. The parameter
path itself is delivered through {mod}`protonica.offsets`, as described under {doc}`parameter offsets
<parameter-offsets>`. The number of segments and the steps per segment, which set the switch length, are
the two counts of the simulation's engine, {class}`~protonica.ncmc.NCMCEngine` (see
{doc}`../guide/titration-settings`).
```

```{toctree}
:hidden:

ncmc-detailed-balance
```

# NCMC switching: a non-instantaneous titration

The {doc}`acceptance-criterion` accepts or rejects a protonation change from the energy difference
$\Delta U$ evaluated at frozen coordinates. In explicit solvent this is fatal: the solvent around a
titratable site is equilibrated to the site's current charges, so changing them instantaneously leaves
every neighboring water pointing the wrong way, $\Delta U$ is large and positive, and the move is
almost always rejected. Nonequilibrium candidate Monte Carlo (NCMC) removes this bottleneck by letting
the environment relax *while* the charges change, and it does so without giving up the exact sampling
of the previous page. It is best read as a generalization of the instantaneous titration.

## A switching coordinate

Introduce a switching parameter $\lambda$ that interpolates the nonbonded parameters of the titrating
atoms from their old-state values at $\lambda = 0$ to their new-state values at $\lambda = 1$. The
charges, for example, move linearly,

$$
q(\lambda) = (1-\lambda)\,q^{(0)} + \lambda\,q^{(1)},
$$

and the Lennard-Jones and scaled 1-4 parameters likewise. The instantaneous titration is the single
jump $\lambda: 0 \to 1$. NCMC instead drives $\lambda$ from 0 to 1 through a sequence of $M$ small
segments, and after each parameter update it propagates the system so the surroundings can respond.
Each segment is two operations:

1. **Perturbation.** Advance $\lambda_k \to \lambda_{k+1}$ and update the parameters, holding the
   coordinates fixed at $x_k$.
2. **Propagation.** Run a few steps of molecular dynamics at the new $\lambda_{k+1}$, relaxing the
   coordinates $x_k \to x_{k+1}$ (by default only the solvent moves; the solute is held fixed).

## The accumulated work

Because the switch runs at finite speed, the system is never in equilibrium at intermediate $\lambda$,
and an energy difference no longer measures the cost of the move. What is tracked instead is the *work*
done on the system by the parameter changes. Only the perturbation steps, which change the potential at
fixed coordinates, do this work; the propagation steps advance the coordinates under molecular dynamics
and contribute none. The protocol work accumulated over the switch is therefore

$$
W = \sum_{k=0}^{M-1} \Big[\, U_{\lambda_{k+1}}(x_k) - U_{\lambda_k}(x_k) \,\Big],
$$

each term the change in potential energy from one parameter update, evaluated before the next
propagation step moves the coordinates.

## The acceptance criterion, generalized

The move is accepted with the criterion of the previous page, with the instantaneous energy difference
replaced by the accumulated work, $\Delta U \to W$,

$$
P_\text{acc}(\mathbf{n} \to \mathbf{n}') = \min\!\left\{1,\; \exp\!\left[-\beta\left(W
+ \sum_i \nu_i \Big[ k_\mathrm{B}T \ln 10\,(\mathrm{pH} - \mathrm{p}K_{a,i}) + \Delta G^\text{ref}_{\mathrm{A}^-,i} \Big]\right)\right]\right\}.
$$

The chemical bias is untouched; only the measurement of the configurational cost has changed. That this
genuinely generalizes the instantaneous titration is seen by switching the propagation off. With no
propagation the coordinates never move, $x_k = x_0$ for every segment, and the work sum telescopes,

$$
W = \sum_{k=0}^{M-1} \Big[\, U_{\lambda_{k+1}}(x_0) - U_{\lambda_k}(x_0) \,\Big]
= U_{1}(x_0) - U_{0}(x_0) = \Delta U,
$$

recovering the instantaneous criterion exactly. Switching the propagation back on breaks the
telescoping: the environment now follows the changing charges segment by segment, so the accumulated
work stays small and its fluctuations are modest, and the exponential no longer drives the acceptance
to zero. The number of segments and the amount of propagation per segment therefore trade acceptance
against cost, but they do not change the distribution that is sampled.

## Why the switch is exact

Replacing $\Delta U$ with $W$ is not an approximation. The protocol work obeys the Crooks fluctuation
theorem, which relates the work distributions of the forward and time-reversed switches, and it is this
relation that makes the Metropolis test satisfy detailed balance for *any* switch length. Two
ingredients close the argument. The propagation uses a symplectic (velocity Verlet) integrator, and a
rejected move restores the pre-switch configuration with its momenta reversed, so the reverse switch is
the exact time-reversal of the forward one. And the solute is held fixed throughout the switch, so the
geometry that defines the proposal is identical in the forward and reverse directions. With both in
place, the switch length is only a question of efficiency: a longer switch dissipates less work and is
accepted more often, a shorter switch is cheaper, and both sample the same constant-pH ensemble. The full detailed-balance
derivation, for the deterministic switch used here, is set out in {doc}`ncmc-detailed-balance`.

```{seealso}
The switch is driven by {mod}`protonica.ncmc` (the driver that runs the segments and the work
accumulator) and propagated by the second integrator built in {mod}`protonica.integrator`. The
parameter path itself is delivered through {mod}`protonica.offsets`, as described in
{doc}`parameter-offsets`. The number of segments and the steps per segment, which set the switch
length, are configured through the driver; see {doc}`../guide/titration-settings`.
```

```{toctree}
:hidden:

ncmc-detailed-balance
```

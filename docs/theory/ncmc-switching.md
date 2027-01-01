# NCMC switching: a non-instantaneous titration

The {doc}`acceptance criterion <acceptance-criterion>` accepts or rejects a protonation change on the basis of
the energy difference $\Delta U$ at frozen coordinates. In explicit solvent, this does not work. The solvent
around a titratable site is equilibrated to the current charges of the site. If these charges change
instantaneously, every neighboring water molecule has the wrong orientation. As a result, $\Delta U$ is large
and positive, and the move is almost always rejected.

Nonequilibrium candidate Monte Carlo (NCMC) removes this bottleneck. It lets the environment relax *while* the
charges change, and the sampling is still exact, as on the previous page. The method is best understood as a
generalization of the instantaneous titration.

## A switching coordinate

We introduce a switching parameter $\lambda$ that interpolates the parameters of the titrating residue. They
have the values of the old state at $\lambda = 0$ and the values of the new state at $\lambda = 1$. The charges,
for example, vary linearly,

$$
q(\lambda) = (1-\lambda)\,q^{(0)} + \lambda\,q^{(1)},
$$

and so do the scaled 1-4 terms and all other parameters that the force field changes with the state. In
`amber10` there are no others, and in `ff19sb` these are some Lennard-Jones and bonded parameters.

The instantaneous titration corresponds to a single jump $\lambda: 0 \to 1$. NCMC instead drives $\lambda$ from
0 to 1 in $M$ small segments. Between the updates of the parameters, it propagates the system so that the
surroundings can respond. A switch alternates between two operations:

1. **Perturbation.** Advance $\lambda_k \to \lambda_{k+1}$ and update the parameters, while the coordinates stay
   fixed at $x_k$.
2. **Propagation.** Run a few steps of molecular dynamics at the new $\lambda_{k+1}$, so that the coordinates
   relax, $x_k \to x_{k+1}$. All atoms move, unless the engine holds a part of the system fixed.

The switch begins and ends with half a propagation. The sequence is therefore the same when it is read
backwards. With `segmentOrder="perturb-first"`, the switch begins with a perturbation instead. The equations
below are valid for both orders.

## The accumulated work

The switch runs at a finite speed, so the system is never in equilibrium at intermediate $\lambda$, and an
energy difference no longer measures the cost of the move. Instead, we record the *work* that the parameter
changes do on the system. Only the perturbation steps do this work, because they change the potential at fixed
coordinates. The propagation steps move the coordinates with molecular dynamics and contribute no work. The
protocol work that is accumulated over the switch is therefore

$$
W = \sum_{k=0}^{M-1} \Big[\, U_{\lambda_{k+1}}(x_k) - U_{\lambda_k}(x_k) \,\Big],
$$

where each term is the change in potential energy due to one parameter update. It is evaluated before the next
propagation step moves the coordinates.

```{raw} html
<figure class="align-center">
```
```{raw} html
:file: ../_static/ncmc-switch.svg
```
```{raw} html
<figcaption><p><span class="caption-text">A switch of five segments. The default is 400 segments. The work is done at the steps of λ, and the surroundings follow between them.</span></p></figcaption>
</figure>
```

## The acceptance criterion, generalized

The move is accepted with the criterion of the previous page, in which the accumulated work replaces the
instantaneous energy difference, $\Delta U \to W$,

$$
P_\text{acc}(\mathbf{n} \to \mathbf{n}') = \min\!\left\{1,\; \exp\!\left[-\beta\left(W
+ \sum_i \nu_i \Big[ k_\mathrm{B}T \ln 10\,(\mathrm{pH} - \mathrm{p}K^\text{ref}_{a,i}) + \Delta G^\text{ref}_{\mathrm{A}^-,i} \Big]\right)\right]\right\}.
$$

The chemical bias is unchanged. Only the configurational cost is measured in a different way. To see that this
is a true generalization of the instantaneous titration, we switch the propagation off. The coordinates then
never move, so $x_k = x_0$ for every segment, and the sum telescopes,

$$
W = \sum_{k=0}^{M-1} \Big[\, U_{\lambda_{k+1}}(x_0) - U_{\lambda_k}(x_0) \,\Big]
= U_{1}(x_0) - U_{0}(x_0) = \Delta U,
$$

which gives exactly the instantaneous criterion. With propagation, the sum no longer telescopes. The environment
now follows the changing charges segment by segment. The accumulated work therefore remains small and fluctuates
only moderately, and the exponential no longer drives the acceptance to zero.

The number of segments and the amount of propagation per segment determine how often a move is accepted and how
much it costs. They do not change the distribution that is sampled. However, the two settings have different
effects. At fixed coordinates, $U(\lambda)$ is exactly quadratic if only the charges change, and it is close to
quadratic for `ff19sb`. The cost of a coarse $\lambda$ grid therefore decreases as $1/M$, and after a few
hundred segments there is little left to gain. The propagation sets the duration of the switch. To make a switch
slower, increase the propagation (see {doc}`parameter-offsets`).

## Why the switch is exact

Replacing $\Delta U$ with $W$ is not an approximation. The switch is a deterministic, volume-preserving map of
phase space, and its time reversal has the work $-W$. Because of this symmetry, the Metropolis test satisfies
detailed balance for *any* switch length. The argument does not need any property of the work distribution. The
Crooks fluctuation theorem, which relates the work distributions of the forward and the time-reversed switch,
rests on the same symmetry. It quantifies how much is gained with a slower switch.

Three features of the implementation provide this symmetry:

1. The propagation uses a symplectic integrator (velocity Verlet). It starts from synchronous velocities, which
   are calculated from the half-step velocities of the structural sampling. A rejected move restores the
   configuration from before the switch, with its momenta reversed. The reverse switch is therefore the exact
   time reversal of the forward one. {doc}`ncmc-detailed-balance` describes the conversion of the velocities and
   the reversal in the variables of the structural integrator.
2. Each segment propagates half its steps before the perturbation and half after it. The sequence of
   propagations is then the same when it is read backwards, and the reversed protocol retraces the forward
   switch exactly. A segment that perturbs first retraces it only up to one propagation block, which is shifted
   by one segment (see {doc}`ncmc-detailed-balance`).
3. The proposal is as likely in one direction as in the other. The proposal of a single site does not depend on
   the geometry. A proton transfer pairs neighbors, so it is proposed only if the titrating residues are held
   fixed throughout the switch ({doc}`move-selection`).

With all three in place, the length of the switch affects only the efficiency. A longer switch dissipates less
work and is accepted more often, and a shorter switch costs less. Both sample the same constant-pH ensemble. The
full derivation of detailed balance for this deterministic switch is given in {doc}`ncmc-detailed-balance`.

```{seealso}
The switch is run by {mod}`protonica.ncmc`, which contains the driver of the segments and the accumulator of the
work. The propagation uses the second integrator that {mod}`protonica.integrator` builds. The path of the
parameters is delivered by {mod}`protonica.offsets`, as described under
{doc}`parameter offsets <parameter-offsets>`. The number of segments and the number of steps per segment set the
length of the switch. Both are settings of the engine of the simulation, {class}`~protonica.ncmc.NCMCEngine`
(see {doc}`../guide/titration-settings`).
```

```{toctree}
:hidden:

ncmc-detailed-balance
```

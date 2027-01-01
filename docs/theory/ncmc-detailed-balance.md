# Detailed balance of the NCMC switch

The {doc}`NCMC switch <ncmc-switching>` accepts a move with the accumulated work $W$ in place of the
instantaneous energy difference. The previous page states that this preserves the sampled distribution for any
switch length. This page derives the statement from detailed balance, for the deterministic velocity-Verlet
switch that Protonica uses. The chemical bias plays no part in the argument. It is taken over unchanged from the
{doc}`acceptance criterion <acceptance-criterion>`, so only the configurational term has to be considered.

## The move as a phase-space map

We work in the full phase space. A point $z = (x, p)$ contains the positions and the momenta, and
$\bar z = (x, -p)$ is the same point with reversed momenta. The target is the
{doc}`semi-grand distribution <semi-grand-ensemble>`, extended to momenta,

$$
\pi(z, \mathbf{n}) \propto e^{-\beta H(z,\mathbf{n})} \prod_i e^{\beta\mu_{\mathrm{H}^+} n_i},
\qquad H(z,\mathbf{n}) = U(x,\mathbf{n}) + K(p),
$$

where $K$ is the kinetic energy and $\beta = 1/k_\mathrm{B}T$. A forward move starts from a point $z_0$ in state
$\mathbf{n}$ and drives $\lambda: 0 \to 1$ with the protocol of the previous page. It alternates between a
perturbation (a $\lambda$ update at fixed $z$) and propagation (velocity-Verlet steps at fixed $\lambda$). The
protocol and the $\lambda$ schedule are fixed, so the switch is a deterministic function of its starting point.
We write it as a map

$$
\Phi: z_0 \mapsto z_M,
$$

whose endpoint lies in state $\mathbf{n}'$ and is accepted with probability $A(z_0 \to z_M)$. The same
construction with the reversed schedule, $\lambda: 1 \to 0$, defines a second deterministic map
$\Phi_\text{rev}$. The reverse move follows this map, and it starts from the momentum-reversed endpoint
$\bar z_M$ in state $\mathbf{n}'$. The occupancy change $\nu_i = n_i' - n_i$ is defined as in the
{doc}`acceptance criterion <acceptance-criterion>`.

## Two properties of the propagation

The velocity-Verlet integrator gives these two maps the properties that make the forward and the reverse
trajectory correspond exactly:

- $\Phi$ is **symplectic**. Each step preserves the phase-space volume, and RATTLE maintains this on the
  constrained manifold. The map therefore has unit Jacobian.
- $\Phi$ is **time-reversible**. If the reversed protocol is run from the momentum-reversed endpoint, it
  retraces the forward trajectory and returns the momentum-reversed starting point,
  $\Phi_\text{rev}(\bar z_M) = \bar z_0$.

The second property depends on more than the integrator. A perturbation changes the Hamiltonian and not the
phase-space point, so $\Phi$ is the composition of the propagation blocks at the successive values of $\lambda$.
$\Phi_\text{rev}$ retraces it only if the sequence of blocks is the same when it is read backwards. For this
reason, a segment in Protonica propagates half its steps at the current $\lambda$, perturbs, and then propagates
the other half at the new $\lambda$. This is the default order,
{data}`~protonica.integrator.SEGMENT_ORDER_SYMMETRIC`. It makes the whole switch a palindrome, with half a block
at $\lambda_0$, full blocks at $\lambda_1,\dots,\lambda_{M-1}$, and half a block at $\lambda_M$.

In the original order, {data}`~protonica.integrator.SEGMENT_ORDER_PERTURB_FIRST`, a segment first perturbs and
then propagates the whole block. The forward switch then propagates at every $\lambda$ except $\lambda_0$, and
its reversed protocol propagates at every $\lambda$ except $\lambda_M$. The reverse move is therefore the time
reversal of the forward switch only up to one block, which is moved from one end of the switch to the other.

A Crooks test with samples from equilibrium cannot detect this difference, because the misplaced block is a
propagation at a fixed end state and preserves the distribution of that state. The block biases the chain only
through the correlation between the end point of one move and the start of the next attempt. This bias is small
whenever the chain thermalizes again between the attempts. The test suite checks the round trip of both orders
directly (`protonica/tests/test_segment_order.py`).

Because the switch is deterministic, the only random parts of the move are the initial draw of $z_0$ from the
target and the decision to accept or reject.

Both properties are statements about exact arithmetic, and neither holds exactly in floating point. The page on
{doc}`finite precision <finite-precision>` describes what this changes, what it does not change, and why the
chain remains unbiased.

## The energy change is the work

At fixed $\lambda$, the propagation conserves the Hamiltonian. Potential and kinetic energy are exchanged
freely, and their sum does not change. Only the perturbation steps change the total energy, each by

$$
w_k = U_{\lambda_{k+1}}(x_k) - U_{\lambda_k}(x_k),
$$

which are the same increments that define the work. Summed over the switch, the change of the Hamiltonian from
start to end is the accumulated work,

$$
H(z_M, \mathbf{n}') - H(z_0, \mathbf{n}) = \sum_{k=0}^{M-1} w_k = W.
$$

Strictly, only the continuous dynamics conserves the Hamiltonian. A finite time step leaves a residual, the
shadow work, which the accumulated $W$ does not contain. The identity above therefore holds only to within this
residual. Because the integrator is symplectic, the residual stays bounded and does not accumulate over the
switch. The page on {doc}`finite precision <finite-precision>` discusses its size and its consequences.

## Detailed balance fixes the acceptance

The composite move first generates the trajectory and then accepts or rejects it. Detailed balance for this move
reads

$$
\pi(z_0, \mathbf{n})\, A(z_0 \to z_M) = \pi(\bar z_M, \mathbf{n}')\, A(\bar z_M \to \bar z_0),
$$

without generation weights on either side, because the trajectories are deterministic and the map has unit
Jacobian. The acceptance ratio is then the ratio of the target weights at the two endpoints. The momentum
reversal does not change the kinetic energy, so with the result of the previous section we obtain

$$
\frac{A(z_0 \to z_M)}{A(\bar z_M \to \bar z_0)} = \frac{\pi(\bar z_M, \mathbf{n}')}{\pi(z_0, \mathbf{n})}
= e^{-\beta\left[H(z_M,\mathbf{n}') - H(z_0,\mathbf{n})\right]} \prod_i e^{\beta\mu_{\mathrm{H}^+}\nu_i}
= e^{-\beta W} \prod_i e^{\beta\mu_{\mathrm{H}^+}\nu_i},
$$

where the remaining chemical factor is the one from the instantaneous derivation. The same argument with the
reference compound turns it into the chemical bias (see the {doc}`acceptance criterion <acceptance-criterion>`).
The Metropolis choice

$$
A(z_0 \to z_M) = \min\!\left\{1,\; e^{-\beta\left(W + \sum_i \nu_i\left[k_\mathrm{B}T\ln 10\,(\mathrm{pH}-\mathrm{p}K^\text{ref}_{a,i}) + \Delta G^\text{ref}_{\mathrm{A}^-,i}\right]\right)}\right\}
$$

satisfies this ratio. By time reversibility, the reverse switch has the work $-W$, and the reverse move has the
opposite occupancy change $-\nu_i$. The argument of its acceptance is therefore the negative of the forward one.
This is the criterion of the previous page.

## The momentum reversal and the structural integrator

A rejected move leaves the chain at the momentum-reversed starting point $\bar z_0$ (Nilmeier et al., PNAS
2011). The structural sampling between the moves keeps the chain in the target distribution if it is reversible
under the same reversal. The meaning of "momentum-reversed" depends on the variables of the structural
integrator. The integrator of {func}`~protonica.integrator.createCpHMDIntegrator` is the
`LangevinMiddleIntegrator` of OpenMM, which is a leapfrog scheme. It stores $(x(t), u)$ with
$u = v(t-\Delta t/2)$, so its velocity is half a step behind the positions. The velocity-Verlet propagator of
the switch works with the synchronous velocity

$$
v = S(u) = u + \frac{\Delta t\, F(x)}{2m}.
$$

The switch therefore starts from $S(u_0)$, with the forces at $x_0$ in the old protonation state. After an
accepted switch, the end point is handed back to the structural integrator as
$S^{-1}(v_M) = v_M - \Delta t\, F(x_M)/2m$, with the forces of the new state. In these variables, the reversal
is

$$
R = S^{-1}\circ(-1)\circ S:\ (x, u) \mapsto \left(x,\ -u - \frac{\Delta t\, F(x)}{m}\right),
$$

so the reversed velocity is the negative of the velocity half a step ahead. In the derivation above, $\bar z$
then means $R$ applied to $z$. $R$ is an involution. It is also the time reversal of the leapfrog scheme itself,
because one step without friction from $R(x(t), u)$ arrives at $x(t-\Delta t)$. The friction and the noise of
the integrator are symmetric under $R$.

A rejected move restores $x_0$ and sets the velocities $R(u_0)$, which are computed before the switch with the
forces of the old state ({func}`~protonica.ncmc.leapfrogReversedVelocities`). Every change of the velocities is
projected onto the constraints. A structural integrator that stores synchronous velocities needs no conversion,
and its reversal is $u \mapsto -u$. Protonica treats an integrator in this way unless it is known to be a
leapfrog scheme. It then gives a warning, except for a `CustomIntegrator`.

Both conversions matter in practice. Negating the stored half-step velocity is not a time reversal. It adds on
average $\Delta t^2\langle F^2\rangle/2m$ of kinetic energy per rejection. At 2 fs, this is about a tenth of
$k_\mathrm{B}T/2$ for the bending of a hydrogen or the stretching of a heavy atom. With an attempt every 50
steps, this heats a capped histidine in water until the integration fails within a few dozen rejections. The
velocities must also be converted at the ends of an accepted switch. Without this conversion, the mismatch
$\Delta t F/2m$ at each end heats the mobile atoms in the same way.

With the conversions, an accepted switch between two identical states gives the same trajectory, step for step,
as structural sampling without friction of the same length and time step (`protonica/tests/test_ncmc.py`). The
conversions apply if the switch propagates with velocity Verlet. The hybrid engine relaxes with a propagator
that has a thermostat. This is an LFMiddle scheme and stores half-step velocities like the structural
integrator, so its velocities are not converted.

## A two-stage acceptance: the inherent-pKa pre-screen

The criterion above runs the switch for every proposed change and tests it afterwards. The derivation does not
require that the test is made in one piece. Let $\mathcal R(z_0)$ be the acceptance ratio, which is the
exponential in the Metropolis choice, and let $g(\mathbf n \to \mathbf n')\in(0,1]$ be any function of the two
protonation states and the pH. The two-stage move runs the switch with probability $g$ (stage 1). A move that is
stopped here counts as a rejection, including the momentum reversal. If the switch was run, it is accepted with
the probability

$$
A_2 = \min\left\{1,\ \mathcal R(z_0)\,\frac{g(\mathbf n' \to \mathbf n)}{g(\mathbf n \to \mathbf n')}\right\}
\qquad\text{(stage 2)}.
$$

We write $g' = g(\mathbf n' \to \mathbf n)$ for the reverse move. The total acceptance is then
$g\,A_2 = \min\{g,\ \mathcal R\, g'\}$, and the flux is
$\pi(z_0)\,g\,A_2 = \min\{\pi(z_0)\,g,\ \pi(\bar z_M)\,g'\}$. The flux is symmetric under the exchange of the
two end points, because $\pi(\bar z_M)/\pi(z_0) = \mathcal R(z_0)$. Detailed balance therefore holds for every
$g$. The choice of $g$ only decides how many switches are run and how much acceptance the correction costs. This
is delayed-acceptance Monte Carlo (Christen and Fox, J. Comput. Graph. Stat. 14, 795, 2005), applied to the
nonequilibrium switch.

In Protonica, {class}`~protonica.prescreen.InherentPKaPrescreen` takes $g$ from the chemical term of the move.
It uses an inherent p$K_\mathrm{a}$ in place of the reference one and leaves out the reference free energies,

$$
g(\mathbf n \to \mathbf n') = \min\left\{1,\ e^{\,c}\exp\!\Big[-\sum_i \nu_i \ln 10\,\big(\mathrm{pH} - \mathrm{p}K^{(\mathrm{inh})}_{a,i}\big)\Big]\right\},
$$

with a leniency $c \ge 0$. If we write
$b = k_\mathrm{B}T\sum_i \nu_i \ln 10\,(\mathrm{pH} - \mathrm{p}K^{(\mathrm{inh})}_{a,i})$ for the inherent
term, this is $g = \min\{1, e^{\,c - b/k_\mathrm{B}T}\}$.

At $c = 0$ and with the reference p$K_\mathrm{a}$ as inherent value, the two stages are
$\min\{1, e^{-b/k_\mathrm{B}T}\}$ and $\min\{1, \mathcal R\, e^{+b/k_\mathrm{B}T}\}$, for either sign of $b$.
The first stage is the Metropolis test on the inherent term. The second stage tests the switch against a
Hamiltonian that is shifted by the same term. This is the two-step inherent-p$K_\mathrm{a}$ algorithm of Chen
and Roux (J. Chem. Theory Comput. 11, 3919, 2015) as implemented in NAMD (Radak et al., J. Chem. Theory Comput.
13, 5933, 2017). As Chen and Roux state, the inherent p$K_\mathrm{a}$ cancels in the product. The scheme is
therefore rigorously valid for an arbitrarily assigned value, and the true value of the site is the most
efficient choice.

The leniency is specific to Protonica. A product of two Metropolis factors is never larger than the single
factor for the sum of their arguments. At $c = 0$, the split therefore loses acceptance whenever the chemical
term and the work pull in opposite directions. This happens for an unfavorable change that the switch would have
carried, and for a favorable change that the switch makes uphill. A leniency restores the test in one piece for
$|b| \le c\,k_\mathrm{B}T$, for both signs of $b$, and one to two $k_\mathrm{B}T$ recover most of what is lost.

Because $g$ depends only on the states and the pH, the correction $g'/g$ needs nothing from the end point of the
switch, and the screen costs nothing to evaluate. The same flux argument would also allow a screen that depends
on the configuration. For the reverse move, $g$ would then be evaluated at the momentum-reversed end point. Such
a screen is not part of the package.

## Why the switch length affects only the efficiency

The derivation does not assume a particular number of segments or amount of propagation. It holds for any
switch, from a single instantaneous jump to an arbitrarily slow change. The switch length therefore changes only
the acceptance rate and never the sampled distribution.

The size of the improvement is described by the Jarzynski relation
$\langle e^{-\beta W}\rangle = e^{-\beta\Delta F}$ and by the Crooks theorem behind it. Here, $\Delta F$ is the
equilibrium free-energy difference between the two protonation states. If the switch holds atoms fixed, it is
the difference at their fixed positions. A slower switch concentrates the work near $\Delta F$. This lowers both
$\langle W \rangle$ and its variance and raises the acceptance. A faster switch is cheaper per attempt. The
exactness of the sampling does not depend on these relations, because it already follows from the detailed
balance above.

Two requirements complete the argument. First, a rejected move has to return the system to the momentum-reversed
starting point, and it is not enough to discard the switch. For this reason, the default protocol reverses the
momenta on rejection. New velocities from the Maxwell-Boltzmann distribution work as well, but only if they are
also drawn after the accepted moves.

Second, the proposal has to be as likely backwards as forwards, as the
{doc}`acceptance criterion <acceptance-criterion>` assumes. The proposal of a single site does not depend on the
geometry, so every atom may move. A proton transfer pairs neighbors. The titrating residues must then be held
fixed during the switch, so that the geometry that defines the pair is identical in the two directions.

```{seealso}
The deterministic integrator of the switch and its treatment of the momenta are in {mod}`protonica.integrator`.
The protocol and the work accumulator are in {mod}`protonica.ncmc`. The path of the parameters that they drive is
delivered by {mod}`protonica.offsets` (see {doc}`parameter offsets <parameter-offsets>`). The setting
`rejectionVelocities` of the engine determines what happens to the velocities when a move has been decided (see
{doc}`../guide/titration-settings`).
```

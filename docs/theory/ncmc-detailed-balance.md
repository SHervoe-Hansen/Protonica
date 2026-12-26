# Detailed balance of the NCMC switch

The {doc}`NCMC switch <ncmc-switching>` accepts a move with the accumulated work $W$ in place of the
instantaneous energy difference, and states that this preserves the sampled distribution for any switch
length. This page derives that statement from detailed balance, for the deterministic velocity-Verlet
switch used here. The chemical bias plays no part in the argument and is taken over unchanged from the
{doc}`acceptance criterion <acceptance-criterion>`, so only the configurational term is at issue.

## The move as a phase-space map

We work in the full phase space, with a point $z = (x, p)$ collecting positions and momenta, and write
$\bar z = (x, -p)$ for the momentum-reversed point. The target is the {doc}`semi-grand distribution
<semi-grand-ensemble>`, extended to momenta,

$$
\pi(z, \mathbf{n}) \propto e^{-\beta H(z,\mathbf{n})} \prod_i e^{\beta\mu_{\mathrm{H}^+} n_i},
\qquad H(z,\mathbf{n}) = U(x,\mathbf{n}) + K(p),
$$

with $K$ the kinetic energy and $\beta = 1/k_\mathrm{B}T$. A forward move from a point $z_0$ in state
$\mathbf{n}$ drives $\lambda: 0 \to 1$ through the protocol of the previous page, alternating a
perturbation (a $\lambda$ update at fixed $z$) with propagation (velocity-Verlet steps at fixed
$\lambda$). Because the protocol and the $\lambda$ schedule are fixed, the switch is a deterministic
function of its starting point, and we write it as a map

$$
\Phi: z_0 \mapsto z_M,
$$

whose endpoint lies in state $\mathbf{n}'$ and is accepted with probability $A(z_0 \to z_M)$. Running
the same construction with the schedule reversed, $\lambda: 1 \to 0$, defines a second deterministic map
$\Phi_\text{rev}$, which is the one the reverse move follows. That reverse move starts from the
momentum-reversed endpoint $\bar z_M$ in state $\mathbf{n}'$. The occupancy change
$\nu_i = n_i' - n_i$ is the quantity defined in the {doc}`acceptance criterion <acceptance-criterion>`.

## Two properties of the propagation

The velocity-Verlet integrator gives these two maps the properties that make the forward and reverse
trajectories correspond exactly.

- $\Phi$ is **symplectic**, so each step preserves phase-space volume (RATTLE maintains this on the
  constrained manifold), and the map therefore has unit Jacobian.
- $\Phi$ is **time-reversible**, so running the reversed protocol from the momentum-reversed endpoint
  retraces the forward trajectory and returns the momentum-reversed starting point,
  $\Phi_\text{rev}(\bar z_M) = \bar z_0$.

The second property needs one more ingredient than the integrator. A perturbation changes the
Hamiltonian, not the phase-space point, so $\Phi$ is the composition of the propagation blocks at the
successive values of $\lambda$, and $\Phi_\text{rev}$ retraces it only if the sequence of blocks read
backwards is the same sequence. Protonica's segment therefore propagates half its steps at the current
$\lambda$, perturbs, and propagates the other half at the new one
({data}`~protonica.integrator.SEGMENT_ORDER_SYMMETRIC`, the default), which makes the whole switch a
palindrome: half a block at $\lambda_0$, full blocks at $\lambda_1,\dots,\lambda_{M-1}$, half a block at
$\lambda_M$. A segment that perturbs first and then propagates the whole block
({data}`~protonica.integrator.SEGMENT_ORDER_PERTURB_FIRST`, the original order) propagates at every
$\lambda$ but $\lambda_0$, while its reversed protocol propagates at every $\lambda$ but $\lambda_M$; the
reverse move is then the time reversal of the forward switch only up to one block moved from one end
of the switch to the other. An equilibrium-sampled Crooks test cannot see this residual, because the
misplaced block is a propagation at a fixed end state that preserves that state's distribution; it
biases the chain only through the correlation between the end point of one move and the start of the
next attempt, and the bias is small whenever the chain re-thermalizes between attempts. The test suite
checks the round trip of both orders directly (`protonica/tests/test_segment_order.py`).

The only randomness in the move is therefore the initial draw of $z_0$ from the target and the
accept/reject decision.

Both properties are statements about exact arithmetic, and neither holds exactly in floating point.
{doc}`Finite precision <finite-precision>` sets out what this does and does not change, and why the
chain remains unbiased.

## The energy change is the work

At fixed $\lambda$ the Hamiltonian is conserved by the velocity-Verlet propagation, so potential and
kinetic energy exchange freely during propagation while their sum does not change. Only the perturbation
steps change the total energy, each by

$$
w_k = U_{\lambda_{k+1}}(x_k) - U_{\lambda_k}(x_k),
$$

which are the same increments that define the work. Summed over the switch, the change in the
Hamiltonian from start to end is the accumulated work,

$$
H(z_M, \mathbf{n}') - H(z_0, \mathbf{n}) = \sum_{k=0}^{M-1} w_k = W.
$$

Conservation under the propagation is a property of the continuous dynamics. A finite timestep leaves a
residual, the shadow work, which the accumulated $W$ does not contain, so the identity above holds to
within that residual rather than identically. Symplecticity keeps the residual bounded rather than
allowing it to accumulate over the switch, and {doc}`finite precision <finite-precision>` takes up its
size and its consequences.

## Detailed balance fixes the acceptance

Detailed balance for the composite move, in which the trajectory is generated and then accepted, reads

$$
\pi(z_0, \mathbf{n})\, A(z_0 \to z_M) = \pi(\bar z_M, \mathbf{n}')\, A(\bar z_M \to \bar z_0),
$$

with no generation weights on either side, because the trajectories are deterministic and the map has
unit Jacobian. The acceptance ratio is then the ratio of the target weights at the two endpoints.
Because the kinetic energy is unchanged by the momentum reversal,

$$
\frac{A(z_0 \to z_M)}{A(\bar z_M \to \bar z_0)} = \frac{\pi(\bar z_M, \mathbf{n}')}{\pi(z_0, \mathbf{n})}
= e^{-\beta\left[H(z_M,\mathbf{n}') - H(z_0,\mathbf{n})\right]} \prod_i e^{\beta\mu_{\mathrm{H}^+}\nu_i}
= e^{-\beta W} \prod_i e^{\beta\mu_{\mathrm{H}^+}\nu_i},
$$

using the result above. The remaining chemical factor is the one that appeared in the instantaneous
derivation, and it becomes the chemical bias by the same reference-compound argument (see the
{doc}`acceptance criterion <acceptance-criterion>`). The Metropolis choice

$$
A(z_0 \to z_M) = \min\!\left\{1,\; e^{-\beta\left(W + \sum_i \nu_i\left[k_\mathrm{B}T\ln 10\,(\mathrm{pH}-\mathrm{p}K^\text{ref}_{a,i}) + \Delta G^\text{ref}_{\mathrm{A}^-,i}\right]\right)}\right\}
$$

satisfies this ratio, because time-reversibility gives the reverse switch the work $-W$ while the
reverse move carries the opposite occupancy change $-\nu_i$, so that its acceptance argument is the
negative of the forward one. This is the criterion of the previous page.

## The momentum reversal and the structural integrator

A rejected move leaves the chain at the momentum-reversed starting point $\bar z_0$ (Nilmeier et al.,
PNAS 2011), and the structural sampling between moves keeps the chain in the target distribution when
it is reversible under the same reversal. What "momentum-reversed" means depends on the variables the
structural integrator keeps. OpenMM's `LangevinMiddleIntegrator`, which
{func}`~protonica.integrator.createCpHMDIntegrator` uses, is a leapfrog scheme: it keeps
$(x(t), u)$ with $u = v(t-\Delta t/2)$, the velocity half a step behind the positions, while the
switch's velocity-Verlet propagator works with the synchronous velocity

$$
v = S(u) = u + \frac{\Delta t\, F(x)}{2m}.
$$

The switch therefore starts from $S(u_0)$, with the forces at $x_0$ in the old protonation state, and an
accepted switch hands its end point back to the structural integrator as $S^{-1}(v_M) = v_M - \Delta t\,
F(x_M)/2m$, with the forces of the new state. In these variables the reversal is

$$
R = S^{-1}\circ(-1)\circ S:\ (x, u) \mapsto \left(x,\ -u - \frac{\Delta t\, F(x)}{m}\right),
$$

the negated velocity half a step ahead, and $\bar z$ means $R$ applied to $z$. $R$ is an involution, the
leapfrog's own time reversal (one frictionless step from $R(x(t), u)$ lands on $x(t-\Delta t)$), and the
friction and noise of the integrator are symmetric under it. A rejected move restores $x_0$ and sets
$R(u_0)$, computed with the old state's forces before the switch
({func}`~protonica.ncmc.leapfrogReversedVelocities`); every change of velocities is projected onto the
constraints. A structural integrator that keeps synchronous velocities needs no conversion and is
reversed by $u \mapsto -u$; Protonica treats any integrator it does not know to be leapfrog that way and
warns unless it is a `CustomIntegrator`.

Both conversions matter in practice. Negating the stored half-step velocity, which is not a time
reversal, adds on average $\Delta t^2\langle F^2\rangle/2m$ of kinetic energy per rejection, about a
tenth of $k_\mathrm{B}T/2$ for a hydrogen's bending or a heavy atom's stretching at 2 fs: with an attempt
every 50 steps that heated a capped histidine in water until the integration failed within a few dozen
rejections. Handing velocities between the two conventions unconverted at the ends of an accepted
switch heats the mobile atoms the same way, by the mismatch $\Delta t F/2m$ at each end. With the
conversions, an accepted switch between two identical states retraces frictionless structural sampling
of the same length and step, step for step (`protonica/tests/test_ncmc.py`). The conversions apply
when the switch propagates with velocity Verlet; the hybrid engine's thermostatted relaxation
propagator is an LFMiddle one, keeps half-step velocities like the structural integrator, and is not
converted.

## A two-stage acceptance: the inherent-pKa pre-screen

The criterion above runs the switch for every proposed change and tests it afterwards. Nothing in the
derivation requires the test to come in one piece. Write the acceptance ratio as $\mathcal R(z_0)$,
the exponential in the Metropolis choice, and let $g(\mathbf n \to \mathbf n')\in(0,1]$ be any
function of the two protonation states and the pH. The two-stage move runs the switch with
probability $g$ (stage 1; a move stopped here is a rejection, with the momentum reversal) and accepts a
switch that was run with

$$
A_2 = \min\left\{1,\ \mathcal R(z_0)\,\frac{g(\mathbf n' \to \mathbf n)}{g(\mathbf n \to \mathbf n')}\right\}
\qquad\text{(stage 2)}.
$$

The total acceptance $g\,A_2 = \min\{g,\ \mathcal R\, g'\}$, writing $g' = g(\mathbf n' \to \mathbf n)$ for
the reverse move, gives the flux
$\pi(z_0)\,g\,A_2 = \min\{\pi(z_0)\,g,\ \pi(\bar z_M)\,g'\}$, which is symmetric under the exchange of
the two end points because $\pi(\bar z_M)/\pi(z_0) = \mathcal R(z_0)$; detailed balance therefore
holds for every $g$, and $g$ only decides how many switches are run and what the correction costs in
acceptance. This is delayed-acceptance Monte Carlo (Christen and Fox, J. Comput. Graph. Stat. 14, 795,
2005) applied to the nonequilibrium switch.

Protonica's {class}`~protonica.prescreen.InherentPKaPrescreen` takes $g$ from the chemical term of
the move with an inherent p$K_\mathrm{a}$ in place of the reference one and without the reference
free energies,

$$
g(\mathbf n \to \mathbf n') = \min\left\{1,\ e^{\,c}\exp\!\Big[-\sum_i \nu_i \ln 10\,\big(\mathrm{pH} - \mathrm{p}K^{(\mathrm{inh})}_{a,i}\big)\Big]\right\},
$$

with a leniency $c \ge 0$; writing
$b = k_\mathrm{B}T\sum_i \nu_i \ln 10\,(\mathrm{pH} - \mathrm{p}K^{(\mathrm{inh})}_{a,i})$ for the
inherent term, $g = \min\{1, e^{\,c - b/k_\mathrm{B}T}\}$. At $c = 0$ and with the reference
p$K_\mathrm{a}$ as inherent value the two stages are $\min\{1, e^{-b/k_\mathrm{B}T}\}$ and
$\min\{1, \mathcal R\, e^{+b/k_\mathrm{B}T}\}$, for either sign of $b$: the Metropolis test on the
inherent term followed by the switch tested against a Hamiltonian shifted by the same term, which is
the two-step inherent-p$K_\mathrm{a}$ algorithm of Chen and Roux (J. Chem. Theory Comput. 11, 3919,
2015) as implemented in NAMD (Radak et al., J. Chem. Theory Comput. 13, 5933, 2017). As Chen and
Roux state, the inherent p$K_\mathrm{a}$ cancels in the product, so the scheme is rigorously valid
for an arbitrarily assigned value, and the true value of the site is the most efficient choice. The
leniency is Protonica's addition: a product of two Metropolis factors is at most the single factor
on their sum, so at $c = 0$ the split gives away acceptance whenever the chemical term and the work
pull in opposite directions, an unfavorable change the switch would have carried and a favorable
one the switch makes uphill. A leniency restores the one-piece test for $|b| \le c\,k_\mathrm{B}T$ on
either side, and one to two $k_\mathrm{B}T$ recovers most of what is lost. Because $g$ depends on the
states and the pH only, the correction $g'/g$ needs nothing from the end point of the switch, and the
screen costs nothing to evaluate. A screen that depends on the configuration is possible under the
same flux argument, with $g$ evaluated at the momentum-reversed end point for the reverse move, but is
not part of the package.

## Why the switch length is only efficiency

The derivation nowhere assumed a particular number of segments or amount of propagation. It holds for
any switch, from a single instantaneous jump to an arbitrarily slow drive. The switch length therefore
changes only the acceptance rate, never the sampled distribution. The magnitude of the improvement is
quantified by the Jarzynski relation $\langle e^{-\beta W}\rangle = e^{-\beta\Delta F}$ and the Crooks
theorem behind it, in which $\Delta F$ is the equilibrium free-energy difference between the two
protonation states (at the fixed positions of what the switch holds, if it holds anything). A slower switch concentrates the work near $\Delta F$,
lowering both $\langle W \rangle$ and its variance and thereby raising acceptance, whereas a faster
switch is cheaper per attempt. The exactness of the sampling does not rest on these relations, since it follows already
from the detailed balance above.

Two requirements complete the picture. First, a rejected move returns the system to the
momentum-reversed starting point rather than discarding the switch, which is the reason the default
protocol reverses the momenta on rejection. (New velocities from the Maxwell-Boltzmann distribution do as
well, but only if they are drawn after the accepted moves too.) Second, the proposal has to be as likely backwards as
forwards, as the {doc}`acceptance criterion <acceptance-criterion>` assumes. That of a single site does not depend on the
geometry, so every atom may move. A proton transfer pairs neighbors: it needs the titrating residues held fixed during the
switch, so that the geometry that defines the pair is identical in the two directions.

```{seealso}
The deterministic switch integrator and its momentum handling are in {mod}`protonica.integrator`. The
protocol and the work accumulator are in {mod}`protonica.ncmc`, and the parameter path they drive is
delivered by {mod}`protonica.offsets` (see {doc}`parameter offsets <parameter-offsets>`). What becomes of
the velocities when a move is decided is the engine's `rejectionVelocities`
(see {doc}`../guide/titration-settings`).
```

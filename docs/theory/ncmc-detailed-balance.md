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

## Why the switch length is only efficiency

The derivation nowhere assumed a particular number of segments or amount of propagation. It holds for
any switch, from a single instantaneous jump to an arbitrarily slow drive. The switch length therefore
changes only the acceptance rate, never the sampled distribution. The magnitude of the improvement is
quantified by the Jarzynski relation $\langle e^{-\beta W}\rangle = e^{-\beta\Delta F}$ and the Crooks
theorem behind it, in which $\Delta F$ is the equilibrium free-energy difference between the two
protonation states at the fixed solute geometry. A slower switch concentrates the work near $\Delta F$,
lowering both $\langle W \rangle$ and its variance and thereby raising acceptance, whereas a faster
switch is cheaper per attempt. The exactness of the sampling does not rest on these relations, since it follows already
from the detailed balance above.

Two requirements complete the picture. First, a rejected move returns the system to the
momentum-reversed starting point rather than discarding the switch, which is the reason the default
protocol reverses the momenta on rejection. Second, the titrating residues are held fixed during the
switch, so the neighbor geometry that defines the proposal is identical in the forward and reverse
directions, keeping the proposal ratio symmetric as assumed in the {doc}`acceptance criterion
<acceptance-criterion>`.

```{seealso}
The deterministic switch integrator and its momentum handling are in {mod}`protonica.integrator`. The
protocol and the work accumulator are in {mod}`protonica.ncmc`, and the parameter path they drive is
delivered by {mod}`protonica.offsets` (see {doc}`parameter offsets <parameter-offsets>`). The velocity
treatment on rejection is the `rejection_velocities` option (see {doc}`../guide/titration-settings`).
```

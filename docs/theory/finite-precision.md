# Finite precision: chaos, the shadow Hamiltonian, and the chain

The {doc}`ncmc-detailed-balance` derives the acceptance criterion from two properties of the switching
propagator. It is symplectic, so the forward map has unit Jacobian, and it is time-reversible, so
reversing the momenta and running the protocol backwards retraces the forward trajectory exactly. Both
statements are theorems about exact arithmetic. Neither holds exactly in floating point, and molecular
dynamics is chaotic, so the departures do not stay small. This page sets out what actually breaks, what
does not, and why the sampled distribution is nonetheless the one the previous page derived.

## The trajectory is chaotic

A molecular system has a positive maximal Lyapunov exponent: two trajectories started from
configurations differing by $\delta_0$ separate as

$$
\delta(t) \sim \delta_0\, e^{\lambda t},
$$

with $\lambda$ of order a few inverse picoseconds for a solvated biomolecule. A difference introduced at
the level of double-precision round-off, $\delta_0 \sim 10^{-16}$, therefore grows to order unity in a
few tens of picoseconds, which is comparable to the length of one NCMC switch at the default settings.
Any change that perturbs the arithmetic at all will, given a switch or two, produce a completely
different trajectory.

Several such changes are unavoidable and none of them is a defect:

The parameter-offset delivery of {doc}`parameter-offsets` computes an effective charge as
$q^\text{base} + \lambda\,\Delta q$ where the direct route stored the state's charge outright. The two
agree to about one unit in the last place, so the two implementations are not bit-identical, and a run
made before the migration will not reproduce step for step afterwards.

Single and mixed precision change the arithmetic more coarsely still, and on the GPU the order of the
force reduction is not fixed between runs unless determinism is explicitly requested, so even the same
binary on the same hardware need not reproduce its own trajectory.

The useful conclusion is that a trajectory is not a reproducible object and was never meant to be
treated as one. What must be reproducible, to within statistical error, are the ensemble averages: the
protonation-state populations, and the p$K_a$ values derived from them.

## The trajectory is not reversible either

Reversibility fails for reasons that are independent of chaos, and chaos then amplifies the failure.
Floating-point addition is not associative, so a position update followed by its exact negation does
not return the original bits; bitwise-reversible integration requires fixed-point or integer arithmetic,
which is not what any production engine uses. The RATTLE projections in the switching propagator
(`_createNCMCPropagator` in {mod}`protonica.integrator`) are iterative to a tolerance rather than exact,
so the reverse leg need not converge to the same point. And the nondeterministic reduction order noted
above applies equally to the reverse leg.

Each of these is an $O(10^{-16})$ effect per step, but the Lyapunov factor $e^{\lambda t}$ acts on them
too. Integrating forward for a full switch, reversing the momenta, and integrating forward again would
not return anywhere near the starting configuration. In the strict sense, then, the answer to whether
the trajectory is reversible in our floating-point representation is no.

## The shadow Hamiltonian

Before drawing conclusions from that, it is worth being precise about what a symplectic integrator does
guarantee, because the situation is much better than "the trajectory is wrong".

Backward error analysis shows that a symplectic integrator with timestep $\Delta t$ does not conserve
the Hamiltonian $H$, but it does conserve a nearby *shadow* (or modified) Hamiltonian

$$
\tilde H = H + \Delta t^2 H_2 + \Delta t^4 H_4 + \dots
$$

to a residual that is exponentially small in $\Delta t$, and it does so over exponentially long times.
The discrete trajectory is thus very nearly an exact trajectory of a slightly different Hamiltonian. Two
consequences matter here. The energy error of velocity Verlet oscillates within a bounded envelope
instead of drifting secularly, which is the practical reason symplectic integrators are used for long
simulations at all. And the distribution actually sampled is the equilibrium distribution of $\tilde H$
rather than of $H$, displaced by $O(\Delta t^2)$: a systematic, timestep-controlled offset, not a random
walk away from the truth.

The companion statement for the chaotic divergence is the shadowing property: although the computed
trajectory departs from the exact trajectory of its own initial condition, it stays close to an exact
trajectory of a *nearby* initial condition. Since the initial condition was itself drawn from the
equilibrium distribution and carries no special status, a shadowing trajectory samples the same
ensemble. This is the reason averages are reproducible while trajectories are not. It should be said
that shadowing is proved only for uniformly hyperbolic systems, and molecular systems are not known to
satisfy the hypotheses, so this is a well-supported working picture rather than a theorem about our
case.

## Three things keep the chain unbiased

The switch is a Monte Carlo move, and what has to be right is the Markov chain, not any individual
trajectory. Three features of the implementation keep the failures above out of the sampling.

The reverse trajectory is never integrated. The reverse switch appears in the derivation of the
acceptance criterion as a theoretical device, and the algorithm never runs it. Before the switch,
`cache_state` snapshots the positions, velocities, and box vectors; on rejection, `NCMCMove.reject`
writes the cached positions back and negates the cached velocities (both in {mod}`protonica.ncmc`). The
momentum flip that detailed balance requires is therefore realized exactly, by copying saved numbers,
and the irreversibility of the integrator never enters the reject path.

The acceptance depends only on the realized forward path. The protocol work
$W = \sum_k [U_{\lambda_{k+1}}(x_k) - U_{\lambda_k}(x_k)]$ is a functional of the one trajectory that
was actually generated, accumulated segment by segment at fixed coordinates. Nothing in the accept or
reject decision compares a forward trajectory with a reverse one, so there is no quantity in the
algorithm into which the Lyapunov amplification can feed. A different trajectory is simply a different,
equally valid sample of the switch, with its own work.

The observables are ensemble averages, and the momenta are resampled between moves. Protonation-state
populations are averages over the chain, which the shadowing picture above leaves intact. Between
titration attempts the structural sampling runs on the Langevin thermostat at index 0 of the compound
integrator (see {mod}`protonica.integrator`), which draws fresh stochastic forces continuously. This
matters for more than ergodicity: a stochastic thermostat prevents any residual, systematic effect of
the switch's imperfect reversibility from accumulating coherently from one move to the next.

The same reasoning underwrites hybrid Monte Carlo, which has used finite-precision symplectic
trajectories inside an exact Metropolis test for decades. Constant-pH NCMC is that construction with a
$\lambda$ schedule added.

## What is worth controlling instead

The errors that deserve attention are not the round-off ones.

The finite timestep is the leading systematic error, entering as the $O(\Delta t^2)$ shift from $H$ to
$\tilde H$. It is many orders of magnitude larger than round-off and it is the quantity a shorter
timestep buys down. It is also bounded rather than accumulating, thanks to the symplecticity of
velocity Verlet.

Precision matters for the work, for a specific and avoidable reason. The work is a sum of *differences*
of large PME energies, so the quantity of interest is small compared with the numbers it is computed
from. In single precision those differences are dominated by round-off, which biases the work, the
acceptance, and hence the calibrated $\Delta G_\text{ref}$. This is why production and calibration
should use mixed or double precision on CUDA, and `test_cuda_platform.py` both asserts that mixed
precision tracks double and prints the single-precision gap that motivates the recommendation.

## What the tests pin

Two properties survive finite precision unchanged and are checked directly. With the propagation turned
off, the coordinates are fixed, the work sum telescopes, and the switch must return exactly
$W = U_1(x_0) - U_0(x_0)$: this is an arithmetic identity about the perturbation alone, free of both
chaos and integrator error, and it is asserted on the Reference platform and again on CUDA
(`test_cuda_offset_switch_work_telescopes_to_delta_U`). And selecting a protonation state through the
offset globals must reproduce the energy of a system built directly in that state, to platform
precision, at single, mixed, and double precision alike
(`test_cuda_offset_switch_matches_direct_build_per_state`). Bitwise equality is not asserted anywhere,
because it is not a property the method has or needs.

```{seealso}
The switching propagator and its constraint handling are in {mod}`protonica.integrator`; the snapshot,
restore, and momentum-flip machinery is in {mod}`protonica.ncmc`. The timestep and the switch length are
set through the driver (see {doc}`../guide/titration-settings`). Precision is a platform property, set
with `platform_properties={"Precision": "mixed"}` when the simulation is built (see
{doc}`../guide/running-cphmd`).
```

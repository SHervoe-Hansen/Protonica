# Finite precision: chaos, the shadow Hamiltonian, and the chain

The {doc}`detailed balance of the NCMC switch <ncmc-detailed-balance>` derives the acceptance
criterion from two properties of the switching propagator. It is symplectic, so the forward map has
unit Jacobian, and it is time-reversible, so reversing the momenta and running the protocol
backwards retraces the forward trajectory exactly. Both statements are theorems about exact
arithmetic. Neither holds exactly in floating point, and molecular dynamics is chaotic, so the
departures do not remain small. This page sets out what actually fails, what does not, and why the
sampled distribution is nonetheless the one the previous page derived.

## The trajectory is chaotic

A molecular system has a positive maximal Lyapunov exponent $\Lambda$, written with a capital to keep it
clear of the switching parameter $\lambda$, so that two trajectories started from configurations
differing by $\delta_0$ separate as

$$
\delta(t) \sim \delta_0\, e^{\Lambda t},
$$

with $\Lambda$ of order a few inverse picoseconds for a solvated biomolecule. A difference introduced at
the level of double-precision round-off, $\delta_0 \sim 10^{-16}$, therefore grows to order unity within
a few tens of picoseconds, which is comparable to the length of one NCMC switch at the default settings.
Any change that perturbs the arithmetic will consequently produce a completely different trajectory
within a switch or two.

Several such changes are unavoidable, and none of them constitutes a defect. The {doc}`parameter-offset
delivery <parameter-offsets>` computes an effective charge as $q^\text{base} + \lambda\,\Delta q$,
whereas the direct route stored the state's charge outright. The two agree to about one unit in the last
place, so the two implementations are not bit-identical, and a run performed before the migration will
not reproduce step for step afterwards. Single and mixed precision alter the arithmetic more coarsely
still. On the GPU the order of the force reduction is moreover not fixed between runs unless determinism
is explicitly requested, so even the same binary on the same hardware need not reproduce its own
trajectory.

The useful conclusion is that a trajectory is not a reproducible object and was never intended to be
treated as one. What must be reproducible, to within statistical error, are the ensemble averages,
namely the protonation-state populations and the $\mathrm{p}K_a$ values derived from them.

## The trajectory is not reversible either

Reversibility fails for reasons that are independent of chaos, and chaos then amplifies the failure.
Floating-point addition is not associative, so a position update followed by its exact negation does
not return the original bits. Bitwise-reversible integration requires fixed-point or integer arithmetic,
which is not what any production engine uses. The RATTLE projections in the switching propagator
(`_createNCMCPropagator` in {mod}`protonica.integrator`) are iterative to a tolerance rather than exact,
so the reverse leg need not converge to the same point. The nondeterministic reduction order noted above
applies equally to the reverse leg.

Each of these is an $O(10^{-16})$ effect per step, but the Lyapunov factor $e^{\Lambda t}$ acts on them
too. Integrating forward for a full switch, reversing the momenta, and integrating forward again would
not return anywhere near the starting configuration. In the strict sense, then, the answer to whether
the trajectory is reversible in our floating-point representation is no.

## The shadow Hamiltonian

The computed trajectory is neither exact nor time-reversible, but it is not arbitrary either.
Backward error analysis makes precise the sense in which it remains faithful to the underlying dynamics.
A symplectic integrator with timestep $\Delta t$ does not conserve the Hamiltonian $H$, but instead
conserves a nearby *shadow* (or modified) Hamiltonian,

$$
\tilde H = H + \Delta t^2 H_2 + \Delta t^4 H_4 + \dots.
$$

The series is asymptotic rather than convergent, so the statement to be precise about is that a suitable
truncation of it is conserved to within a residual of order $e^{-c/\Delta t}$, and that the bound holds
over times exponentially long in $1/\Delta t$. The discrete trajectory is therefore very nearly an exact
trajectory of a slightly perturbed Hamiltonian.

Three consequences follow.
First, the energy error oscillates within a bounded envelope rather than accumulating secularly, which is
the reason symplectic integrators are employed for long simulations.
Second, the sampled distribution is the equilibrium distribution of $\tilde H$ rather than that of $H$.
The discretization therefore enters as a systematic displacement of order $\Delta t^2$, controlled by the
timestep and reduced by shortening it, rather than as an uncontrolled drift away from the target
distribution.
Third, the propagation segments of a switch do not conserve $H$ exactly, and the difference is the shadow
work that the {doc}`detailed-balance derivation <ncmc-detailed-balance>` sets aside. Because the
accumulated $W$ counts the perturbation steps alone, that residual is left out of the acceptance
argument. The bounded envelope of the first consequence is what keeps it from growing with the length of
the switch, so it remains a timestep-controlled $O(\Delta t^2)$ term rather than one that worsens as
segments are added.

The chaotic divergence discussed above has a corresponding statement in the *shadowing* property.
Although the computed trajectory departs from the exact trajectory of its own initial condition, it
remains close to the exact trajectory of a neighboring initial condition.
Because that initial condition was itself drawn from the equilibrium distribution and holds no privileged
status, a shadowing trajectory samples the same ensemble.
This is the reason ensemble averages are reproducible while individual trajectories are not.
Shadowing has, however, only been proven for uniformly hyperbolic systems, and molecular systems are not
known to satisfy the required hypotheses.
The argument should therefore be regarded as a well-supported working picture rather than a rigorous
theorem for the present case.

## Three features keep the chain unbiased

The switch is a Monte Carlo move, so what must be correct is the Markov chain rather than any individual
trajectory. Three features of the implementation keep the failures described above out of the sampling.

First, the reverse trajectory is never integrated. The reverse switch appears in the derivation of the
acceptance criterion as a theoretical device, and the algorithm never executes it. Before the switch,
`cacheState` snapshots the positions, velocities, and box vectors. On rejection, `NCMCMove.reject`
writes the cached positions back and sets the momentum reversal of the cached velocities, computed from
them and the forces at the cached positions before the switch, both in {mod}`protonica.ncmc` (see
{doc}`ncmc-detailed-balance` for the reversal of the structural integrator's leapfrog velocities). The
momentum flip that detailed balance requires is therefore realized from saved numbers, and the
irreversibility of the integrator never enters the reject path. One related detail is worth
knowing when the reverse trajectory *is* integrated, as the round-trip tests do: the LFMiddle Langevin
step of the structural sampling leaves the velocities slightly off the constraint manifold (its random
kick follows its velocity-constraint step). The move projects every velocity it sets onto the
constraints, the switch's starting velocity included, so a round trip started from a running
simulation returns the projected reversal of the starting velocities exactly, not their raw reversal;
neither the work nor the trajectory of the mobile atoms depends on the discarded component, and the
positions and the work return exactly.

Second, the acceptance depends only on the realized forward path. The protocol work
$W = \sum_k [U_{\lambda_{k+1}}(x_k) - U_{\lambda_k}(x_k)]$ is a functional of the single trajectory that
was actually generated, accumulated segment by segment at fixed coordinates. Nothing in the accept or
reject decision compares a forward trajectory with a reverse one, so there is no quantity in the
algorithm into which the Lyapunov amplification can feed. A different trajectory is simply a different
and equally valid sample of the switch, carrying its own work.

Third, the observables are ensemble averages, and the momenta are resampled between moves.
Protonation-state populations are averages over the chain, which the shadowing picture above leaves
intact. Between titration attempts the structural sampling runs on the Langevin thermostat at index 0 of
the compound integrator (see {mod}`protonica.integrator`), which draws fresh stochastic forces
continuously. This matters for more than ergodicity, because a stochastic thermostat prevents any
residual systematic effect of the switch's imperfect reversibility from accumulating coherently from one
move to the next.

The same reasoning underwrites hybrid Monte Carlo, which has employed finite-precision symplectic
trajectories inside an exact Metropolis test for decades. Constant-pH NCMC is that construction with a
$\lambda$ schedule added.

## What is worth controlling instead

The errors that deserve attention are not those arising from round-off.

The finite timestep is the leading systematic error, entering as the $O(\Delta t^2)$ shift from $H$ to
$\tilde H$. It is many orders of magnitude larger than round-off, and it is the quantity that a shorter
timestep reduces. It is also bounded rather than accumulating, owing to the symplecticity of velocity
Verlet.

Precision matters for the work, for a specific and avoidable reason.

```{important}
The work is a sum of *differences* of large PME energies, so the quantity of interest is small compared
with the numbers from which it is computed. In single precision those differences are dominated by
round-off, which biases the work, the acceptance, and consequently the calibrated
$\Delta G_\text{ref}$. Production and calibration on a GPU should therefore use mixed or double
precision, set with `platformProperties={"Precision": "mixed"}` (together with `platform=`) when the
simulation is built. OpenMM's own default there is single precision, and a simulation with an NCMC engine that
computes in it warns when it is built.
`test_cuda_platform.py` asserts that mixed precision tracks double, and prints the single-precision gap
that motivates the recommendation.
```

## What the tests establish

Two properties survive finite precision unchanged and are checked directly. With the propagation turned
off, the coordinates are fixed, the work sum telescopes, and the switch must return exactly
$W = U_1(x_0) - U_0(x_0)$. This is an arithmetic identity concerning the perturbation alone, free of
both chaos and integrator error, and it is asserted on the Reference platform and again on CUDA
(`test_cuda_offset_switch_work_telescopes_to_delta_U`). Furthermore, selecting a protonation state
through the offset globals must reproduce the energy of a system built directly in that state, to
platform precision, at single, mixed, and double precision alike
(`test_cuda_offset_switch_matches_direct_build_per_state`). Bitwise equality is not asserted anywhere,
because it is not a property the method possesses or requires.

```{seealso}
The switching propagator and its constraint handling are in {mod}`protonica.integrator`. The snapshot,
restore, and momentum-flip machinery is in {mod}`protonica.ncmc`. The timestep and the switch length are
set through the driver (see {doc}`../guide/titration-settings`). Precision is a platform property, set
with `platformProperties={"Precision": "mixed"}` when the simulation is built (see
{doc}`../guide/running-cphmd`).
```

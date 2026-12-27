# Finite precision: chaos, the shadow Hamiltonian, and the chain

The page on the {doc}`detailed balance of the NCMC switch <ncmc-detailed-balance>` derives the acceptance
criterion from two properties of the switching propagator. It is symplectic, so the forward map has unit
Jacobian. It is also time-reversible, so if the momenta are reversed and the protocol is run backwards, it
retraces the forward trajectory exactly. Both statements are theorems about exact arithmetic. Neither of them
holds exactly in floating point, and because molecular dynamics is chaotic, the deviations do not remain small.
This page describes what fails and what does not. It also explains why the sampled distribution is still the one
that was derived on that page.

## The trajectory is chaotic

A molecular system has a positive maximal Lyapunov exponent $\Lambda$, which we write with a capital letter to
distinguish it from the switching parameter $\lambda$. Two trajectories that start from configurations with a
difference of $\delta_0$ therefore separate as

$$
\delta(t) \sim \delta_0\, e^{\Lambda t},
$$

where $\Lambda$ is of the order of a few inverse picoseconds for a solvated biomolecule. A difference at the
level of double-precision round-off, $\delta_0 \sim 10^{-16}$, therefore grows to order unity within a few tens
of picoseconds. This is comparable to the length of one NCMC switch at the default settings. Any change that
perturbs the arithmetic will therefore produce a completely different trajectory within one or two switches.

Several such changes are unavoidable, and none of them is a defect:

- The {doc}`parameter-offset delivery <parameter-offsets>` computes an effective charge as
  $q^\text{base} + \lambda\,\Delta q$, whereas the direct route stores the charge of the state itself. The two
  values agree to about one unit in the last place. The two implementations are therefore not identical bit by
  bit, and one of them does not reproduce a run of the other step for step.
- Single and mixed precision change the arithmetic even more.
- On the GPU, the order in which the forces are summed is not fixed between runs, unless determinism is
  explicitly requested. Even the same program on the same hardware does not necessarily reproduce its own
  trajectory.

A trajectory is therefore not a reproducible object, and it was never intended to be treated as one. Only the
ensemble averages have to be reproducible, to within the statistical error. These are the populations of the
protonation states and the $\mathrm{p}K_a$ values that are derived from them.

## The trajectory is not reversible either

Reversibility fails for reasons that are independent of chaos, and chaos then amplifies the failure.
Floating-point addition is not associative, so a position update followed by its exact negation does not return
the original bits. Integration that is reversible bit by bit requires fixed-point or integer arithmetic, and
OpenMM does not integrate in this way. The RATTLE projections in the switching propagator
(`_createNCMCPropagator` in {mod}`protonica.integrator`) are iterative. They converge to a tolerance and are not
exact, so the reverse leg does not have to converge to the same point. The order of the force summation, which
is not deterministic, affects the reverse leg in the same way.

Each of these effects is very small in a single step. The round-off is $O(10^{-16})$, and the error of the
projections is limited by their tolerance. However, the Lyapunov factor $e^{\Lambda t}$ amplifies them too. If
we integrated forward for a full switch, reversed the momenta, and integrated forward again, we would not return
anywhere near the starting configuration. In the strict sense, the trajectory is therefore not reversible in
floating-point arithmetic.

## The shadow Hamiltonian

The computed trajectory is neither exact nor time-reversible, but it is not arbitrary either. Backward error
analysis shows in which sense it remains faithful to the underlying dynamics. A symplectic integrator with time
step $\Delta t$ does not conserve the Hamiltonian $H$. Instead, it conserves a nearby *shadow* (or modified)
Hamiltonian,

$$
\tilde H = H + \Delta t^2 H_2 + \Delta t^4 H_4 + \dots.
$$

The series is asymptotic and not convergent. The precise statement is that a suitable truncation of it is
conserved to within a residual of order $e^{-c/\Delta t}$, and that this bound holds over times that are
exponentially long in $1/\Delta t$. The discrete trajectory is therefore very nearly an exact trajectory of a
slightly perturbed Hamiltonian. This has three consequences:

1. The energy error oscillates within a bounded envelope and does not accumulate over time. This is why
   symplectic integrators are used for long simulations.
2. The sampled distribution is the equilibrium distribution of $\tilde H$ and not that of $H$. The
   discretization therefore causes a systematic shift of order $\Delta t^2$, which can be reduced with a shorter
   time step. It does not cause an uncontrolled drift away from the target distribution.
3. The propagation segments of a switch do not conserve $H$ exactly. The difference is the shadow work that the
   {doc}`detailed-balance derivation <ncmc-detailed-balance>` sets aside. The accumulated $W$ counts only the
   perturbation steps, so this residual is not part of the acceptance argument. Because the energy error is
   bounded, the residual does not grow with the length of the switch. It remains an $O(\Delta t^2)$ term that is
   controlled by the time step, and it does not become worse when segments are added.

There is a corresponding statement for the chaotic divergence, which is the *shadowing* property. The computed
trajectory departs from the exact trajectory of its own initial condition. However, it remains close to the
exact trajectory of a neighboring initial condition. This initial condition was itself drawn from the
equilibrium distribution and has no special status, so a shadowing trajectory samples the same ensemble. For
this reason, ensemble averages are reproducible and individual trajectories are not.

Shadowing has been proven only for uniformly hyperbolic systems, however, and molecular systems are not known to
satisfy the required hypotheses. The argument should therefore be regarded as a well-supported working picture
and not as a rigorous theorem for the present case.

## Three features keep the chain unbiased

The switch is a Monte Carlo move, so the Markov chain has to be correct and not each individual trajectory.
Three features of the implementation keep the failures described above out of the sampling.

First, the reverse trajectory is never integrated. The reverse switch appears in the derivation of the
acceptance criterion as a theoretical device, and the algorithm never executes it. Before the switch,
`cacheState` stores the positions, the velocities, and the box vectors. On rejection, `NCMCMove.reject` writes
the stored positions back and sets the momentum reversal of the stored velocities. This reversal is computed
from the stored velocities and from the forces at the stored positions before the switch. Both functions are in
{mod}`protonica.ncmc`, and {doc}`ncmc-detailed-balance` describes the reversal of the leapfrog velocities of the
structural integrator. The momentum flip that detailed balance requires is therefore obtained from saved
numbers, and the irreversibility of the integrator never enters a rejection.

One related detail is important if the reverse trajectory *is* integrated, as in the round-trip tests. The
LFMiddle Langevin step of the structural sampling leaves the velocities slightly off the constraint manifold,
because its random kick follows its velocity-constraint step. The move projects every velocity that it sets onto
the constraints, including the starting velocity of the switch. A round trip that starts from a running
simulation therefore returns the projected reversal of the starting velocities, and not their raw reversal. The
discarded component affects neither the work nor the trajectory of the mobile atoms. Such a round trip therefore
recovers the positions and the work up to round-off.

Second, the acceptance depends only on the realized forward path. The protocol work
$W = \sum_k [U_{\lambda_{k+1}}(x_k) - U_{\lambda_k}(x_k)]$ is a functional of the single trajectory that was
actually generated, and it is accumulated segment by segment at fixed coordinates. Nothing in the decision to
accept or reject compares a forward trajectory with a reverse one. The algorithm therefore contains no quantity
that the Lyapunov amplification could affect. A different trajectory is a different and equally valid sample of
the switch, with its own work.

Third, the observables are ensemble averages, and the momenta are resampled between the moves. The populations
of the protonation states are averages over the chain, and the shadowing picture above leaves them intact.
Between the titration attempts, the structural sampling runs with the Langevin thermostat at index 0 of the
compound integrator (see {mod}`protonica.integrator`), which continuously draws new random forces. This is
important for ergodicity, but also for another reason. The reversibility of the switch is imperfect, and a
stochastic thermostat prevents any residual systematic effect of this from accumulating coherently from one move
to the next.

The same reasoning is the basis of hybrid Monte Carlo, which has used finite-precision symplectic trajectories
inside an exact Metropolis test for decades. Constant-pH NCMC is this construction with an additional $\lambda$
schedule.

## The errors that matter

The errors that deserve attention do not come from round-off. The leading systematic error is the finite time
step, which enters as the $O(\Delta t^2)$ shift from $H$ to $\tilde H$. It is many orders of magnitude larger
than round-off, and a shorter time step reduces it. It is also bounded and does not accumulate, because velocity
Verlet is symplectic.

Precision matters for the work, but this problem is specific and can be avoided.

```{important}
The work is a sum of *differences* of large PME energies, so it is small compared with the numbers from which it
is computed. In single precision, these differences are dominated by round-off. This biases the work, the
acceptance, and consequently the calibrated $\Delta G_\text{ref}$. The default of OpenMM on a GPU is single
precision. A `CpHSimulation` therefore computes in mixed precision there, unless its `platformProperties=` name
another precision. If you ask for single precision with an NCMC engine, you get a warning when the simulation is
built. `test_cuda_platform.py` asserts that mixed precision agrees with double precision. It also prints the
error of single precision, which is the reason for this recommendation.
```

## What the tests establish

Two properties also hold in finite precision, and the tests check them directly. First, if the propagation is
turned off, the coordinates are fixed and the work sum telescopes. The switch must then return exactly
$W = U_1(x_0) - U_0(x_0)$. This is an arithmetic identity for the perturbation alone, without any chaos or
integrator error. It is asserted on the Reference platform and again on CUDA
(`test_cuda_offset_switch_work_telescopes_to_delta_U`).

Second, if a protonation state is selected through the offset globals, the energy must be the same as in a
system that is built directly in that state. This is checked to the precision of the platform, in single, mixed,
and double precision (`test_cuda_offset_switch_matches_direct_build_per_state`). Bitwise equality is not
asserted anywhere, because the method neither has nor needs this property.

```{seealso}
The switching propagator and its treatment of the constraints are in {mod}`protonica.integrator`. The code that
stores and restores the coordinates and flips the momenta is in {mod}`protonica.ncmc`. The length of the switch
is a setting of the engine (see {doc}`../guide/titration-settings`), and its time step is that of the integrator
that your script creates. The precision is a property of the platform. It is mixed, unless you name another one
when you build the simulation ({ref}`Running constant-pH MD <platform-and-precision>`).
```

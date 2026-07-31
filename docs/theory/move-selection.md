# Move selection and detailed balance

The {doc}`acceptance-criterion` and {doc}`ncmc-switching` fix the rule for accepting a proposed change
to the occupancy vector $\mathbf{n}$, but they leave open how the proposals themselves are made, and
they lean on an assumption stated but not justified there: that the proposal density cancels from the
acceptance, so a bare Metropolis test suffices. This page constructs the moves that generate the
proposals and shows why that cancellation holds, which turns out to be a more interesting statement than
plain proposal symmetry. Two things have to be handled: a single protonation form is usually
represented by several interchangeable microstates, and a move that couples two sites has to be made
reversible by hand.

## Macrostates, microstates, and degeneracy

A titratable group is described at two levels. Its *macrostate* is the physically distinct protonation
form, identified by which protons it carries and therefore by the reference $\mathrm{p}K_a$ that governs
them; its *microstates* are the interchangeable ways the force field represents that one form. The
number of microstates in a macrostate is its degeneracy $g$.

The carboxylate is the canonical example. A protonated aspartate or glutamate carries one titratable
proton, but the dummy-atom model can place that proton in any of four symmetry-equivalent positions
(syn or anti on either carboxylate oxygen), so the protonated macrostate has $g = 4$ while the
deprotonated form, with no proton to place, has $g = 1$. The four placements share an energy and are
chemically indistinguishable; the degeneracy is an artifact of the representation, not a physical
multiplicity.

Not every set of states at the same proton count is degenerate in this way. The two neutral tautomers
of histidine, HID and HIE, differ in which ring nitrogen is protonated and so titrate with different
$\mathrm{p}K_a$ values; they are genuinely distinct macrostates, not interchangeable microstates, and
have to be sampled as such. Protonica draws the line with a single rule: a state's macrostate is the
sorted tuple of the reference $\mathrm{p}K_a$ values of the protons it carries. A carboxylate has one
$\mathrm{p}K_a$, so its four protonated placements share the signature $(\mathrm{p}K_a)$ and collapse to
one macrostate (the deprotonated state maps to the empty tuple); histidine has two, so
HID $\to (\mathrm{p}K_{a,\delta})$ and HIE $\to (\mathrm{p}K_{a,\varepsilon})$ stay apart, and the doubly
protonated HIP $\to (\mathrm{p}K_{a,\delta}, \mathrm{p}K_{a,\varepsilon})$ is a third. The number of
distinct $\mathrm{p}K_a$ values a residue has is the number of macrostates it can occupy.

## Balanced proposals keep the populations degeneracy-free

Degeneracy has to be handled with care, because the populations a constant-pH simulation reports must
be governed by the energetics and the $\mathrm{p}K_a$, not by how many microstates happen to represent
each macrostate. If the sampler visited states in proportion to the microstate count, the protonated
carboxylate would be favored four to one over its true weight and the apparent $\mathrm{p}K_a$ would
shift; mishandled degeneracy biases the protonation equilibrium directly.

There are two equivalent ways to get it right. The first adds an explicit correction: propose a
microstate uniformly across the whole site, then repair the imbalance in the acceptance by adding
$\ln g_\text{old} - \ln g_\text{new}$ to its exponent. The second shapes the proposal so that no
correction is needed: choose a macrostate uniformly, with probability $1/K$ over the site's $K$
macrostates, and then a microstate uniformly within it. Protonica uses the balanced proposal, which is
why the {doc}`acceptance-criterion` could be written with no degeneracy term.

To see that the balance is exact, write the target weight of a macrostate $\mathbf{n}$ as
$P(\mathbf{n})$, the semi-grand weight of the previous pages, shared equally by each of its
$g(\mathbf{n})$ microstates, so a single microstate $s$ carries weight $P(\mathbf{n})/g(\mathbf{n})$. The
balanced proposal reaches a microstate $s'$ in macrostate $\mathbf{n}'$ with density
$q(s \to s') = 1/[K\,g(\mathbf{n}')]$, and the acceptance uses the plain Metropolis ratio
$P(\mathbf{n}')/P(\mathbf{n})$, with no proposal term. Detailed balance then fixes the sampled microstate
density $\tilde p$ through

$$
\frac{\tilde p(s)}{\tilde p(s')}
= \frac{q(s' \to s)}{q(s \to s')}\,\frac{P(\mathbf{n})}{P(\mathbf{n}')}
= \frac{g(\mathbf{n}')}{g(\mathbf{n})}\,\frac{P(\mathbf{n})}{P(\mathbf{n}')},
$$

so $\tilde p(s) \propto P(\mathbf{n})/g(\mathbf{n})$, uniform across the microstates of a macrostate as it
should be, and the macrostate population recovers

$$
\tilde P(\mathbf{n}) = \sum_{s \in \mathbf{n}} \tilde p(s)
= g(\mathbf{n})\,\frac{P(\mathbf{n})}{g(\mathbf{n})} = P(\mathbf{n}).
$$

The degeneracy cancels: the $1/g(\mathbf{n}')$ that the proposal spreads over the target microstates is
undone exactly by summing the $g(\mathbf{n})$ source microstates back up, leaving the population
proportional to $P(\mathbf{n})$ alone. The moves therefore report $\log q_\text{fwd} = \log q_\text{rev}
= 0$, not because the proposal is symmetric, which it is not whenever $g(\mathbf{n}) \neq g(\mathbf{n}')$,
but because this particular asymmetry, left uncorrected, is precisely what a degeneracy-free population
needs.

```{seealso}
The macrostate signature is assigned by `assign_macrostates` in {mod}`protonica.titration`, and the two
groupings it feeds are `_macrostate_groups` (by macrostate, for single-site moves) and
`_proton_count_groups` (by proton count, for transfers) in {mod}`protonica.moves`. The balanced
single-site proposal is {class}`~protonica.moves.SingleSiteMove`; the acceptance that reads it, including
the general $\log q_\text{rev} - \log q_\text{fwd}$ term that vanishes here, is `_acceptMove` in
{mod}`protonica.titration`.
```

## The move base: single-site changes and proton transfers

Protonica builds every sweep from two moves. A single-site move changes one site, exactly the balanced
proposal above: a macrostate drawn uniformly (the current one included, so a tautomer swap at fixed
proton count is directly proposable and the chain stays ergodic) and a microstate within it. Landing
back on the starting microstate is a valid null proposal, a "stay," counted as a step rather than
retried.

A proton-transfer move couples two neighboring sites, moving a single proton from a donor to an acceptor
so the total proton count is conserved. It is the move that samples zwitterion and salt-bridge exchange,
where one site gives up the proton another takes on. Because a transfer lowers the donor charge by one
and raises the acceptor charge by one, it leaves the net charge of the cell unchanged, unlike a
single-site change, and so perturbs none of the long-range electrostatics as it runs.

Coupling two sites makes the proposal asymmetric in a second way, and reversibility has to be arranged
deliberately. The move first draws a donor direction at random, each site donating with probability
$1/2$, then sends the donor to a form with one fewer proton and the acceptor to one with one more,
choosing a microstate uniformly within each target. Randomizing the direction is what makes the reverse
transfer, acceptor back to donor, proposable by the same move; the factor of $1/2$ is common to both
directions and cancels. If the drawn direction cannot proceed, because the donor has no proton to give
or the acceptor cannot take another, the move returns a null stay rather than flipping to the other
direction, since flipping would spoil that symmetry. The uniform-within-target choice carries the same
degeneracy balance as the single-site move, now on each of the two sites, so the transfer too reports
$\log q = 0$.

## Sweeping the sites without breaking detailed balance

A scheduler turns these two moves into one sweep per NCMC stage, covering every titratable site exactly
once. It partitions the sites into singletons and neighbor pairs: a site with a titrating neighbor is
paired with one and handed to a transfer move, with a set probability, while every other site is handed
a single-site move. Two sites count as neighbors when the closest approach of their titrating hydrogens
falls within a cutoff, 0.2 nm (2 Å) by default, close enough to hydrogen-bond, which is the only
geometry in which a transfer stands any chance of being accepted.

The pairing is where detailed balance could quietly fail, and it is constructed so that it does not. The
neighbor test reads only the geometry of the titrating hydrogens, and in the dummy-atom model those
hydrogens are present as particles in every protonation state, so their positions are a fixed structural
property that does not depend on which state each site is in. The probability of forming any particular
pair is therefore identical in the forward and reverse directions and cancels from the acceptance, with
no graph-formation (Swendsen-Wang) correction and no contribution to $\log q$. This rests on the solute
being held fixed during the NCMC switch, the same condition the {doc}`ncmc-detailed-balance` needs for
the reverse switch to mirror the forward one: only the solvent relaxes, so the geometry that defines the
pairing is the same at both ends of the move. Letting the solute move mid-switch, or letting the pairing
depend on the protonation state, would break the symmetry and demand an explicit correction.

```{seealso}
The transfer move is {class}`~protonica.moves.PairTransferMove` and the sweep is
{class}`~protonica.moves.Scheduler`; the move base and its two knobs, `pair_probability` and
`cutoff_nm`, are set on the Scheduler passed to the simulation, as described in
{doc}`../guide/titration-settings`.
```

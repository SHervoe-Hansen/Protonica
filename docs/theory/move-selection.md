# Move selection and detailed balance

The {doc}`acceptance criterion <acceptance-criterion>` and {doc}`NCMC switching <ncmc-switching>`
fix the rule for accepting a proposed change to the protonation state vector $\mathbf{n}$, but they
leave open how the proposals themselves are made. Moreover, they rely on an assumption stated but
not justified there, namely that the proposal density cancels from the acceptance, so that a bare
Metropolis test suffices. This page constructs the moves that generate the proposals and establishes
when that cancellation holds, which proves to be a more interesting statement than plain proposal
symmetry, along with what the acceptance has to carry in the one case where it does not. Two
features must be handled. A single protonation form is usually represented by several
interchangeable microstates, and a move that couples two sites must be made reversible by
construction.

## Macrostates, microstates, and degeneracy

A titratable group is described at two levels. Its *macrostate* is the physically distinct protonation
form, identified by which protons it carries and therefore by the reference $\mathrm{p}K_a$ entries
that govern them. Its *microstates* are the interchangeable ways the force field represents that one form. The
number of microstates in a macrostate is its degeneracy $g$.

The carboxylate is the canonical example. A protonated aspartate or glutamate carries one titratable
proton, but the dummy-atom model can place that proton in any of four symmetry-equivalent positions
(syn or anti on either carboxylate oxygen). Consequently the protonated macrostate has $g = 4$, whereas
the deprotonated form, having no proton to place, has $g = 1$. The four placements share an energy and
are chemically indistinguishable, so the degeneracy is an artifact of the representation rather than a
physical multiplicity.

Not every set of states at the same proton count is degenerate in this way. The two neutral tautomers of
histidine, HID and HIE, differ in which ring nitrogen is protonated and therefore titrate with different
$\mathrm{p}K_a$ values. They are genuinely distinct macrostates rather than interchangeable microstates,
and must be sampled as such. Protonica draws the distinction with a single rule: a state's macrostate is
the sorted tuple of the *channels* of the protons it carries, where a proton's channel is the entry its
reference $\mathrm{p}K_a$ is read from, its own where the residue has one entry per proton and the
residue's single entry otherwise. A carboxylate has one entry, so its four protonated placements share
one signature and collapse to one macrostate, while the deprotonated state maps to the empty tuple.
Histidine has two, named after the proton each removes, so HID $\to (\mathrm{H}\delta 1)$ and HIE
$\to (\mathrm{H}\varepsilon 2)$ remain distinct, and the doubly protonated HIP
$\to (\mathrm{H}\delta 1, \mathrm{H}\varepsilon 2)$ is a third. It is the entries that make the
distinction and not the values they hold: two channels with the same $\mathrm{p}K_a$ are two tautomers
still, and a $\mathrm{p}K_a$ can be changed without changing which states are one form.

## Balanced proposals keep the populations degeneracy-free

Degeneracy must be handled with care, because the populations a constant-pH simulation reports have to
be governed by the energetics and the $\mathrm{p}K_a$, not by how many microstates happen to represent
each macrostate. If the sampler visited states in proportion to the microstate count, the protonated
carboxylate would be favored four to one over its true weight and the apparent $\mathrm{p}K_a$ would
shift. Mishandled degeneracy therefore biases the protonation equilibrium directly.

There are two equivalent ways to treat this correctly. The first adds an explicit correction, proposing
a microstate uniformly across the whole site and then repairing the imbalance in the acceptance by
adding $\ln g_\text{old} - \ln g_\text{new}$ to its exponent. The second shapes the proposal so that no
correction is needed, choosing a macrostate uniformly with probability $1/K$ over the site's $K$
macrostates, and then a microstate uniformly within it. Protonica uses the balanced proposal, which is
the reason the {doc}`acceptance criterion <acceptance-criterion>` could be written with no degeneracy
term.

To demonstrate that the balance is exact, write the target weight of a macrostate $\mathbf{n}$ as
$P(\mathbf{n})$, the semi-grand weight of the previous pages, shared equally by each of its
$g(\mathbf{n})$ microstates, so that a single microstate $s$ carries weight $P(\mathbf{n})/g(\mathbf{n})$.
Only one site changes in the move considered here, so $\mathbf{n}$ may be read throughout as the
macrostate of that site, the remaining sites being spectators whose factors are common to both
directions and cancel.
The balanced proposal reaches a microstate $s'$ in macrostate $\mathbf{n}'$ with density
$q(s \to s') = 1/[K\,g(\mathbf{n}')]$, and the acceptance uses the plain Metropolis ratio
$P(\mathbf{n}')/P(\mathbf{n})$, with no proposal term. Detailed balance then fixes the sampled microstate
density $\tilde p$ through

$$
\frac{\tilde p(s)}{\tilde p(s')}
= \frac{q(s' \to s)}{q(s \to s')}\,\frac{P(\mathbf{n})}{P(\mathbf{n}')}
= \frac{g(\mathbf{n}')}{g(\mathbf{n})}\,\frac{P(\mathbf{n})}{P(\mathbf{n}')},
$$

so that $\tilde p(s) \propto P(\mathbf{n})/g(\mathbf{n})$, uniform across the microstates of a macrostate
as it should be, and the macrostate population recovers

$$
\tilde P(\mathbf{n}) = \sum_{s \in \mathbf{n}} \tilde p(s)
= g(\mathbf{n})\,\frac{P(\mathbf{n})}{g(\mathbf{n})} = P(\mathbf{n}).
$$

The degeneracy therefore cancels. The factor $1/g(\mathbf{n})$ that the proposal spreads over a
macrostate's microstates is undone exactly by summing those $g(\mathbf{n})$ microstates back up, leaving
the population proportional to $P(\mathbf{n})$ alone. A single-site move therefore hands the acceptance
no proposal correction at all. Writing $\log q_\text{fwd}$ and $\log q_\text{rev}$ for that correction,
which is the part of the proposal density that has to be compensated rather than the density itself, the
move reports $\log q_\text{fwd} = \log q_\text{rev} = 0$, not because the proposal is symmetric, which it
is not whenever $g(\mathbf{n}) \neq g(\mathbf{n}')$, but because this particular asymmetry, left
uncorrected, is precisely what a degeneracy-free population requires.

```{seealso}
The macrostate signature is assigned by `assignMacrostates` in {mod}`protonica.titration`, and the two
groupings it feeds are `_macrostate_groups` (by macrostate, for single-site moves) and
`_macrostates_by_proton_count` (the $K_x(c)$ below, for transfers) in {mod}`protonica.moves`. The
balanced single-site proposal is {class}`~protonica.moves.SingleSiteMove`. The acceptance that reads it,
including the general $\log q_\text{rev} - \log q_\text{fwd}$ term that vanishes for the single-site
move, is `_acceptMove` in {mod}`protonica.titration`.
```

## The move base: single-site changes and proton transfers

Protonica builds every sweep from two moves. A single-site move changes one site, following exactly the
balanced proposal above, with a macrostate drawn uniformly and a microstate drawn within it. The current
macrostate is included among the candidates, so a tautomer swap at fixed proton count is directly
proposable and the chain remains ergodic. Landing back on the starting microstate is a valid null
proposal, a "stay," counted as a step rather than retried.

A proton-transfer move couples two neighboring sites, moving a single proton from a donor to an acceptor
so that the total proton count is conserved. It is the move that samples zwitterion and salt-bridge
exchange, in which one site gives up the proton another takes on. Because a transfer lowers the donor
charge by one and raises the acceptor charge by one, it leaves the net charge of the cell unchanged,
unlike a single-site change, and therefore perturbs none of the long-range electrostatics as it runs.

Coupling two sites makes the proposal asymmetric in two further ways, and reversibility must be arranged
deliberately. The first is the choice of direction. The move draws a donor at random, each site donating
with probability $1/2$, and then sends the donor to a form with one fewer proton and the acceptor to one
with one more. Randomizing the direction is what makes the reverse transfer, from acceptor back to
donor, proposable by the same move, and the factor of $1/2$ is common to both directions and cancels. If
the drawn direction cannot proceed, because the donor has no proton to give or the acceptor cannot
accept another, the move returns a null stay rather than flipping to the other direction, since flipping
would spoil that symmetry.

The second asymmetry does not cancel, and it is the one the single-site move avoids. Within each of the
two sites the transfer again chooses a target macrostate uniformly and then a microstate uniformly
within it, so the within-macrostate $1/g$ is left uncorrected exactly as before and the representational
degeneracy divides out on both sites. The macrostate choice itself, however, ranges only over the target
proton count rather than over the whole site. Write $K_x(c)$ for the number of distinct macrostates site
$x$ possesses at proton count $c$, and $c_\text{d}$ and $c_\text{a}$ for the current proton counts of
donor and acceptor. The forward proposal then selects among $K_\text{d}(c_\text{d}-1)$ and
$K_\text{a}(c_\text{a}+1)$ macrostates, whereas the reverse selects among $K_\text{d}(c_\text{d})$ and
$K_\text{a}(c_\text{a})$. These candidate sets differ in general, so the transfer reports

$$
\log q_\text{fwd} = -\big[\ln K_\text{d}(c_\text{d}-1) + \ln K_\text{a}(c_\text{a}+1)\big],
\qquad
\log q_\text{rev} = -\big[\ln K_\text{d}(c_\text{d}) + \ln K_\text{a}(c_\text{a})\big],
$$

which the acceptance carries as the $\log q_\text{rev} - \log q_\text{fwd}$ term of the
{doc}`acceptance criterion <acceptance-criterion>`. The single-site move escapes this because it draws
its macrostate from the whole site in both directions, so the same $1/K$ appears forward and reverse.
The correction vanishes whenever every proton count of both sites hosts a single macrostate, which among
the shipped residues means everything except histidine, whose one-proton count hosts the two distinct
tautomers HID and HIE.
A transfer between two carboxylates, or between a carboxylate and a lysine, therefore reports
$\log q = 0$ like the single-site move, and histidine is the case that genuinely needs the term.

## Sweeping the sites without breaking detailed balance

A move set turns these two moves into one sweep per NCMC stage, covering every titratable site exactly
once. It partitions the sites into singletons and neighbor pairs. A site with a titrating neighbor is
paired with one and handed to a transfer move, with a set probability (none by default), while every other
site is handed a single-site move. Two sites count as neighbors when the closest approach of their titrating hydrogens
falls within a cutoff, 0.2 nm (2 Å) by default, which is close enough to hydrogen-bond and is the only
geometry in which a transfer stands any chance of being accepted.

The pairing is where detailed balance could quietly fail, and it is constructed so that it does not. The
neighbor test reads only the geometry of the titrating hydrogens, and in the dummy-atom model those
hydrogens are present as particles in every protonation state. Their positions are therefore a fixed
structural property that does not depend on which state each site occupies. The probability of forming
any particular pair is consequently identical in the forward and reverse directions and cancels from the
acceptance, with no graph-formation (Swendsen-Wang) correction and no contribution to $\log q$. This
rests on the titrating residues being held fixed during the NCMC switch. That is a condition on the
*proposal*, and it is the only place in the method where freezing is load-bearing: the
{doc}`detailed-balance derivation <ncmc-detailed-balance>` itself needs the switch to be a
deterministic, volume-preserving, time-reversible map, which it is whichever atoms are pinned. The
engine's `freeze="titratable"` pins no more than the residues hosting a site, which is the least that leaves
the pairing geometry the same at both ends of the move, and `freeze="solute"` pins the whole solute. Letting a
titrating hydrogen move mid-switch, or letting the pairing depend on the protonation state, would break the
symmetry and demand an explicit correction — which is why the default engine, which pins nothing, is admitted
only with a move set that proposes no transfers at all, as the default one, where there is no pairing
probability left to cancel.

```{seealso}
The transfer move is {class}`~protonica.moves.PairTransferMove` and the sweep is
{class}`~protonica.moves.MoveSet`. The move base and its two knobs, `pairProbability` and
`cutoff`, are set on the MoveSet passed to the simulation, as described in
{doc}`../guide/titration-settings`.
```

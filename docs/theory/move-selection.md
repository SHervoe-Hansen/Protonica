# Move selection and detailed balance

The {doc}`acceptance criterion <acceptance-criterion>` and {doc}`NCMC switching <ncmc-switching>` define the
rule for accepting a proposed change of the protonation state vector $\mathbf{n}$. They do not say how the
proposals are made. They also rely on an assumption that they state but do not justify, namely that the proposal
density cancels from the acceptance, so that a plain Metropolis test is sufficient.

This page constructs the moves that generate the proposals and shows when this cancellation holds. The condition
is not the same as a symmetric proposal. The page also shows what the acceptance has to contain in the one case
in which the cancellation does not hold. Two points need care. A single protonation form is usually represented
by several interchangeable microstates, and a move that couples two sites must be made reversible by
construction.

## Macrostates, microstates, and degeneracy

A titratable group is described at two levels. Its *macrostate* is the physically distinct protonation form. It
is identified by the protons that the group carries, and therefore by the reference $\mathrm{p}K_a$ entries that
belong to them. Its *microstates* are the interchangeable ways in which the force field represents this one
form. The number of microstates in a macrostate is its degeneracy $g$.

The carboxylate is the standard example. A protonated aspartate or glutamate carries one titratable proton, but
the dummy-atom model can place this proton in any of four positions (syn or anti on either carboxylate oxygen).
The protonated macrostate therefore has $g = 4$. The deprotonated form has no proton to place, so it has
$g = 1$. The four placements are the same chemical form with a single $\mathrm{p}K_a$. The degeneracy is
therefore an artifact of the representation and not a physical multiplicity.

Not every set of states with the same number of protons is degenerate in this way. The two neutral tautomers of
histidine, HID and HIE, are protonated at different ring nitrogens and therefore titrate with different
$\mathrm{p}K_a$ values. They are distinct macrostates and not interchangeable microstates, and they must be
sampled as such.

Protonica makes this distinction with a single rule. The macrostate of a state is the sorted tuple of the
*channels* of the protons that it carries. The channel of a proton is the entry from which its reference
$\mathrm{p}K_a$ is read. If the residue has one entry per proton, this is the proton's own entry. Otherwise it is
the single entry of the residue. A carboxylate has one entry, so its four protonated placements have the same
tuple and form one macrostate. Its deprotonated state has the empty tuple.

Histidine has two entries, which are named after the protons that they remove. HID therefore has the tuple
$(\mathrm{H}\delta 1)$ and HIE has $(\mathrm{H}\varepsilon 2)$, so the two remain distinct. The doubly
protonated HIP has $(\mathrm{H}\delta 1, \mathrm{H}\varepsilon 2)$ and is a third macrostate. The distinction
depends on the entries and not on their values. Two channels with the same $\mathrm{p}K_a$ are still two
tautomers, and you can change a $\mathrm{p}K_a$ without changing which states belong to one form.

## Balanced proposals keep the populations degeneracy-free

Degeneracy must be handled with care. The populations that a constant-pH simulation reports have to be governed
by the energetics and the $\mathrm{p}K_a$, and not by the number of microstates that represent each macrostate.
If the sampler visited states in proportion to the number of microstates, the protonated carboxylate would be
favored four to one over its true weight, and the apparent $\mathrm{p}K_a$ would shift. An error in the
treatment of the degeneracy therefore biases the protonation equilibrium directly.

There are two equivalent ways to treat the degeneracy correctly. The first one adds an explicit correction. It
proposes a microstate uniformly across the whole site and then repairs the imbalance in the acceptance, by
adding $\ln g_\text{old} - \ln g_\text{new}$ to its exponent. The second one shapes the proposal so that no
correction is needed. It chooses a macrostate uniformly, with probability $1/K$ over the $K$ macrostates of the
site, and then a microstate uniformly within it. Protonica uses this balanced proposal. For this reason, the
{doc}`acceptance criterion <acceptance-criterion>` could be written without a degeneracy term.

To show that the balance is exact, we write $P(\mathbf{n})$ for the target weight of a macrostate $\mathbf{n}$.
This is the semi-grand weight of the previous pages. We assume that the $g(\mathbf{n})$ microstates of the
macrostate share it equally, so a single microstate $s$ has the weight $P(\mathbf{n})/g(\mathbf{n})$. Only one
site changes in this move, so $\mathbf{n}$ can be read as the macrostate of that site. The remaining sites are
spectators. Their factors are the same in both directions and cancel.

The balanced proposal reaches a microstate $s'$ in macrostate $\mathbf{n}'$ with the density
$q(s \to s') = 1/[K\,g(\mathbf{n}')]$. The acceptance uses the plain Metropolis ratio
$P(\mathbf{n}')/P(\mathbf{n})$, without a proposal term. Detailed balance then fixes the sampled microstate
density $\tilde p$ through

$$
\frac{\tilde p(s)}{\tilde p(s')}
= \frac{q(s' \to s)}{q(s \to s')}\,\frac{P(\mathbf{n})}{P(\mathbf{n}')}
= \frac{g(\mathbf{n}')}{g(\mathbf{n})}\,\frac{P(\mathbf{n})}{P(\mathbf{n}')},
$$

so that $\tilde p(s) \propto P(\mathbf{n})/g(\mathbf{n})$. This is uniform across the microstates of a
macrostate, as it should be, and the macrostate population becomes

$$
\tilde P(\mathbf{n}) = \sum_{s \in \mathbf{n}} \tilde p(s)
= g(\mathbf{n})\,\frac{P(\mathbf{n})}{g(\mathbf{n})} = P(\mathbf{n}).
$$

The degeneracy therefore cancels. The proposal spreads the factor $1/g(\mathbf{n})$ over the microstates of a
macrostate, and the sum over these $g(\mathbf{n})$ microstates removes it exactly. The population is then
proportional to $P(\mathbf{n})$ alone. If the microstates differ in energy, the stored reference energy accounts
for this (see {doc}`reference free energies <dgref-calibration>`).

A single-site move therefore needs no proposal correction in the acceptance. We write $\log q_\text{fwd}$ and
$\log q_\text{rev}$ for this correction. It is only the part of the proposal density that has to be compensated,
and not the density itself. The move reports $\log q_\text{fwd} = \log q_\text{rev} = 0$. This does not mean
that the proposal is symmetric. It is asymmetric whenever $g(\mathbf{n}) \neq g(\mathbf{n}')$. This asymmetry is
left uncorrected because it is exactly what makes the populations independent of the degeneracy.

```{seealso}
The macrostate of each state is assigned by `assignMacrostates` in {mod}`protonica.titration`. Two functions in
{mod}`protonica.moves` use it. `_macrostate_groups` groups the states by macrostate, for the single-site moves.
`_macrostates_by_proton_count` also groups them by proton count, for the transfers (see $K_x(c)$ below). The
balanced single-site proposal is {class}`~protonica.moves.SingleSiteMove`. The acceptance is `_acceptMove` in
{mod}`protonica.titration`. It contains the general term $\log q_\text{rev} - \log q_\text{fwd}$, which vanishes
for the single-site move.
```

## The two moves: single-site changes and proton transfers

Protonica builds every sweep from two moves. A single-site move changes one site and follows exactly the
balanced proposal above. It draws a macrostate uniformly and then a microstate within it. The current macrostate
is one of the candidates. A change between two microstates of the same macrostate can therefore be proposed
directly, and the chain remains ergodic. If the draw returns the starting microstate, the site stays as it is.
This null proposal is a valid step of the chain, and the draw is not repeated.

A proton-transfer move couples two neighboring sites. It moves a single proton from a donor to an acceptor, so
the total number of protons is conserved. This move samples the exchange in zwitterions and salt bridges, where
one site gives up the proton that the other site takes. A transfer lowers the charge of the donor by one and
raises the charge of the acceptor by one. Unlike a single-site change, it leaves the net charge of the cell
unchanged. It therefore avoids the long-range effects of a changing net charge.

The coupling of two sites makes the proposal asymmetric in two further ways, and reversibility has to be ensured
explicitly. The first one is the choice of the direction. The move draws the donor at random, and each site is
the donor with probability $1/2$. It then sends the donor to a form with one proton fewer and the acceptor to a
form with one proton more. Because the direction is random, the same move can also propose the reverse transfer,
from the acceptor back to the donor. The factor $1/2$ is common to both directions and cancels.

In some cases, the transfer is not possible in the drawn direction, because the donor has no proton to give or
the acceptor cannot accept another one. Both sites then stay as they are. The move does not try the other
direction instead, because this would destroy the symmetry.

The second asymmetry does not cancel, and it does not occur in the single-site move. Within each of the two
sites, the transfer again chooses a target macrostate uniformly and then a microstate uniformly within it. The
factor $1/g$ within the macrostate is left uncorrected exactly as before, and the degeneracy of the
representation cancels on both sites. The macrostate, however, is chosen only among those with the target proton
count and not among all macrostates of the site.

We write $K_x(c)$ for the number of distinct macrostates that site $x$ has at proton count $c$, and $c_\text{d}$
and $c_\text{a}$ for the current proton counts of donor and acceptor. The forward proposal then selects among
$K_\text{d}(c_\text{d}-1)$ and $K_\text{a}(c_\text{a}+1)$ macrostates, and the reverse proposal selects among
$K_\text{d}(c_\text{d})$ and $K_\text{a}(c_\text{a})$. These numbers differ in general, so the transfer reports

$$
\log q_\text{fwd} = -\big[\ln K_\text{d}(c_\text{d}-1) + \ln K_\text{a}(c_\text{a}+1)\big],
\qquad
\log q_\text{rev} = -\big[\ln K_\text{d}(c_\text{d}) + \ln K_\text{a}(c_\text{a})\big],
$$

which enters the {doc}`acceptance criterion <acceptance-criterion>` as the term
$\log q_\text{rev} - \log q_\text{fwd}$. The single-site move does not need this term, because it draws its
macrostate from the whole site in both directions. The same factor $1/K$ then appears in the forward and the
reverse proposal.

The correction also vanishes whenever every proton count of both sites has a single macrostate. Among the
residues that come with Protonica, this is the case for all except histidine, whose one-proton count has the two
distinct tautomers HID and HIE. A transfer between two carboxylates, or between a carboxylate and a lysine,
therefore reports $\log q = 0$ like the single-site move. Only histidine needs the term.

## Sweeping the sites without breaking detailed balance

A move set combines these two moves into one sweep per NCMC stage, which covers every titratable site exactly
once. It divides the sites into single sites and pairs of neighbors. If a site has titrating neighbors, it is
paired with one of them with a given probability, which is zero by default. The pair is given to a transfer
move, and every other site is given to a single-site move. Two sites count as neighbors if the closest approach
of their titrating hydrogens is within a cutoff, which is 0.2 nm (2 Å) by default. This is close enough for a
hydrogen bond, and it is the only geometry in which a transfer has a chance of being accepted.

The pairing could break detailed balance, but it is constructed so that this does not happen. The neighbor test
uses only the geometry of the titrating hydrogens. In the dummy-atom model, these hydrogens are present as
particles in every protonation state. Their positions are therefore a fixed structural property that does not
depend on the state of each site. The probability of forming any particular pair is then identical in the
forward and the reverse direction, and it cancels from the acceptance. No graph-formation (Swendsen-Wang)
correction is needed, and the pairing does not contribute to $\log q$.

This requires that the titrating residues are held fixed during the NCMC switch. It is a condition on the
*proposal*, and it is the only place in the method where atoms have to be held fixed. The
{doc}`detailed-balance derivation <ncmc-detailed-balance>` itself needs only a switch that is a deterministic,
volume-preserving and time-reversible map. The switch has these properties no matter which atoms are held fixed.
With `freeze="titratable"`, the engine holds only the residues that contain a site. This is the smallest
selection that keeps the pairing geometry the same at both ends of the move. With `freeze="solute"`, it holds the
whole solute.

If a titrating hydrogen moved during the switch, or if the pairing depended on the protonation state, the
symmetry would be broken and an explicit correction would be necessary. The default engine holds nothing fixed.
It is therefore accepted only with a move set that proposes no transfers, such as the default one, because there
is then no pairing probability that has to cancel.

```{seealso}
The transfer move is {class}`~protonica.moves.PairTransferMove`, and the sweep is
{class}`~protonica.moves.MoveSet`. The settings `pairProbability` and `cutoff` belong to the MoveSet that you pass
to the simulation, as described in {doc}`../guide/titration-settings`.
```

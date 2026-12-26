# Constant-pH MD in brief

In an ordinary simulation every acid and base of a protein keeps the protons that it was given at the start. In water it
would not. It binds and releases them all the time, and the lower the pH is, the more often it holds one. How strongly a
residue holds its proton, its pKa, depends on what is around it, and that moves.

Constant-pH MD gives the simulation a pH, as a thermostat gives it a temperature. Dynamics moves the atoms as usual. In
between, Monte Carlo moves change the protonation states, so that each comes up as often as it does at that pH.

## What a run gives

- **The protonated fraction** of every residue: the part of the time in which it holds its proton.
- **A titration curve**, from runs at several pH values: the fraction against the pH. The pKa is the pH at which it is one
  half.
- **The structures that go with a pH**, with all residues in the states that they have at it, those that depend on each
  other included.

## How a state changes

No bond breaks in a classical force field, so a proton cannot leave. It is switched off instead: it loses its charge, and
the other atoms of the residue take the charges of the other form. The atom stays where it is, as a *dummy*, and can be
switched on again.

The water around a charged group is turned towards the charge, and if that changed at once, the change would hardly ever be
accepted. A change is therefore a *switch*. Within 40 ps the charges go from their old values to the new ones, in small
steps, and the residue and its surroundings follow. At the end the change is accepted or refused. That depends on the pH, on the work that the
switch took, and on the pKa and the reference energy of the site's model compound (below). The method is called
nonequilibrium candidate Monte Carlo, NCMC; {doc}`theory/ncmc-switching` has a picture of a switch.

## Where the pKa comes from

```{raw} html
<figure class="align-center">
```
```{raw} html
:file: _static/model-compound-cycle.svg
```
```{raw} html
<figcaption><p><span class="caption-text">A run finds a pKa by comparison. What a force field leaves out, the bond to the proton and the proton in water, is the same in both rows and is not in their difference.</span></p></figcaption>
</figure>
```

A force field knows nothing of the bond that breaks, nor of the proton in water. Both are the same for a residue in a
protein and for that residue alone in water, its *model compound*, and the pKa of that one has been measured. What the
deprotonation of the model compound costs in the force field is its *reference energy*. It is calculated once for a force
field and a water model, and Protonica brings those of two such combinations.

So a pKa rests on three things: the measured pKa of the model compound, a reference energy that belongs to the force field
and the water of the run, and enough sampling.

## The words

**Site**
: A residue that can change its protonation state. With ff19SB a chain end can be one too.

**State**
: One of the forms of a site. The two tautomers of a neutral histidine are two states. An aspartate has five: one
  without the proton, and one for each of the four places where the proton can be ({doc}`guide/protonation-states`).

**Dummy proton**
: A proton that the present state lacks. A residue holds the protons of all its states from the start, so the number of
  atoms never changes.

**Attempt**
: One try to change the state of a site: a switch, and the decision on it.

**Sweep**
: One visit to every site, in random order. At each visit a state is drawn for the site. If it is the one that the site
  has, nothing is run; otherwise an attempt is made, at somewhat more than half of the visits. `run()` makes a sweep
  every `titrationInterval` steps.

**Reference energy, $\Delta G_\text{ref}$**
: The free energy that the deprotonation of the model compound costs in the force field ({doc}`guide/calibration`).

**Engine**
: The way in which an attempt is carried out: NCMC, or the older {doc}`hybrid scheme <guide/hybrid-solvent>` of Amber.

## What it leaves out

- **The way of the proton.** No proton moves through the water, and there is neither hydronium nor hydroxide in the box. A
  run tells how often each state is there, and not how fast or on which path a proton comes and goes.
- **The charge that goes with it.** The box gains or loses a charge with every proton, and no ion makes up for it. In
  the box of a protein this moves all pKa by an amount that is known, and that the analysis takes off
  ({ref}`protein-box-offset`).
- **What the force field gets wrong**, and what the run is too short to see. The pKa of a protein can be off by a unit. A
  residue whose pKa hangs on a slow motion takes long runs, or {doc}`replica exchange <guide/replica-exchange>`.

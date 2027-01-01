# Constant-pH MD in brief

In an ordinary simulation, every acid and base of a protein keeps the protons that it was given at the start. In
real water this is not the case. A residue binds and releases its proton all the time, and it is protonated more
often when the pH is lower. The pKa describes how strongly a residue binds its proton. It depends on the
surroundings of the residue, and these move.

Constant-pH MD gives the simulation a pH, as a thermostat gives it a temperature. Ordinary dynamics moves the
atoms. In between, Monte Carlo moves change the protonation states, so that each state appears as often as it
should at this pH.

## What you get from a run

- **The protonated fraction** of every residue. This is the part of the time in which the residue has its
  proton.
- **A titration curve**, from runs at several pH values. It shows the protonated fraction as a function of the
  pH. The pKa is the pH at which the fraction is one half.
- **The structures at a given pH.** All residues are in the states that they have at this pH, including those
  whose states depend on each other.

## How a state changes

Bonds cannot break in a classical force field, so a proton cannot leave. It is switched off instead. The proton
loses its charge, and the other atoms of the residue take the charges of the other form. The atom stays where it
is, as a *dummy*, and can be switched on again later.

The water around a charged group is oriented toward the charge. If the charge changed at once, the change would
hardly ever be accepted. A change is therefore a *switch*. Within 40 ps, the charges go from their old values to
the new ones in small steps, and the residue and its surroundings follow. At the end, the change is accepted or
rejected.

This decision depends on the pH, on the work that the switch took, and on the pKa and the reference energy of
the model compound (see below). The method is called nonequilibrium candidate Monte Carlo (NCMC). There is a
picture of a switch in {doc}`theory/ncmc-switching`.

## Where the pKa comes from

```{raw} html
<figure class="align-center">
```
```{raw} html
:file: _static/model-compound-cycle.svg
```
```{raw} html
<figcaption><p><span class="caption-text">A run finds a pKa by comparison. A force field does not describe the bond to the proton or the proton in water. Both are the same in the two rows, so they cancel in the difference.</span></p></figcaption>
</figure>
```

A force field describes neither the bond that breaks nor the proton in water. Both are the same for a residue in
a protein and for the same residue alone in water, which is called its *model compound*. The pKa of the model
compound is known from experiment. The free energy that its deprotonation costs in the force field is the
*reference energy*. This energy is calculated once for each combination of force field and water model, and
Protonica comes with the values for two of them.

A pKa from a simulation therefore depends on three things: the measured pKa of the model compound, a reference
energy that belongs to the force field and the water of the run, and enough sampling.

## Terms

**Site**
: A residue that can change its protonation state. With ff19SB, a chain end can be a site too.

**State**
: One of the forms of a site. The two tautomers of a neutral histidine are two states. An aspartate has five
  states: one without the proton, and one for each of the four places where the proton can be
  ({doc}`guide/protonation-states`).

**Dummy proton**
: A proton that is missing in the current state. A residue has the protons of all its states from the start, so
  the number of atoms never changes.

**Attempt**
: One try to change the state of a site. It consists of a switch and the decision about it.

**Sweep**
: One visit to every site, in random order. At each visit, a state is drawn for the site. If it is the state
  that the site already has, nothing is run. Otherwise an attempt is made, which happens at somewhat more than
  half of the visits. `run()` makes a sweep every `titrationInterval` steps.

**Reference energy, $\Delta G_\text{ref}$**
: The free energy that the deprotonation of the model compound costs in the force field
  ({doc}`guide/calibration`).

**Engine**
: The method that carries out an attempt. This is either NCMC or the older
  {doc}`hybrid scheme <guide/hybrid-solvent>` of Amber.

## Limitations

- **The path of the proton.** No proton moves through the water, and there is no hydronium or hydroxide in the
  box. A run shows how often each state occurs. It does not show how fast a proton comes and goes, or on which
  path.
- **The charge of the proton.** The box gains or loses a charge with every proton, and no ion compensates for
  it. In the box of a protein, this raises all pKa values by about the same amount. The analysis corrects them
  for it, and an error of 0.1 to 0.5 units remains ({ref}`protein-box-offset`).
- **Errors of the force field, and motions that are too slow for the run.** The pKa of a residue in a protein
  can be wrong by more than one unit. If it depends on a slow motion, you need long runs or
  {doc}`replica exchange <guide/replica-exchange>`.

# Protonation states

Each titratable site holds an integer, `currentState`, that indexes its list of protonation states. The
states come from the constant-pH force field, and their meaning is specific to each residue. There is no
universal convention that index zero is deprotonated. What a state carries is a proton count and, for
residues that can hold the same number of protons in more than one way, which microstate it is.

## What the indices mean

A carboxylate is represented with five states, namely one deprotonated state and four protonated
microstates that place the proton syn or anti on either carboxyl oxygen. Those four share a proton count
and a pKa, and are grouped into a single protonated macrostate, so that the population follows the pKa
rather than the number of microstates. Histidine is represented with three states, namely the doubly
protonated ring and the two neutral tautomers, which are kept distinct because they titrate through
different channels. Lysine, cysteine, and tyrosine each have two states.

| residue | states | index maps to proton count |
|---------|--------|----------------------------|
| `AS4` (Asp) | 5 | 0 gives 0 (deprotonated); 1 to 4 give 1 (syn/anti protonated microstates) |
| `GL4` (Glu) | 5 | 0 gives 0 (deprotonated); 1 to 4 give 1 (syn/anti protonated microstates) |
| `HIP` (His) | 3 | 0 gives 2 (doubly protonated); 1 and 2 give 1 (the HID and HIE tautomers) |
| `LYS` | 2 | 0 gives 3 (protonated, -NH3+); 1 gives 2 (neutral) |
| `TYR` | 2 | 0 gives 1 (protonated, -OH); 1 gives 0 (phenolate) |
| `CYS` | 2 | 0 gives 1 (thiol); 1 gives 0 (thiolate) |
| C terminus, with ff19SB | 5 | 0 gives 0 (deprotonated); 1 to 4 give 1, as for `AS4` |
| N terminus, with ff19SB | 2 | 0 gives 3 (-NH3+); 1 gives 2 (neutral) |
| N terminus that is a proline | 3 | 0 gives 2 (charged); 1 and 2 give 1 (neutral, with either of the two protons) |

```{raw} html
<figure class="align-center">
```
```{raw} html
:file: ../_static/proton-places.svg
```
```{raw} html
<figcaption><p><span class="caption-text">The states of an aspartate and a histidine. All the protons are there in every state, and the state says which of them are real. Lysine, cysteine and tyrosine have one proton that comes and goes: real in state 0, and not in state 1.</span></p></figcaption>
</figure>
```

A state has a name as well as an index, the one AMBER gives the residue with those protons: `ASP` and
`ASH`, `GLU` and `GLH`, `HIP`, `HID` and `HIE`, `CYS` and `CYM`, `LYS` and `LYN`, `TYR` and `TYM`. The four
placements of a carboxylic acid's proton have one name, since they are one residue to AMBER. The
two forms of a chain end or a nucleotide are `protonated` and `deprotonated`. The states and the names of any
built system can be inspected:

```python
for site in simulation.titrationSites:
    print(site.residueName, site.getNumStates(), "states:", site.getStateNames())
```

## Reading the current state

The simulation gives the state of every site, in the order of `simulation.titrationSites`, by index or by name:

```python
simulation.getProtonationStates()                    # [0, 2, 1]
simulation.getProtonationStates(asNames=True)        # ["ASP", "HIE", "GLH"]
```

The protonation controller reports derived quantities, such as the proton count of a site, the total number
of titratable protons in the system, and the partial charges a site carries in its current state:

```python
protons = simulation.protonation.getTotalProtons()
charges = simulation.protonation.getCharges(siteIndex)  # in the site's order of atoms
```

A {class}`~protonica.reporters.ProtonationReporter` writes the same list of indices to the protonation
log at every report (see {doc}`running-cphmd`).

## Setting the initial state

The structure is prepared for a pH, 7.0 if none is given. Each site starts in the state that its model
p$K_\mathrm{a}$ favors at it, a histidine as HIE at pH 7, and the residues that do not titrate get the
hydrogens of that pH. The ions of `addSolvent(neutralize=True)` then neutralize the box in those states (see
{doc}`net-charge`):

```python
modeller.addTitratableHydrogens(forcefield, pH=4.5)
```

This is only where the run starts. The pH it runs at is the simulation's (`pH=` of
{class}`~protonica.cphsimulation.CpHSimulation`), and what the environment does to a site is for the run to
find. With `pH=None` every site starts in the first state of its list (the table above), a histidine doubly
protonated. The state of a single site is chosen on the site object before the simulation is constructed, since
the simulation is built in the states its sites hold:

```python
sites[0].currentState = 1                              # an index into its list of states
sites[0].currentState = sites[0].getStateIndex("ASH")  # the same, by the state's name
```

Once the simulation exists, the states are set on it, by index or by name, and are in force at once:

```python
simulation.setProtonationStates([0, "HID", 1])  # one entry per site, in their order
simulation.setProtonationState(1, "HIE")        # one site, by its index
for site in simulation.titrationSites:          # or the site itself
    if site.residueName == "GL4":
        simulation.setProtonationState(site, "deprotonated")
```

A name that several states share gives the one the site is in, if it is one of them, and otherwise the first.
Every site takes `"protonated"` and `"deprotonated"` too, except where that could be two names: a
deprotonated histidine is `"HID"` or `"HIE"`. A state that a site does not have is refused, and of a list
with one such entry nothing is set. A `currentState` assigned on a site object once the simulation
exists is bookkeeping alone: `run()` and `titrate()` write the sites' states into the context before
they start, but `step()`, which is OpenMM's own, does not, and its dynamics would still run in the
state the context holds. Use the simulation's methods.

## Residues that do not titrate

A residue that is not selected keeps, for the whole run, the form that `addTitratableHydrogens` gives it: the
one of its `pH=`, or the one that `variants=` names for it, as in OpenMM's `addHydrogens`. Two cases deserve a
look:

- **Asp and Glu up to pH 4.4** are protonated. `ff19SB-constph.xml` has residue templates of the two acids. Those in
  `amber10-constph.xml` give the proton no charge, so the residue would still carry −1, and Protonica refuses to
  build such a system. With that force field let every aspartate and glutamate titrate at low pH, or hold one
  deprotonated with `"ASP"` or `"GLU"` in `variants=`.
- **His above pH 6.5** is neutral, unless it arrives with both ring protons: then it keeps them, and the charge +1. A
  histidine that titrated in a structure prepared earlier arrives so, and a warning names it. To make it neutral, give it
  its plain name again if it is called HIP (`residue.name = "HIS"`), and `"HID"` or `"HIE"` in `variants=`.

The same holds for every residue that arrives with its hydrogens: `pH=` places the missing ones and takes none away.
A structure that was prepared at pH 7 and is prepared again at pH 11 keeps its charged lysines and its neutral
cysteines, unless they titrate or `variants=` names `"LYN"` for a lysine. Only an aspartate or a glutamate that titrated
before (AS4, GL4) starts anew: it loses its four protons, gets the form of `pH=`, and a warning names it.

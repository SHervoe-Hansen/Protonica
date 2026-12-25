# Protonation states

```{warning}
Protonica is under active development. None of the API calls are final.
```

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

The state list of a site is available directly, so these counts can be inspected for any built system:

```python
for site in sim.titrationSites:
    print(site.residueName, site.getNumStates(), "states")
```

## Reading the current state

The simplest handle is the site itself:

```python
for site in sim.titrationSites:
    print(site.residueName, site.currentState)
```

The same information is available through the protonation controller, which also reports derived
quantities such as the proton count of a site, the total number of titratable protons in the system, and
the partial charges a site carries in its current state:

```python
states = sim.protonation.getStateVector()            # one index per site
protons = sim.protonation.getTotalProtons()
charges = sim.protonation.getCharges(siteIndex)     # current state, in the site's atom order
```

A {class}`~protonica.reporters.ProtonationReporter` writes the same state vector to the protonation
log at every report (see {doc}`running-cphmd`).

## Setting the initial state

A site starts in the first state of its list (the table above) unless it is told otherwise. The usual
way is to prepare the structure for a pH: each site then starts in the state that its model p$K_\mathrm{a}$
favours at it, a histidine as HIE at pH 7, and the residues that do not titrate get the hydrogens of that
pH. The ions of `addSolvent(neutralize=True)` then neutralize the box in those states (see
{doc}`net-charge`):

```python
modeller.addTitratableHydrogens(forcefield, pH=7.0)
```

This is only where the run starts. The pH it runs at is the simulation's (`pH=` of
{class}`~protonica.cphsimulation.CpHSimulation`), and what the environment does to a site is for the run to
find. The state of a single site is chosen on the site object before the simulation is constructed, since
the simulation is built in the states its sites hold:

```python
sites[0].currentState = 1        # index into this site's own state list (see the table above)
```

Once the simulation exists, the initial state is set through the controller, which updates the context
immediately:

```python
sim.protonation.setState(siteIndex, 1)              # one site
sim.protonation.setStateVector([0, 1, 0, 0])         # one index per site, in site order
```

Each index is validated against the number of states for that residue, so an out-of-range value is
rejected rather than quietly ignored. A `currentState` assigned on a site object once the simulation
exists is bookkeeping alone: `run()` and `titrate()` write the sites' states into the context before
they start, but `step()`, which is OpenMM's own, does not, and its dynamics would still run in the
state the context holds. Use the controller.

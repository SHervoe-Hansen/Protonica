# Protonation states

```{warning}
Protonica is under active development. None of the API calls are final.
```

Each titratable site holds an integer, `current_state`, that indexes its list of protonation states. The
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
    print(site.residue_name, site.getNumStates(), "states")
```

## Reading the current state

The simplest handle is the site itself:

```python
for site in sim.titrationSites:
    print(site.residue_name, site.current_state)
```

The same information is available through the protonation controller, which also reports derived
quantities such as the proton count of a site, the total number of titratable protons in the system, and
the partial charges a site carries in its current state:

```python
states = sim.protonation.getStateVector()            # one index per site
protons = sim.protonation.getTotalProtons()
charges = sim.protonation.getCharges(site_index)     # current state, in the site's atom order
```

{meth}`~protonica.cphsimulation.CpHSimulation.runCpHMD` returns the same state vector for the final
sweep, and the protonation log records it at every recorded sweep (see {doc}`running-cphmd`).

## Setting the initial state

The starting protonation of each site can be chosen rather than left at the default. Setting
`current_state` on the site objects before the simulation is constructed is honored when the run begins,
because {meth}`~protonica.cphsimulation.CpHSimulation.runCpHMD` writes the current states into the
context before its first step:

```python
sites[0].current_state = 1        # index into this site's own state list (see the table above)
```

Once the simulation exists, the initial state is set through the controller, which updates the context
immediately:

```python
sim.protonation.setState(site_index, 1)              # one site
sim.protonation.setStateVector([0, 1, 0, 0])         # one index per site, in site order
```

Each index is validated against the number of states for that residue, so an out-of-range value is
rejected rather than quietly ignored.

# Protonation states

Each titratable site has an integer, `currentState`, which is an index into its list of protonation states. The
states come from the constant-pH force field, and their meaning is different for each residue. There is no
general rule that index zero is the deprotonated state. Each state has a number of protons. Some residues can
have the same number of protons in more than one way, and the state then also says which of these microstates it
is.

## What the indices mean

A carboxylate has five states. One of them is deprotonated, and the other four are protonated microstates, with
the proton syn or anti on either of the two oxygens. These four have the same number of protons and the same
pKa, and they are grouped into one protonated macrostate. The population therefore follows the pKa and not the
number of microstates.

Histidine has three states, the doubly protonated ring and the two neutral tautomers. The tautomers are kept
separate, because they titrate through different channels. Lysine, cysteine, and tyrosine have two states each.

| residue | states | index maps to proton count |
|---------|--------|----------------------------|
| `AS4` (Asp) | 5 | 0 gives 0 (deprotonated), 1 to 4 give 1 (syn/anti protonated microstates) |
| `GL4` (Glu) | 5 | 0 gives 0 (deprotonated), 1 to 4 give 1 (syn/anti protonated microstates) |
| `HIP` (His) | 3 | 0 gives 2 (doubly protonated), 1 and 2 give 1 (the HID and HIE tautomers) |
| `LYS` | 2 | 0 gives 3 (protonated, -NH3+), 1 gives 2 (neutral) |
| `TYR` | 2 | 0 gives 1 (protonated, -OH), 1 gives 0 (phenolate) |
| `CYS` | 2 | 0 gives 1 (thiol), 1 gives 0 (thiolate) |
| C terminus, with ff19SB | 5 | 0 gives 0 (deprotonated), 1 to 4 give 1, as for `AS4` |
| N terminus, with ff19SB | 2 | 0 gives 3 (-NH3+), 1 gives 2 (neutral) |
| N terminus that is a proline | 3 | 0 gives 2 (charged), 1 and 2 give 1 (neutral, with either of the two protons) |

```{raw} html
<figure class="align-center">
```
```{raw} html
:file: ../_static/proton-places.svg
```
```{raw} html
<figcaption><p><span class="caption-text">The states of an aspartate and a histidine. All protons are present in every state, and the state decides which of them are real. Lysine, cysteine and tyrosine have one proton that can leave. It is real in state 0 and a dummy in state 1.</span></p></figcaption>
</figure>
```

A state also has a name. It is the name that Amber gives to the residue with these protons: `ASP` and `ASH`,
`GLU` and `GLH`, `HIP`, `HID` and `HIE`, `CYS` and `CYM`, `LYS` and `LYN`, `TYR` and `TYM`. The four places for
the proton of a carboxylic acid have the same name, because Amber treats them as one residue. The two forms of a
chain end or a nucleotide are called `protonated` and `deprotonated`. You can list the states and their names
for any system that you have built:

```python
for site in simulation.titrationSites:
    print(site.residueName, site.getNumStates(), "states:", site.getStateNames())
```

## Reading the current state

The simulation returns the state of every site, in the order of `simulation.titrationSites`. You can get the
states as indices or as names:

```python
simulation.getProtonationStates()                    # [0, 2, 1]
simulation.getProtonationStates(asNames=True)        # ["ASP", "HIE", "GLH"]
```

The protonation controller calculates other quantities from the states. Examples are the number of protons of a
site, the total number of titratable protons in the system, and the partial charges of a site in its current
state:

```python
protons = simulation.protonation.getTotalProtons()
charges = simulation.protonation.getCharges(siteIndex)  # in the atom order of the site
```

A {class}`~protonica.reporters.ProtonationReporter` writes the same list of indices to the protonation log at
every report (see {doc}`running-cphmd`).

## Setting the initial state

You prepare a structure for a certain pH, which is 7.0 by default. Each site starts in the state that the
p$K_\mathrm{a}$ of its model compound favors at this pH. A histidine, for example, starts as HIE at pH 7. The
residues that do not titrate get the hydrogens that belong to this pH. If you then call
`addSolvent(neutralize=True)`, its ions neutralize the box in these states (see {doc}`net-charge`):

```python
modeller.addTitratableHydrogens(forcefield, pH=4.5)
```

This sets only where the run starts. The run itself uses the pH of the simulation (`pH=` of
{class}`~protonica.cphsimulation.CpHSimulation`), and only the run shows how the environment affects the state
of each site. With `pH=None`, every site starts in the first state of its list (see the table above), so a
histidine starts doubly protonated.

To choose the state of a single site, set it on the site object before you create the simulation. The simulation
is built in the states that its sites have at that moment:

```python
sites[0].currentState = 1                              # index in the list of its states
sites[0].currentState = sites[0].getStateIndex("ASH")  # the same, by name
```

Once the simulation exists, set the states on the simulation, by index or by name. They apply at once:

```python
simulation.setProtonationStates([0, "HID", 1])  # one entry per site, in order
simulation.setProtonationState(1, "HIE")        # a single site, by its index
for site in simulation.titrationSites:          # or pass the site itself
    if site.residueName == "GL4":
        simulation.setProtonationState(site, "deprotonated")
```

If several states have the name that you give, the site keeps its current state if this is one of them.
Otherwise it gets the first one. Every site also accepts `"protonated"` and `"deprotonated"`, except where this
could mean two different names. A deprotonated histidine, for example, is `"HID"` or `"HIE"`. A state that a
site does not have is refused. If a list contains such an entry, none of the states in the list is set.

Do not assign `currentState` on a site object after the simulation has been created, because this changes only
the bookkeeping. `run()` and `titrate()` write the states of the sites into the context before they start.
`step()` is OpenMM's own method and does not do this, so its dynamics would still run in the state that the
context contains. Use the methods of the simulation instead.

## Residues that do not titrate

A residue that is not selected keeps the same form for the whole run. It is the form that
`addTitratableHydrogens` gives it, either from the argument `pH=` or from `variants=`, as in `addHydrogens` of
OpenMM. You should know about two cases:

- **Asp and Glu up to pH 4.4** are protonated. `ff19SB-constph.xml` has residue templates for the two acids. The
  templates in `amber10-constph.xml` give the proton no charge, so the residue would still have the charge −1,
  and Protonica refuses to build such a system. With this force field, let every aspartate and glutamate titrate
  at low pH. You can also keep one deprotonated with `"ASP"` or `"GLU"` in `variants=`.
- **His above pH 6.5** is neutral, unless both ring protons are already in the structure. In that case it keeps
  them and the charge +1. This happens to a histidine that titrated in a structure that you prepared earlier,
  and a warning names it. To make it neutral, give it its plain name again if it is called HIP
  (`residue.name = "HIS"`), and use `"HID"` or `"HIE"` in `variants=`.

The same is true for every residue that already has its hydrogens. The argument `pH=` adds the hydrogens that
are missing and does not remove any. Suppose that you prepare a structure at pH 7 and then prepare it again at
pH 11. Its lysines stay charged and its cysteines stay neutral, unless they titrate or `variants=` contains
`"LYN"` for a lysine. The only exception is an aspartate or a glutamate that titrated before (AS4, GL4). It
loses its four protons and gets the form that belongs to `pH=`, and a warning names it.

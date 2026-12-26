# A force field of your own

Protonica reads the protonation states of a residue from a `<Protons>` block in XML, inside the residue template of the force
field. The two force fields that ship with it have theirs so ({doc}`force-fields`), and any other can be given its states the
same way. The reference energies then have to be calibrated for it ({doc}`calibration`).

## Where the states are written

The states stand in a copy of the force field's own file or in a
separate file loaded after it: {class}`~protonica.cphforcefield.CpHForceField` reads `<Protons>`
from every file it loads, whether it is given to the constructor or to
{meth}`~protonica.cphforcefield.CpHForceField.loadFile` afterwards, and a template in a separate
file carries `override="1"` so that it replaces the plain template of the same name. The states of a
residue are always those of the template in force: where two files define the residue, the one of
the higher `override` wins in whatever order they are loaded, and a template that overrides a
titratable one without a `<Protons>` block of its own takes the residue's states away, with a
warning. The per-state bonded terms described below are derived from the force field as it stands
when the states are asked for, so a parameter file loaded later is in them.

Three things follow from "the template in force". The template has to stand in `<Residues>`, where
OpenMM reads it: a `<Protons>` block on a `<Residue>` element anywhere else is refused once the force
field has a template of that name, because it would describe an element OpenMM never registered. A
file that cannot be loaded, whether for a `<Protons>` block that cannot be read or for something
OpenMM refuses, leaves the force field as it was, templates included. And parameters count: if
another file redefines the Lennard-Jones parameters of an atom type the states use, the states take
the new values, as the `System` does, and they are then no longer the bundled force field's, so no
bundled table of reference energies is found for them.

From there the usual path applies: {class}`~protonica.modeller.CpHModeller`
renames the titratable residues, adds the protons and hands out the sites,
{class}`~protonica.cphsimulation.CpHSimulation` takes the system, the sites and the reference
energies. The sites are named by Protonica's residue names (`HIP`, `LYS`, `CYS`, ...), so the
reference p$K_\mathrm{a}$ table, the pre-screen and the move set apply as usual.

## The format

Each titratable residue is one template with every proton, so that a state is a choice of
parameters rather than a change of atoms, followed by one `<State>` per protonation form:

```xml
<Residue name="HIP">
  <Atom name="N" type="cmap-HIP-N" charge="-0.3479"/>
  ...
  <Bond atomName1="N" atomName2="H"/>
  ...
  <ExternalBond atomName="N"/>
  <ExternalBond atomName="C"/>
  <Protons number_of_states="3">
    <State index="0" g_k="0.0" proton_count="2">
      <Atom name="N" type="cmap-HIP-N" charge="-0.3479"/>
      ...
    </State>
    <State index="1" g_k="0.0" proton_count="1">
      <Atom name="N" type="cmap-HID-N" charge="-0.4157"/>
      ...
      <Atom name="HE2" type="protein-H" charge="0.0" sigma="0.10690785" epsilon="0.0"/>
      ...
    </State>
  </Protons>
</Residue>
```

Every state lists every atom of the template with its charge, also the atoms whose charge is the
same in each (a state that leaves one out is refused when the file is loaded), and may give an
atom a `type` and explicit `sigma` and `epsilon`; without them, the Lennard-Jones parameters are
the type's.
`proton_count` is the stoichiometry that enters the pH bias, `g_k` a placeholder
for the reference free energy, which Protonica takes from its calibrated tables instead. The
template's own types need not be those of any one state: they only have to give every atom,
dummy protons included, its bonded terms when the System is built (see below for how the rest is
reconciled with the states). The force field may also need terms of the representation itself,
such as the `<HarmonicAngleForce>` entry that keeps the two dummies on a carboxyl oxygen apart.

## A residue of your own

A residue that Protonica has never heard of, a phosphoserine or a residue with a synthetic side chain, titrates like the others once
the force field has a template of its name with a `<Protons>` block. What Protonica cannot know of it is given:

- **Its hydrogens** are read from the template: each one, the titratable ones among them, is added to the heavy atom that it is bonded to
  there. If OpenMM has other definitions under that name (`Modeller.loadHydrogenDefinitions`), these are used.
- **Its model pKa** is set on the simulation, `simulation.setReferencePKa("SEP", 6.0)`, with `proton=` for each proton that leaves at a pKa of
  its own. Prepare the structure with `addTitratableHydrogens(forcefield, pH=None)`: which state a pH favors is not known yet.
- **Its reference energy** is calibrated on a model compound, the residue between caps, in a {ref}`campaign <calibration-campaign>`.
  {func}`~protonica.calibration.buildPeptide` builds the compound from any structure that has the residue in it:

```python
from protonica.calibration import buildPeptide

forcefield = CpHForceField("my_ff.xml")
peptide = buildPeptide(["ACE", "SEP", "NME"], residueFiles={"SEP": "1abc.pdb"},
                       forcefield=forcefield)
with open("ACE-SEP-NME.pdb", "w") as file:
    PDBFile.writeFile(peptide.topology, peptide.positions, file, keepIds=True)
```

A residue inside a chain needs the bonds to its neighbors: `PDBFile` makes them for the names it knows and from the `CONECT` records of the file.

A run needs the energies of all its sites in one table, those of the ordinary residues as well.
{meth}`~protonica.referenceenergies.ReferenceEnergies.update` puts yours beside the bundled ones:

```python
table = ReferenceEnergies.load("amber10_tip3p/charge_accumulation.json")
table.update(ReferenceEnergies.load("my_sep/reference_energies.json"))

simulation = CpHSimulation(..., referenceEnergies=table)
simulation.setReferencePKa("SEP", 6.0)
```

Its analysis is that of any run. The logs say how many protons each state has, so nothing has to be told about the force field.

## What switches with the state

The charges, sigma and epsilon of every state become parameter offsets of the `NonbondedForce`
on the site's lambda globals ({mod}`protonica.offsets`), 1-4 exceptions included; that is all
`amber10-constph.xml` needs, because its states differ in their charges only.

When a residue's atoms change `type` between states, more than the charges differ: the bonded
terms among the atoms whose type changes, and the residue's CMAP map, where the force field
assigns maps by residue-specific backbone types. {class}`~protonica.cphforcefield.CpHForceField`
then derives the bonded terms of every state from the force field itself, by registering each
state as a residue template with its own types and reading every term off the capped tripeptide
ACE-X-NME, and {mod}`protonica.stateterms` moves the terms whose parameters differ into custom
forces that blend the per-state values on the same lambda globals: one `CustomBondForce`,
`CustomAngleForce` and `CustomTorsionForce` per site, and a `CustomCompoundBondForce` for a CMAP
map that differs. A proton that a state lacks is a dummy: zero charge, zero epsilon (in
`amber10-constph.xml` those of histidine, lysine and cysteine keep their Lennard-Jones well), and the
bonded terms of a state in which it is real, the same in every state. Those terms stay in the
energy, so a vertex of a switch is the force field's residue of that state plus the dummies'
bonded terms. Where they are redundant with the residue's own geometry (two angles at a ring
nitrogen, three at an amine nitrogen) they couple to the real atoms, as they do in Amber's
constant-pH residues and in `amber10-constph.xml`; for the carboxylates the coupling changes
the syn/anti balance of the acid (see {doc}`../theory/ff19sb-parameters`). A term between two protons that are never real
together (the two placements on one carboxyl oxygen) belongs to no state and stays as the
template builds it.

The System itself is built from the residue template, whose types may be those of no single
state, so the terms that do not switch are reconciled with the states as well. A term among the
residue's atoms that every state carries with the same parameters is set to them. One the System
lacks is added as the System's constraint policy would have built it: as a constraint if the
System constrains terms of its kind, as a harmonic or periodic term otherwise. One the System
holds as a constraint keeps it, at the distance the states imply. An angle or torsion the System
carries that no state has is zeroed, and a bond that no state has is an error; terms that couple
two or more titratable protons are exempt. For a residue whose template is one of its forms
this changes nothing. For the carboxylates it supplies the one-fold term of the proton torsion
H-O-C=O, which the template's hydroxyl typing of both oxygens matches to the generic X-C-OH-X
term alone. The NCMC switch needs no change: it interpolates every global linearly on the
device and accumulates the work from the total energy, custom forces included, so every vertex
of a switch is the force field's residue of that state plus the dummies' bonded terms. For two
titratable residues next to each other, the Coulomb part of every scaled 1-4 pair they share whose
two atoms both change charge goes into a custom force that reads both sites' globals. The charges
of `ff19SB-constph.xml` leave no such pair between two side chains, and one, CA with CA, in a dipeptide that
is titrated at both ends; with ff19SB's own charges, which switch the backbone too, two lysines share ten, a
histidine followed by a cysteine four.

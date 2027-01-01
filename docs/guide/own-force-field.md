# A force field of your own

Protonica reads the protonation states of a residue from a `<Protons>` block in the XML file of the force field,
inside the template of the residue. The two force fields that come with Protonica have their states there
({doc}`force-fields`). You can give the states to any other force field in the same way. You then have to
calibrate the reference energies for it ({doc}`calibration`).

## Where to write the states

You can write the states into a copy of the file of the force field, or into a separate file that you load after
it. {class}`~protonica.cphforcefield.CpHForceField` reads the `<Protons>` blocks from every file that it loads.
It makes no difference whether you give the file to the constructor or load it later with
{meth}`~protonica.cphforcefield.CpHForceField.loadFile`. A template in a separate file needs `override="1"`, so
that it replaces the plain template with the same name.

The states of a residue always belong to the template that is in use. If two files define the residue, the
template with the higher `override` is used, whatever the order in which you load the files. If a template
without a `<Protons>` block overrides a titratable one, the residue loses its states, and a warning says so. The
bonded terms of each state (see below) are derived from the force field at the time when the states are
requested. They therefore include the parameters of a file that you load later.

This has three consequences:

- The template has to be inside `<Residues>`, where OpenMM reads it. A `<Protons>` block on a `<Residue>`
  element in any other place is refused once the force field has a template with this name. It would describe an
  element that OpenMM never registered.
- If a file cannot be loaded, the force field stays as it was, including its templates. This is the case for a
  `<Protons>` block that cannot be read, and for anything that OpenMM refuses.
- The parameters count as well. If another file redefines the Lennard-Jones parameters of an atom type that the
  states use, the states take the new values, as the `System` does. The states are then no longer those of the
  bundled force field, so no bundled table of reference energies is found for them.

From here on, everything works as usual. {class}`~protonica.modeller.CpHModeller` renames the titratable
residues, adds the protons and returns the sites. {class}`~protonica.cphsimulation.CpHSimulation` takes the
system, the sites and the reference energies. The sites have Protonica's residue names (`HIP`, `LYS`, `CYS`
and so on), so the table of the reference p$K_\mathrm{a}$ values, the pre-screen and the move set also work as
usual.

## The format

Each titratable residue is one template that contains every proton, so a state is a choice of parameters and not
a change of atoms. The `<Protons>` block of the template has one `<State>` for each protonation form:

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

Every state has to list every atom of the template with its charge, including the atoms that have the same
charge in all states. A state that leaves one out is refused when the file is loaded. A state can also give an
atom a `type` and explicit values of `sigma` and `epsilon`. Without these values, the Lennard-Jones parameters
are those of the type. The attribute `proton_count` is the number of protons that enters the pH bias. The
attribute `g_k` is only a placeholder for the reference free energy, because Protonica takes this energy from
its calibrated tables.

The types in the template itself do not have to be those of any one state. They only have to give every atom,
including the dummy protons, its bonded terms when the `System` is built. The rest is reconciled with the
states, as described below. The force field may also need terms for the representation itself. An example is the
`<HarmonicAngleForce>` entry that keeps the two dummies on a carboxyl oxygen apart.

## A residue of your own

You can also titrate a residue that Protonica does not know, such as a phosphoserine or a residue with a
synthetic side chain. The force field needs a template with the name of the residue and a `<Protons>` block. The
rest of the information is given as follows:

- **The hydrogens** are read from the template. Each hydrogen, including the titratable ones, is added to the
  heavy atom to which it is bonded there. If OpenMM has other definitions with this name
  (`Modeller.loadHydrogenDefinitions`), these are used.
- **The model pKa** is set on the simulation with `simulation.setReferencePKa("SEP", 6.0)`. Use `proton=` for
  each proton that has a different pKa. Prepare the structure with
  `addTitratableHydrogens(forcefield, pH=None)`, because at this point Protonica does not know which state a pH
  favors.
- **The reference energy** is calibrated on a model compound, which is the residue between two caps, in a
  {ref}`campaign <calibration-campaign>`. {func}`~protonica.calibration.buildPeptide` builds the compound from
  any structure that contains the residue:

```python
from protonica.calibration import buildPeptide

forcefield = CpHForceField("my_ff.xml")
peptide = buildPeptide(["ACE", "SEP", "NME"], residueFiles={"SEP": "1abc.pdb"},
                       forcefield=forcefield)
with open("ACE-SEP-NME.pdb", "w") as file:
    PDBFile.writeFile(peptide.topology, peptide.positions, file, keepIds=True)
```

A residue inside a chain needs the bonds to its neighbors. `PDBFile` makes these bonds for the residue names
that it knows, and from the `CONECT` records of the file.

A run needs the energies of all its sites in one table, including those of the ordinary residues.
{meth}`~protonica.referenceenergies.ReferenceEnergies.update` adds your values to the bundled ones:

```python
table = ReferenceEnergies.load("amber10_tip3p/charge_accumulation.json")
table.update(ReferenceEnergies.load("my_sep/reference_energies.json"))

simulation = CpHSimulation(..., referenceEnergies=table)
simulation.setReferencePKa("SEP", 6.0)
```

The analysis is the same as for any run. The logs contain the number of protons in each state, so you do not
have to give any information about the force field.

## What switches with the state

The charges, sigma and epsilon of every state become parameter offsets of the `NonbondedForce`, which are
controlled by the lambda globals of the site ({mod}`protonica.offsets`). This includes the 1-4 exceptions.
`amber10-constph.xml` needs nothing else, because its states differ only in their charges.

If the atoms of a residue change their `type` between states, the charges are not the only difference. The
bonded terms among these atoms change too, and so does the CMAP map of the residue if the force field assigns
the maps by residue-specific backbone types. {class}`~protonica.cphforcefield.CpHForceField` then derives the
bonded terms of every state from the force field itself. It registers each state as a residue template with its
own types, and reads every term from the capped tripeptide ACE-X-NME.

{mod}`protonica.stateterms` moves the terms with different parameters into custom forces, which blend the values
of the states with the same lambda globals. Each site gets one `CustomBondForce`, one `CustomAngleForce` and one
`CustomTorsionForce`. If its CMAP map changes, it also gets a `CustomCompoundBondForce`.

A proton that is missing in a state is a dummy. Its charge and its epsilon are zero, but in
`amber10-constph.xml` the dummies of histidine, lysine and cysteine keep their Lennard-Jones well. The bonded
terms of a dummy are those of a state in which it is real, and they are the same in every state. These terms
stay in the energy. The end point (vertex) of a switch is therefore the residue of the force field in that state
plus the bonded terms of the dummies.

In some places these terms are redundant with the geometry of the residue. Examples are the two angles at a ring
nitrogen and the three at an amine nitrogen. The terms then couple to the real atoms, as they do in the
constant-pH residues of Amber and in `amber10-constph.xml`. For the carboxylates, this coupling changes the
syn/anti balance of the acid (see {doc}`../theory/ff19sb-parameters`). A term between two protons that are never
real together, such as the two places on one carboxyl oxygen, belongs to no state. It stays as the template
builds it.

The `System` itself is built from the residue template, and the types of the template may not be those of any
single state. The terms that do not switch are therefore reconciled with the states as well:

- If every state has the same parameters for a term among the atoms of the residue, the term in the `System` is
  set to these parameters.
- If the `System` does not have such a term, it is added in the form that the constraint policy of the `System`
  requires. This is a constraint if the `System` constrains terms of this kind, and a harmonic or periodic term
  otherwise.
- If the `System` has such a term as a constraint, it stays a constraint, at the distance that follows from the
  states.
- If the `System` has an angle or a torsion that no state has, it is set to zero. A bond that no state has is an
  error. Terms that couple two or more titratable protons are exempt from this rule.

If the template of a residue is one of its forms, this changes nothing. For the carboxylates, it adds the
one-fold term of the proton torsion H-O-C=O. The template gives both oxygens the type of a hydroxyl oxygen,
which matches only the generic term X-C-OH-X.

The NCMC switch needs no change. It interpolates every global linearly on the device, and it accumulates the
work from the total energy, which includes the custom forces.

If two titratable residues are next to each other, they share scaled 1-4 pairs. If both atoms of such a pair
change their charge, the Coulomb part of the pair goes into a custom force that reads the globals of both sites.
With the charges of `ff19SB-constph.xml`, two side chains have no such pair, and a dipeptide that is titrated at
both ends has one, CA with CA. With the original charges of ff19SB, which also switch the backbone, two lysines
share ten such pairs, and a histidine followed by a cysteine shares four.

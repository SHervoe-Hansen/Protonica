# Protonation states next to any force field

Protonica reads the protonation states of a titratable residue from `<Protons>` blocks in XML.
The shipped `amber10-constph.xml` carries them inside the force field itself; for any other
force field they can live in a titration file loaded after it, such as `ff19SB_titration.xml`
next to OpenMM's `amber19/protein.ff19SB.xml`:

```python
from protonica import DATA_DIR
from protonica.cphforcefield import CpHForceField

ff = CpHForceField("amber19/protein.ff19SB.xml", f"{DATA_DIR}/ff19SB_titration.xml")
```

From there the usual path applies: {class}`~protonica.protonationbuilder.ProtonationBuilder`
renames the titratable residues, adds the protons and binds the sites,
{class}`~protonica.cphsimulation.CpHSimulation` takes the system, the sites and the reference
energies. The sites are named by Protonica's residue names (`HIP`, `LYS`, `CYS`, ...), so the
reference p$K_\mathrm{a}$ table, the pre-screen and the move set apply as usual.

## The format

Each titratable residue is one template with every proton, so that a state is a choice of
parameters rather than a change of atoms, followed by one `<State>` per protonation form:

```xml
<Residue name="HIP" override="1">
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

Every state lists every atom of the template with its charge, and may give an atom a `type` and
explicit `sigma` and `epsilon`; without them, the Lennard-Jones parameters are the type's. A
template in a titration file carries `override="1"` so that it replaces the plain template of
the same name. `proton_count` is the stoichiometry that enters the pH bias, `g_k` a placeholder
for the reference free energy, which Protonica takes from its calibrated tables instead.

## What switches with the state

The charges, sigma and epsilon of every state become parameter offsets of the `NonbondedForce`
on the site's lambda globals ({mod}`protonica.offsets`), 1-4 exceptions included; that is all the
shipped force field needs, because its states differ in their charges only.

When a residue's atoms change `type` between states, more than the charges differ: the bonded
terms among the atoms whose type changes, and the residue's CMAP map, where the force field
assigns maps by residue-specific backbone types. {class}`~protonica.cphforcefield.CpHForceField`
then derives the bonded terms of every state from the force field itself, by registering each
state as a residue template with its own types and reading every term off the capped tripeptide
ACE-X-NME, and {mod}`protonica.stateterms` moves the terms whose parameters differ into custom
forces that blend the per-state values on the same lambda globals: one `CustomBondForce`,
`CustomAngleForce` and `CustomTorsionForce` per site, and a `CustomCompoundBondForce` for a CMAP
map that differs. A proton that a state lacks is a dummy that keeps the protonated template's
type, so its bonded terms never change; with zero charge and zero epsilon it leaves no trace in
the state's energy. The NCMC switch needs no change: it interpolates every global linearly on the
device and accumulates the work from the total energy, custom forces included, so every vertex
of a switch is the force field's own residue of that state. For two titratable residues next to
each other, the Coulomb part of every scaled 1-4 pair they share whose two atoms both change charge
(ten pairs for two lysines, four for a histidine followed by a cysteine, whose N and H keep their
charges) goes into a custom force that reads both sites' globals.

## Amber ff19SB

`ff19SB_titration.xml`, generated from OpenMM's ff19SB by `dev/ff19sb/make_titration_xml.py`,
covers histidine (HIP, HID and HIE), lysine (LYS and LYN) and cysteine (CYS and CYM), each state
with the types and charges of that form's ff19SB template. Which terms a residue switches is a
property of ff19SB: histidine changes twenty-one bonded terms and keeps its map, lysine changes
nothing but its charges (and, like every residue here, the Lennard-Jones well of its dummy
proton), cysteine changes two torsions and its map. Tyrosine, for which ff19SB
ships no deprotonated template, and the carboxylates, whose four-placement representation needs
its own definitions, are not in the file yet.

No reference free energies are calibrated for this parameter set, so `reference_energies` has
to be passed explicitly. The hybrid engine decides its moves on the solute's nonbonded energy
alone and refuses sites that switch bonded terms or Lennard-Jones parameters. A bond whose
parameters change with the state (the five ring bonds of histidine) cannot be constrained: build
the System with `constraints=HBonds` at most; `AllBonds` and `HAngles` remove it from the
`HarmonicBondForce` and are refused. Under PME the long-range dispersion correction is computed
once by OpenMM from the parameters of each site's initial state and not updated along a switch;
between the forms of these residues the difference is about 0.01 kJ/mol at a 0.9 nm cutoff in
TIP3P (0.013 for histidine and lysine, 0.012 for cysteine; it grows as the inverse cube of the
cutoff), far below the thermal energy and absorbed by a calibration at the same cutoff, but not
zero.

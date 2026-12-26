# Protonation states in any force field

Protonica reads the protonation states of a titratable residue from `<Protons>` blocks in XML,
inside the residue templates of the force field. Two force fields ship with them:
`amber10-constph.xml`, which this page means by "the shipped force field", and `ff19SB-constph.xml`,
which is OpenMM's Amber ff19SB with the protonation states added. Each is loaded with a water model.
Reference free energies ship for the first in TIP3P and for the second in OPC:

```python
from protonica import CpHForceField

ff = CpHForceField("amber10-constph.xml", "tip3p.xml")
ff = CpHForceField("ff19SB-constph.xml", "amber19/opc.xml")
```

The bundled force fields are found by their names, as OpenMM's own are: a name that is neither a
path nor in OpenMM's data directories is looked for in Protonica's ({data}`protonica.DATA_DIR`).
That holds for a name given to `CpHForceField` or to `loadFile`. A file that another file names in
an `<Include>` is found by OpenMM, next to the including file or in OpenMM's own directories.

`ff19SB-constph.xml` replaces OpenMM's `amber19/protein.ff19SB.xml`. Load it with the other
components by their own files (nucleic acids, lipids, water, ions), not with `amber19-all.xml`,
which carries the plain protein templates as well and is refused for the duplicates. ff19SB was
parameterized with the OPC water model. With another one, `amber19/tip3p.xml` for instance, reference
energies have to be calibrated first (see {doc}`calibration`).

`amber10-constph.xml` goes with the water files of OpenMM's top folder: `CpHForceField("amber10-constph.xml",
"tip3p.xml")`, and `"ions_jc_tip3p.xml"` with them for a box with ions. Those in `amber14/` and `amber19/` hold the ions
too, and one of them, the cerium ion, has the name of a nucleotide of amber10 (`Residue template CE with the same
override level 0 already exists`).

Its templates of a protonated aspartate and glutamate that do not titrate (`ASH`, `GLH`) are the deprotonated residues
with a proton of charge zero. {class}`~protonica.cphforcefield.CpHForceField` refuses to build a system with one of them:
at low pH let those residues titrate (see {doc}`protonation-states`). The states of the residues that titrate are not
concerned.

Any other force field can be given its states the same way, in a copy of its own file or in a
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
the new values, as the `System` does, and they are then no longer the shipped force field's, so no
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
constant-pH residues and in the shipped force field; for the carboxylates the coupling changes
the syn/anti balance of the acid (see below). A term between two protons that are never real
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
of `ff19SB-constph.xml` leave no such pair between two side chains (below), and one, CA with CA, in a dipeptide that
is titrated at both ends; with ff19SB's own charges, which switch the backbone too, two lysines share ten, a
histidine followed by a cysteine four.

## Amber ff19SB

`ff19SB-constph.xml` is generated by `dev/ff19sb/make_ff19sb_constph.py` from OpenMM's
`amber19/protein.ff19SB.xml`, the charge table `dev/ff19sb/ff19sb_constph_charges.json` and the
shipped force field. It is OpenMM's file, element for element, with the protonation states added: a
`<Protons>` block in the HIP, LYS, CYS and TYR templates, whose states are the forms of histidine
(HIP, HID and HIE), lysine (LYS and LYN), cysteine (CYS and CYM) and tyrosine (protonated and
deprotonated); the templates of the carboxylates aspartate (AS4) and glutamate (GL4); and the two
terms of their representation; and the titratable termini (below): a `<Protons>` block in every
N-terminal template and a four-placement template after every C-terminal one. Each state has the types of that form's ff19SB template, where
ff19SB has one, and the constant-pH charges below. The templates themselves keep ff19SB's own
charges, so a residue that is not titrated is exactly ff19SB's, and for every standard residue the
file builds exactly OpenMM's System. Which terms a residue switches is a property of ff19SB: histidine changes
twenty-one bonded terms and keeps its map, lysine changes nothing but its charges and the
Lennard-Jones well of its dummy proton, cysteine changes two torsions and its map. The dummy
protons of histidine and cysteine lose their Lennard-Jones wells as well; a hydroxyl proton, the
dummy of tyrosine and of the carboxylates, has none to lose. A carboxylate changes its two C-O bonds, the three angles at the carboxyl carbon,
the torsions about CA-CB and CB-CG for aspartate and about CB-CG and CG-CD for glutamate (ten and
nine, counting the improper at the carboxyl carbon in its two atom orders; the proton torsions
about the C-O bonds do not switch), its map and the Lennard-Jones parameters of both oxygens.
Tyrosine changes its charges only (below).

### The constant-pH charges

The charges of the states come from `dev/ff19sb/ff19sb_constph_charges.json`, made in
`dev/ff19sb/resp_states/`. In every state of a residue, the main chain (N, H, CA, HA, C, O) and CB
carry one charge each, and the rest of the residue the charges of its form. All of them are fitted
together, for each residue type, to the HF/6-31G* electrostatic potentials of every one of its forms,
each as the capped residue in two backbone conformations, the protocol of the Amber charges ff19SB
uses (Cornell et al. 1995). The caps are held at ff19SB's charges, and each charge is restrained
harmonically toward the ff19SB charge of its own form rather than toward zero, as RESP restrains
it. The fitted charges therefore stay within 0.02 to 0.06 e (root mean square per residue) of ff19SB's,
where the potentials do not ask for more, and the shared atoms take the compromise the forms'
potentials call for; the largest single changes, up to 0.11 e, fall on main-chain atoms of the forms
whose own main chain differs most from the compromise (the carbonyl carbon of HIP and LYS, HA of CYM).
Even the dominant form's main chain is therefore not exactly ff19SB's, which matters for ff19SB's
residue-specific CMAP maps, fitted with ff19SB's own charges. Holding one form's main chain and CB group
at its own charges instead, with the main chain neutralized (st-AMBER 14SB's construction; Amber's
constant-pH residues hold the protonated form's main chain and let CB, HB2 and HB3 switch), costs the
other forms: their potentials then fit up to three times worse around the titrating group (the
thiolate the most). ff19SB has no tyrosinate; that form is restrained toward Amber's constant-pH
tyrosinate. `dev/ff19sb/resp_states/README.md` scores the alternatives.

The point of the shared atoms is transferability. A scaled 1-4 pair that crosses the residue
boundary joins an atom of the titratable residue (N, H, CA, HA, C, O or CB) to a backbone atom of
its neighbour, whose charge in ff19SB depends on the neighbour's residue type. If such a charge
switched with the state, the protonation free energy would depend on the neighbours through these
unscreened terms, and a reference free energy calibrated on the capped model compound would carry
over to a protein only approximately; Mongan, Case and McCammon (2004) hold the backbone charges of
Amber's constant-pH residues fixed for this reason. CB has scaled 1-4 partners in both neighbours as
well, so this file holds it too: with every such charge held, no scaled 1-4 term across a residue
boundary changes with the state. The ordinary, full-strength interactions with the neighbours'
charges remain and change with it, as for any group in a protein; how far they make a reference free
energy calibrated on the capped residue depend on the sequence is for calibrations in different
sequences to measure. HB2 and HB3 have no such partner and switch with the rest of the side
chain. The atom types still switch, so the CMAP map changes
with the state where ff19SB assigns a form its own; that depends on the backbone dihedrals only, not
on the neighbours.

When a residue is titrated, Protonica puts each of its atoms on its state's charge: the atoms that
change through the parameter offsets, and the atoms every state shares, whose charges here are not
the template's, by rebasing their particle parameters and 1-4 exceptions once, when the sites are
bound ({func}`~protonica.nonbondedexceptions.bindNonbondedExceptions`).

ff19SB has no deprotonated tyrosine, so the file defines one: the deprotonated state keeps every
ff19SB tyrosine type, and with them its bonded terms, Lennard-Jones parameters and CMAP map, and
carries fitted charges like the other forms. HH becomes a dummy with no charge; HO already has no
Lennard-Jones well. The switch is therefore a charge-only one, like those of the shipped force
field, and needs no custom force of its own.

The carboxylates use Amber's four-placement representation, as the shipped force field does:
two protons on each oxygen, state 0 the carboxylate (ASP, GLU) and states 1-4 the acid (ASH,
GLH) with its proton on one of the four placements, the second oxygen's two protons first
(HD21, HD22, then HD11, HD12 for aspartate). The acid template has its proton on OD2/OE2; for a
placement on the other oxygen the oxygen roles are swapped, so that the real atoms of every
placement carry the types of the ff19SB acid and the acid's constant-pH charges. The template types both oxygens as
hydroxyls, under which all four protons are bonded, and carries the carboxylate's charges. The
two protons on one oxygen are kept apart as in the shipped force field, by the two terms of
Amber's constant-pH parameter set that the file adds and takes from the shipped file: the
HO-OH-HO angle (134 degrees; k = 502.08 kJ/mol/rad² in OpenMM's convention, 60 kcal/mol/rad² in
Amber's) and the OH-C-HO-HO improper on the oxygen (k = 4.184 kJ/mol, periodicity 2), which
holds the two protons in plane with the C-O bond. Besides the constant-pH charges, they are the
only parameters in the file that are not ff19SB's; they couple two protons that are never real
together, and are therefore the same in every state. On the same topology, the System carries them exactly as the shipped force
field builds them. Reference p$K_\mathrm{a}$ values and the carboxyl orientation conventions of
{class}`~protonica.modeller.CpHModeller` apply to AS4 and GL4 as for the shipped force field.

The angle has a consequence for the real proton, in this file as in Amber's constant-pH
residues and the shipped force field. With the C-O-H angles at 113 degrees (113 + 113 + 134 =
360) it holds the two protons on one oxygen in one plane with the C-O bond, 180 degrees apart
about it; the torsions put that plane into the plane of the carboxyl group. The dummy
partner carries the torsions of a placement in which it is real, so its odd-periodicity C-O
torsion terms are those of the real proton with the opposite sign and cancel them, while the
even terms add up. Within a protonated state the real proton's syn/anti balance is therefore
Amber's constant-pH one rather than ff19SB's. For ACE-ASH-NME at the built geometry, turning the
pair from syn to anti costs about 19 kJ/mol in the alchemical system, of which 3.4 kJ/mol
come from the acid itself and 15.6 kJ/mol from the dummy partner's torsions; with `amber10-constph.xml` it costs
22 kJ/mol. The vertex identity holds at every geometry, but the dummy terms depend on where
the real proton sits, so they do not drop out of the syn/anti populations.

Reference free energies for this parameter set are bundled for OPC water, for the six side chains and the
six terminal families. A simulation finds them by itself, from the force field of its sites and from its water
(see {doc}`titration-settings`). It is built as in {doc}`running-cphmd`, with the two files of this force field and
its water in the box:

```python
ff = CpHForceField("ff19SB-constph.xml", "amber19/opc.xml")

modeller = CpHModeller(pdb.topology, pdb.positions)
modeller.addTitratableHydrogens(ff, pH=7.0, termini=True)
modeller.addSolvent(ff, model="opc", padding=1.2*nanometers, neutralize=False)
sites = modeller.getTitrationSites()

system = ff.createSystem(modeller.topology, nonbondedMethod=PME,
                         nonbondedCutoff=1.0*nanometers, constraints=HBonds)
system.addForce(MonteCarloBarostat(1.0*bar, 298.15*kelvin))
integrator = LangevinMiddleIntegrator(298.15*kelvin, 1.0/picosecond, 2.0*femtoseconds)

sim = CpHSimulation(modeller.topology, system, integrator, sites, pH=7.0)
print(sim.getReferenceEnergies())
# ReferenceEnergies(forcefield='ff19sb', waterModel='opc', ...)
```

The energies belong to these charges, OPC, 298.15 K, 1 bar, no salt and a 1.0 nm cutoff. The side chains were
calibrated as ACE-X-NME and the termini as alanine pentapeptides, and every one of these compounds then
titrates within 0.06 pKa units of its pKa (the 95 % intervals of that check are 0.03 to 0.11). In
Ac-AAXAA-NH2 and Ac-GGXGG-NH2 the reference free energies of cysteine, aspartate, lysine and histidine's HE2
differ by at most 0.06 pKa units between the two sequences, those of histidine's HD1 by 0.18. Against the
released values, those of ACE-X-NME in a smaller box, Ac-AAXAA-NH2's differ by +0.04 (Cys), +0.09 (Asp), -0.14 (Lys and
HE2) and -0.31 (HD1). Three things have
not been measured: how much the termini's values depend on the neighbouring residue (see below), how
much the net-charge and solvent-density terms of a periodic box change between a model compound's box and
a protein's, and how far the switching CMAP map ties aspartate, glutamate and cysteine to the
conformation of their own backbone. With another water model, or other charges, calibrate again
({doc}`calibration`).

In another water no table is found: a {class}`~protonica.cphsimulation.CpHSimulation` that is given none
raises a `ValueError` that names `ff19sb`, the water and the tables there are, before it touches the System.
The table of another force field is not used in its place, for the charge-only tyrosine no more than for the
rest. A bundled file is recognized by its content, wherever it lives, so a modified copy under a bundled
name is the states of a file of your own. A table that is passed and names another force field than the
sites' (`amber10` or `ff19sb` in its metadata, as the bundled files have it) is used, with a `UserWarning`
that says so. The hybrid engine decides its moves on the solute's nonbonded energy
alone and refuses sites that switch bonded terms or Lennard-Jones parameters. A bond or angle
whose parameters change with the state must stay flexible. `constraints=HBonds` works for every
residue here. `AllBonds`, and `HAngles`, which in OpenMM constrains every bond as well, constrain
the five ring bonds of histidine and the two C-O bonds of a carboxylate, and are refused for
them; lysine, cysteine and tyrosine accept both. An engine with `freeze="titratable"` accepts neither,
whatever the residue: the bonds to its neighbours would join atoms that are held fixed to atoms that move.
Under PME the long-range dispersion
correction is computed once by OpenMM from the parameters of each site's initial state and not
updated along a switch; between the forms of these residues the difference is small at a 0.9 nm
cutoff in TIP3P (0.013 kJ/mol for histidine and lysine, 0.012 for cysteine, 0.047 for the
carboxylates, whose oxygens change their Lennard-Jones parameters, none for tyrosine, whose
states share them; it grows as the inverse cube of the cutoff), far below the thermal energy and
absorbed by a calibration at the same cutoff, but not zero. The dummy protons, which have no Lennard-Jones well, enter that correction only
through its particle-count prefactor, a state-independent constant of about 1e-3 kJ/mol for a
few hundred particles.

### Titratable termini

The termini follow st-AMBER 14SB (Sequeira, Roitberg and Machuqueiro 2025), an Amber-family
constant-pH force field that titrates them. Each terminus has three families: glycine, proline, and
every other residue type, the generic family. In every residue type of a family the terminal main
chain carries one charge set per protonation form: N, H1-H3, CA, HA, C and O at the N terminus; N,
H, CA, HA, C, O, OXT and the acid's proton at the C terminus. A residue type of the generic family
keeps its own ff19SB side chain, with the difference that keeps the residue's charge an integer
spread evenly over CB and its hydrogens (up to 0.151 e, for the C-terminal aspartate). Glycine and
proline carry their fits entirely. Because the change of charges is the same in every member, the
pKa and the reference free energy are looked up under the family (`NTERM`, `NTERM_GLY`,
`NTERM_PRO`, `CTERM`, `CTERM_GLY`, `CTERM_PRO`; the `family` attribute of the `<Protons>` block,
{attr}`~protonica.titration_data.TitrationSite.referenceKey`), and `pKa.json` gives every family
the values of alanine pentapeptides, 8.0 and 3.67 (Thurlkill et al. 2006).

The charges are fitted as the side-chain states are (`dev/ff19sb/resp_termini/`): restrained joint
fits to the HF/6-31G* potentials of both forms of the family's model compound, X-NME or ACE-X with X
alanine, glycine or proline, in two backbone conformations, restrained toward ff19SB's terminal
charges (the neutral forms toward the titrating group of LYN's amine or ASH's carboxyl, as st-AMBER
builds them). The atoms that switch are st-AMBER's: N, H1-H3, CA and HA at the N terminus (proline's
CD, HD2 and HD3 too), CA, HA, C, O, OXT and the proton at the C terminus. The terminal N and C
themselves have a scaled 1-4 partner in the neighbouring residue, so unlike a side chain a terminus
cannot hold every such atom; holding them anyway distorts the potential of the titrating group
(three times st-AMBER's error near the C-terminal carboxyl), so the families accept scaled 1-4
terms across the boundary that switch with the state. They make the protonation free energy depend
on the neighbour's residue type: a static vacuum estimate of the switching 1-4 terms spreads by 19
to 74 kJ/mol (3 to 13 pKa units) over the twenty types the neighbour can be, an upper bound, since
it averages neither conformations nor solvent; calibrations in different sequences are to measure
how much of it survives. `dev/ff19sb/resp_termini/README.md` scores the alternatives.

An N terminus titrates on its own template: state 0 the charged amine, state 1 the neutral one with H3 a
dummy, on the template's types (an amine nitrogen keeps its type in LYN as well), so the switch is a
charge-only one. A primary amine needs no other neutral state, as rotating the amine puts the dummy at
any of the three places; proline's is a secondary amine, whose two nitrogen invertomers no rotation
interconverts, so state 2 is its other one, with H2 the dummy and H3 carrying H2's charge. The two are
one macrostate, as the carboxylates' placements are, and its reference energy is combined over the two
from the deprotonated side ({func}`~protonica.calibration.channelEdges`; see the calibration guide). In water a direct swap between them is hardly ever accepted, as the
dummy sits where the lone pair points, which water hydrogen-bonds; the invertomers exchange through the
charged amine. The template keeps ff19SB's charges, so a terminus that is not titrated is exactly
ff19SB. A C terminus titrates on a four-placement template CX4 (CALA4, ...) after its C-terminal
template, built as AS4 is: two dummy protons on each oxygen, HXT1 and HXT2 on OXT, HO1 and HO2 on O, the
first of each pair the syn one; state 0 the carboxylate, on the template's types, and states 1-4 the
acid with its proton on HXT1, HXT2, HO1 and HO2, typed as ASH's carboxyl (hydroxyl oxygen, carbonyl
oxygen, proton). ff19SB has no improper of its own for an alpha-carboxylic acid, so the carboxyl carbon
takes the wildcard one, whose outer atoms OpenMM orders by the order of the atoms; derived in the
template's order, it is the same atom quadruple in every state, and a placement on O is the mirror image
of one on OXT up to that term. The C terminus of a cystine and of hydroxyproline cannot titrate. Like a
carboxylate's, a C terminus's C-O bonds switch, so `AllBonds` and `HAngles` are refused for it; an N
terminus accepts every constraint mode.
{meth}`~protonica.modeller.CpHModeller.addTitratableHydrogens` titrates the termini passed as `termini`
(`True` for every terminus the force field has states for, or a list of `(residue, "N" or "C")` pairs),
names a terminus's atoms as its template does and adds a C terminus's dummy protons. A residue carries
one site: the side chain of a residue at a chain end does not titrate, and the two termini of a
one-residue chain cannot both titrate, so `termini=True` leaves them out. A C terminus that is not
titrated loses the dummy protons it carries in a structure that Protonica prepared before, so that it
takes ff19SB's own template.

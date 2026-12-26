# Force fields and water

Two force fields with protonation states ship with Protonica, each with reference energies for one water model:

| | amber10 | ff19SB |
|---|---|---|
| Files | `"amber10-constph.xml", "tip3p.xml"` | `"ff19SB-constph.xml", "amber19/opc.xml"` |
| Ions | one file more, `"ions_jc_tip3p.xml"` | in the file of the water |
| Water | TIP3P | OPC |
| What titrates | Asp, Glu, His, Cys, Lys, Tyr | the same, and the chain ends |
| What changes with the state | charges | charges and, in all but Tyr, a few Lennard-Jones or bonded terms |
| Engine | NCMC, or the hybrid one | NCMC |

ff19SB is the recent one of the two. Its authors made it for OPC, and its chain ends titrate. amber10 with TIP3P is what the
examples use, and what Amber's own constant-pH residues were made for. The {doc}`hybrid engine <hybrid-solvent>` needs it, and
it is the faster of the two, because a water has three particles instead of four. ff19SB has been calibrated and checked with model
compounds, and no protein has been titrated with it so far.

Arginine does not titrate in either: its pKa is near 14, so it is charged at every pH at which a protein is studied.

```python
from protonica import CpHForceField

ff = CpHForceField("amber10-constph.xml", "tip3p.xml", "ions_jc_tip3p.xml")
ff = CpHForceField("ff19SB-constph.xml", "amber19/opc.xml")
```

The two files of Protonica are found by their names, as OpenMM's own are, by `CpHForceField` and by its `loadFile`. (They are in
{data}`protonica.DATA_DIR`. A file that another one names in an `<Include>` is found by OpenMM, which does not look there.)

{doc}`own-force-field` says how to write the protonation states for another force field, and
{doc}`../theory/ff19sb-parameters` where the parameters of this ff19SB come from.

## amber10 in TIP3P

The file is adapted from the one of the Chodera laboratory's [protons](https://github.com/choderalab/protons). It goes with
the water files of OpenMM's top folder. Those in `amber14/` and `amber19/` hold the ions too, and one of
them, the cerium ion, has the name of a nucleotide of amber10. OpenMM then stops with `Residue template CE with the same
override level 0 already exists`.

Its templates of a protonated aspartate and glutamate that do not titrate (`ASH`, `GLH`) are the deprotonated residues
with a proton of charge zero. {class}`~protonica.cphforcefield.CpHForceField` refuses to build a system with one of them:
at low pH let those residues titrate (see {doc}`protonation-states`). The states of the residues that titrate are not
concerned.

The file has states for the bases of nucleic acids too. Neither their pKa nor their reference energies ship with Protonica:
both have to be given, and the energies calibrated first. So a base titrates only if `residues=` names it, as `"DG"`.

## ff19SB in OPC

`ff19SB-constph.xml` takes the place of OpenMM's `amber19/protein.ff19SB.xml`. Load nucleic acids, lipids and the rest by
their own files, and not with `amber19-all.xml`, which has the plain protein templates as well. Apart from its two files,
its water and the call that reads the logs (below), a script is as in {doc}`running-cphmd`:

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

simulation = CpHSimulation(modeller.topology, system, integrator, sites, pH=7.0)
print(simulation.getReferenceEnergies())
# ReferenceEnergies(forcefield='ff19sb', waterModel='opc', ...)
```

The analysis is that of any run: a log says how many protons each state of its sites has. (Logs from before the first release do not.
They need the name of the force field, `forcefieldXML="ff19SB-constph.xml"` or `--forcefield ff19SB-constph.xml`, or the chain ends are left out, with a
warning.)

### Chain ends

`termini=True` titrates every chain end that the force field has states for, and a list of pairs, such as
`[(residue, "N"), (residue, "C")]`, only those in it. An N terminus titrates around pH 8 and a C terminus around 3.7. A
residue has one site, so the side chain of a residue at a chain end does not titrate, and of a chain of one residue `True`
takes neither end. The C terminus of a cystine or a hydroxyproline cannot titrate. A C terminus that is not titrated loses the extra
protons that it may have from an earlier preparation, and is ff19SB's own again.

### How far the values are tested

The energies belong to these charges, OPC, 298.15 K, 1 bar, no salt and a 1.0 nm cutoff. The side chains were
calibrated as ACE-X-NME and the termini as alanine pentapeptides, and every one of these compounds then
titrates within 0.06 pKa units of its pKa (the 95 % intervals of that check are 0.03 to 0.11). In
Ac-AAXAA-NH2 and Ac-GGXGG-NH2 the reference free energies of cysteine, aspartate, lysine and histidine's HE2
differ by at most 0.06 pKa units between the two sequences, those of histidine's HD1 by 0.18. Against the
released values, those of ACE-X-NME in a smaller box, Ac-AAXAA-NH2's differ by +0.04 (Cys), +0.09 (Asp), -0.14 (Lys and
HE2) and -0.31 (HD1). Two things have
not been measured: how much the termini's values depend on the neighboring residue ({doc}`../theory/ff19sb-parameters`), and
how far the switching CMAP map ties aspartate, glutamate and cysteine to the conformation of their own backbone. What the box
of a protein adds is known, and the analysis takes it off ({ref}`protein-box-offset`).

## What is refused, and what is not

A force field, a water, an engine and a set of constraints have to fit each other. The constructor of the simulation looks at
that before it changes the `System`:

| Case | What happens |
|---|---|
| ff19SB in another water than OPC, amber10 in another than TIP3P | A `ValueError` names the force field, the water and the tables that there are. No other table is used in its place. Calibrate one ({doc}`calibration`) and pass it. |
| A bundled file that was changed | It is a force field of your own, whatever its name, and has no table: the files are told by their content. |
| A table that was made for another force field | It is used if you pass it, and a `UserWarning` says so. |
| ff19SB with the hybrid engine | It is refused. That engine sees the charges change, and not the Lennard-Jones and bonded terms. |
| `constraints=HBonds` | It works for every residue. |
| `constraints=AllBonds` or `HAngles`, which constrain every bond in OpenMM | They are refused for a histidine, a carboxylate and a C terminus of ff19SB, whose bonds change with the state. Lysine, cysteine, tyrosine and an N terminus take them, and so does all of amber10. |
| The same with `freeze="titratable"` | It is refused for every residue: the bonds to the neighbors would join atoms that are held to atoms that move. |

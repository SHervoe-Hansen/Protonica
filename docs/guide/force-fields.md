# Force fields and water

Protonica comes with two force fields that have protonation states. Each has reference energies for one water
model:

| | amber10 | ff19SB |
|---|---|---|
| Files | `"amber10-constph.xml", "tip3p.xml"` | `"ff19SB-constph.xml", "amber19/opc.xml"` |
| Ions | one more file, `"ions_jc_tip3p.xml"` | in the file of the water |
| Water | TIP3P | OPC |
| What titrates | Asp, Glu, His, Cys, Lys, Tyr | the same, and the chain ends |
| What changes with the state | charges | charges and, in all but Tyr, a few Lennard-Jones or bonded terms |
| Engine | NCMC, or the hybrid one | NCMC |

ff19SB is the newer of the two. Its authors made it for OPC water, and its chain ends can titrate. The examples
use amber10 with TIP3P, and the constant-pH residues of Amber were made for this combination. The
{doc}`hybrid engine <hybrid-solvent>` needs amber10. This force field is also the faster of the two, because a
TIP3P water has three particles and an OPC water has four.

ff19SB has been calibrated and checked with model compounds, but only one protein has been titrated with it so
far. This is lysozyme, in the example for {doc}`pH replica exchange <replica-exchange>`. Compared with
experiment, its pKa values have an RMSE of 1.0 unit with ff19SB and of 0.7 units with amber10. Both runs were
short, and the correction for the box leaves a different error in each water. The runs therefore do not show
which force field is better.

Arginine does not titrate with either of them. Its pKa is near 14, so it is charged at every pH at which
proteins are studied.

```python
from protonica import CpHForceField

ff = CpHForceField("amber10-constph.xml", "tip3p.xml", "ions_jc_tip3p.xml")
ff = CpHForceField("ff19SB-constph.xml", "amber19/opc.xml")
```

`CpHForceField` and its method `loadFile` find Protonica's two files by their names, like OpenMM's own files.
The files are in the folder {data}`protonica.DATA_DIR`. If another file names one of them in an `<Include>`,
OpenMM looks for it, and it does not search this folder.

{doc}`own-force-field` explains how to write the protonation states for another force field.
{doc}`../theory/ff19sb-parameters` describes where the parameters of this ff19SB come from.

## amber10 in TIP3P

The file is adapted from the one in the package [protons](https://github.com/choderalab/protons) of the Chodera
laboratory. Use it with the water files in the top folder of OpenMM. The water files in `amber14/` and
`amber19/` also contain the ions, and one of them, the cerium ion, has the same name as a nucleotide of amber10.
OpenMM then stops with `Residue template CE with the same override level 0 already exists`.

The file also has templates for a protonated aspartate and a protonated glutamate that do not titrate (`ASH`,
`GLH`). They are the deprotonated residues with a proton of charge zero.
{class}`~protonica.cphforcefield.CpHForceField` refuses to build a system with one of them, so let these
residues titrate at low pH (see {doc}`protonation-states`). This does not concern the states of the residues
that titrate.

The file has states for the bases of nucleic acids too. Protonica does not come with their pKa values or their
reference energies. You have to give both, and you have to calibrate the energies first. A base therefore
titrates only if you name it in `residues=`, for example as `"DG"`.

## ff19SB in OPC

`ff19SB-constph.xml` replaces the file `amber19/protein.ff19SB.xml` of OpenMM. Load nucleic acids, lipids and
other molecules from their own files. Do not use `amber19-all.xml`, because it also has the plain templates of
the protein. Apart from the two files, the water and the call that reads the logs (see below), a script is the
same as in {doc}`running-cphmd`:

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

The analysis is the same as for any run, because a log contains the number of protons in each state of its
sites. Logs from before the first release do not contain it. They need the name of the force field,
`forcefieldXML="ff19SB-constph.xml"` or `--forcefield ff19SB-constph.xml`. Without it the chain ends are left
out, with a warning.

### Chain ends

`termini=True` titrates every chain end for which the force field has states. With a list of pairs, such as
`[(residue, "N"), (residue, "C")]`, only the chain ends in the list titrate. An N terminus titrates around pH 8
and a C terminus around pH 3.7.

A residue has only one site. The side chain of a residue at a chain end therefore does not titrate, and if a
chain has only one residue, `True` titrates neither of its ends. The C terminus of a cystine or a hydroxyproline
cannot titrate. If a C terminus that does not titrate has extra protons from an earlier preparation, they are
removed, and it is again the C terminus of the original ff19SB.

### How well the values are tested

The energies belong to these charges, OPC water, 298.15 K, 1 bar, no salt and a cutoff of 1.0 nm. The side
chains were calibrated as ACE-X-NME, and the termini as alanine pentapeptides. As a check, each of these
compounds was titrated with the energies, and the result was within 0.06 pKa units of its pKa. The 95 %
intervals of this check are 0.03 to 0.11.

To see how much the values depend on the sequence, two peptides were compared, Ac-AAXAA-NH2 and Ac-GGXGG-NH2.
The reference free energies of cysteine, aspartate, lysine and the proton HE2 of histidine differ by at most
0.06 pKa units between them. For the proton HD1 of histidine, the difference is 0.18. The values in Ac-AAXAA-NH2
were also compared with the released ones, which come from ACE-X-NME in a smaller box. They differ by +0.04
(Cys), +0.09 (Asp), -0.14 (Lys and HE2) and -0.31 (HD1).

Two effects have not been measured. The first is how much the values of the termini depend on the neighboring
residue ({doc}`../theory/ff19sb-parameters`). The second is how strongly the CMAP map, which switches with the
state, ties aspartate, glutamate and cysteine to the conformation of their own backbone. The effect of the box
of a protein is known to about 0.2 units in OPC, and the analysis corrects for it ({ref}`protein-box-offset`).

## Which combinations are possible

The force field, the water, the engine and the constraints have to fit each other. The constructor of the
simulation checks this before it changes the `System`:

| Case | What happens |
|---|---|
| ff19SB in a water other than OPC, or amber10 in a water other than TIP3P | A `ValueError` names the force field, the water and the tables that are available. Protonica does not use another table in its place. Calibrate one ({doc}`calibration`) and pass it. |
| A bundled file that was changed | Protonica recognizes the files by their content. A changed file is a force field of your own, whatever its name, and it has no table. |
| A table that was made for another force field | It is used if you pass it, and a `UserWarning` says so. |
| ff19SB with the hybrid engine | This is refused. The engine takes only the changes of the charges into account, and not those of the Lennard-Jones and bonded terms. |
| `constraints=HBonds` | This works for every residue. |
| `constraints=AllBonds` or `HAngles`, which constrain every bond in OpenMM | They are refused for a histidine, a carboxylate and a C terminus of ff19SB, because their bonds change with the state. They work for lysine, cysteine, tyrosine and an N terminus, and for all of amber10. |
| The same with `freeze="titratable"` | This is refused for every residue. The bonds to the neighbors would join atoms that are held fixed to atoms that move. |

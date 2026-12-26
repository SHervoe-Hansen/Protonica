# Net-charge treatment

```{important}
The NCMC engine gives the pKa of a protein in explicit water too high, by about one unit for lysozyme with 1 nm of
padding. The analysis takes that off, from what the logs record of the box. The simulation does not: given pH 7, it shows
that protein as it is at pH 5.9. [Below](protein-box-offset) are the reason, and what to do where the logs do not say it.
```

Removing or adding a proton changes the net charge of the simulation box, and under particle-mesh Ewald
that change must be accounted for. Protonica relies on the uniform neutralizing background of the lattice
sum: the net charge is left in place, and no ion is added for it. This is the `charge_accumulation` scheme,
in which the bundled reference energies of the NCMC engine were calibrated (see {doc}`calibration` and
{doc}`titration-settings`).

The net charge that the box has when the run starts is set when it is built. With `neutralize=True`
(OpenMM's default) {meth}`~protonica.modeller.CpHModeller.addSolvent` adds the ions that make it zero, and
it counts each titration site in the protonation state that it starts in, that of the pH the structure was
prepared for (`pH=` of {meth}`~protonica.modeller.CpHModeller.addTitratableHydrogens`, 7.0 unless it is given; see
{doc}`protonation-states`). Lysozyme is given eighteen chloride ions at pH 2, where its nine side-chain
carboxylates and its histidine start protonated, and eight at pH 7. With
`neutralize=False` no such ions are added, and the background takes up the whole charge.

(protein-box-offset)=
## The offset of a protein's box

Under a lattice sum the electrostatic potential is zero on average over the whole box, whatever the box holds. The
potential of a water molecule, averaged over the space around it, is negative, because its positive charges lie
outside its negative one. The lattice sum makes up for that by raising the potential everywhere, the more so the
more of the box is water. With $n$ water molecules per volume of the whole box, it is raised by

$$
\phi = \frac{\gamma\, n}{6\varepsilon_0}, \qquad \gamma = \sum_i q_i r_i^2 ,
$$

where the sum runs over the charges of the water model and $r_i$ is their distance from the oxygen.

A deprotonation lowers the charge of the box by one, so its free energy contains $-\phi$. The reference energies come
from small boxes that are almost all water. A protein takes the place of many water molecules, $n$ is smaller, and
each deprotonation costs more than it should: the pKa of every site comes out too high, that of a base like that of
an acid. As every proton costs the same too much, the result is that of a shifted pH. All the titration curves of
the protein move along the pH axis by

$$
\Delta = \frac{\gamma\,(n_\text{cal} - n)}{6\varepsilon_0\, RT \ln 10} = c\,(n_\text{cal} - n),
$$

with $n_\text{cal}$ the value of $n$ in the boxes of the calibration, and keep their shape.

| Bundled reference energies | $\gamma/6\varepsilon_0$ | $c$ at 298.15 K | $n_\text{cal}$ |
|---|---|---|---|
| amber10 in TIP3P | 2.224 kJ mol⁻¹ nm³ | 0.390 nm³ | 32.3 nm⁻³ |
| ff19SB in OPC | 2.908 kJ mol⁻¹ nm³ | 0.509 nm³ | 32.6 nm⁻³ |

A truncated octahedron of lysozyme with 1 nm of padding holds about 29.4 water molecules per nm³. Its pKa are 1.1 units
too high, and a run at pH 7 shows the protein as it is at pH 5.9. In a cube with 1.2 nm of padding it is 30.4 molecules
and 0.7 units. The offset falls as the volume of the box grows, so twice the volume halves it.

**The analysis corrects for it.** A {class}`~protonica.reporters.ProtonationReporter` writes the offset of the box into every
record. {class}`~protonica.analysis.TitrationCurves` and `protonica analyze` fit the curve over the pH less that offset, and say
so under the table. A point has both, the pH of its run (`pH`) and the one that its fraction belongs to (`correctedPH`,
`pH_corrected` in the files). `boxOffset=0` leaves everything as it was run.

**The simulation runs at the pH that it is given.** To see a protein at pH 7, or in the pH range of its acids, give it a pH
that is higher by the offset. A ladder of pH values is moved in the same way:

```python
from protonica.calibration import boxOffset

volumes = []                                     # once the box has settled
for _ in range(100):
    simulation.step(500)
    volume = simulation.context.getState().getPeriodicBoxVolume()
    volumes.append(volume.value_in_unit(nanometer**3))
offset = boxOffset(simulation, volume=sum(volumes)/len(volumes))
simulation.pH = 7.0 + offset
```

(In the box of a protein the volume of one moment, `boxOffset(simulation)`, would do as well, to some hundredths. In that of a small compound it
fluctuates by 1.3 %, which is worth 0.16 pH units.)

**Logs that say nothing of the box** are not corrected, and a line under the table says that. Give them the offset:
`TitrationCurves.fromLogs("*.pro", boxOffset=1.1)`, or `--box-offset 1.1`. For a simulation built as the run was it is
`boxOffset(simulation, volume=...)`, with the mean volume of the run, which is in the output of a `StateDataReporter(..., volume=True)` and
in the box vectors of the trajectory. By hand it is `0.390*(32.3 - waters/volume)` with
amber10 in TIP3P, and the volume in nm³. For a run with the {doc}`hybrid engine <hybrid-solvent>` it is 0: that engine decides
its moves by energies in implicit solvent, which have no such offset.

**Where the formula does not hold**, `boxOffset()` says why, and the logs leave the offset out:

- in a box with a membrane or a cosolvent, whose molecules have a potential of their own. For a peptide beside a lipid
  bilayer, Radak et al. ([*J. Chem. Theory Comput.* 2017, **13**, 5933](https://doi.org/10.1021/acs.jctc.7b00875)) took the
  offset from the mean potential across the box, in a run of its own;
- in a box that is held at another volume than the one at 1 bar, as one that `addSolvent` has just packed: that of lysozyme with
  1 nm of padding is 9 % too large, and larger boxes are less so. The formula is for water that is missing, and not for water
  that is thin: in such a box the acids follow it and the bases do not. Let it relax with a barostat first. (Up to 2 % too much
  goes unnoticed in a mean volume, which is worth up to 0.3 pH units. The volume of one moment fluctuates, so there it is up to
  2.3 % in the box of a protein and 4.5 % in the 2.4 nm of a compound.)
- without a lattice sum, in a water model that Protonica does not know, and with reference energies of your own that do not
  record their [water density](calibration.md).

The difference between the pKa of two sites in one box has none of the offset, nor has that of one site between two boxes
of the same composition (a mutant, another salt concentration).

The formula is the leading term. What it leaves out is the protein's own charges, the orientation of the water at its
surface, and the size of the box. The last was measured for two compounds: between boxes of 2.3 nm, which the
calibration has, and of 6 nm, the reference energy of cysteine rises by 1.6 kJ/mol beyond the formula and that of
lysine falls by 0.6, which is 0.3 and 0.1 pKa units. The errors of the pKa do not hold this.

The formula is that of Rocklin, Mobley, Dill and Hünenberger ([*J. Chem. Phys.* 2013, **139**,
184103](https://doi.org/10.1063/1.4826261)), who call it the correction for discrete solvent. Huang, Chen, Wallace and
Shen ([*J. Chem. Theory Comput.* 2016, **12**, 5411](https://pmc.ncbi.nlm.nih.gov/articles/PMC5713900)) apply it to
constant-pH simulations in explicit water: with 1 nm of padding it lowers the pKa of the acids of lysozyme by 0.9 and
that of its histidine by 0.8.

## A co-ion

Chen and Roux ([*J. Chem. Theory Comput.* 2015, **11**, 3919](https://doi.org/10.1021/acs.jctc.5b00261)) keep the box
neutral: whenever a proton is added or removed, a water molecule far from the protein becomes an ion, or an ion becomes
water. The offset is not in the result, because the potential acts on the ion as it does on the site, so this serves a
membrane as well. Its price is longer switches, for their work varies more, and reference energies of its own. Protonica
does not have it yet. It is planned as an option.

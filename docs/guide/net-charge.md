# Net-charge treatment

```{important}
With the NCMC engine, the pKa values of a protein in explicit water are too high. For lysozyme with 1 nm of
padding, the error is more than one unit. The analysis corrects the pKa values for this, with the data that the
logs contain about the box. The simulation itself is not corrected. If you give it pH 7, it shows this protein
as it is at a pH below 6. The section [below](protein-box-offset) explains the reason, and what to do if the
logs do not contain the offset.
```

When a proton is removed or added, the net charge of the simulation box changes. With particle-mesh Ewald, this
change has to be accounted for. Protonica uses the uniform neutralizing background of the lattice sum for this.
The net charge stays in the box, and no ion is added for it. This scheme is called `charge_accumulation`. The
bundled reference energies of the NCMC engine were calibrated with it (see {doc}`calibration` and
{doc}`titration-settings`).

The net charge at the start of a run is set when you build the box. With `neutralize=True`, the default in
OpenMM, {meth}`~protonica.modeller.CpHModeller.addSolvent` adds the ions that make it zero. The method counts
each titration site in the protonation state in which it starts. This state belongs to the pH for which you
prepared the structure, which is the argument `pH=` of
{meth}`~protonica.modeller.CpHModeller.addTitratableHydrogens` (7.0 by default, see {doc}`protonation-states`).

Lysozyme, for example, gets eighteen chloride ions at pH 2, where its nine side-chain carboxylates and its
histidine start protonated. At pH 7 it gets eight. With `neutralize=False` no such ions are added, and the
background takes up the whole charge.

(protein-box-offset)=
## The offset of a protein's box

With a lattice sum, the average of the electrostatic potential over the whole box is zero, whatever the box
contains. The potential of a water molecule, averaged over the space around it, is negative, because its
positive charges lie outside its negative one. The lattice sum compensates for this by raising the potential
everywhere. The more of the box is water, the more it is raised. With $n$ water molecules per volume of the
whole box, the potential is raised by

$$
\phi = \frac{\gamma\, n}{6\varepsilon_0}, \qquad \gamma = \sum_i q_i r_i^2 ,
$$

where the sum runs over the charges of the water model, and $r_i$ is their distance from the oxygen.

A deprotonation lowers the charge of the box by one, so its free energy contains $-\phi$. The reference energies
come from small boxes that are almost all water. A protein takes the place of many water molecules, so $n$ is
smaller and each deprotonation costs more than it should. The pKa of every site is then too high, for a base as
well as for an acid. Every proton costs too much by the same amount, so the result is the same as with a shifted
pH. All titration curves of the protein move along the pH axis by

$$
\Delta = \frac{\gamma\,(n_\text{cal} - n)}{6\varepsilon_0\, RT \ln 10} = c\,(n_\text{cal} - n),
$$

where $n_\text{cal}$ is the value of $n$ in the boxes of the calibration. The curves keep their shape.

| Bundled reference energies | $\gamma/6\varepsilon_0$ | $c$ at 298.15 K | $n_\text{cal}$ |
|---|---|---|---|
| amber10 in TIP3P | 2.224 kJ mol⁻¹ nm³ | 0.390 nm³ | 32.3 nm⁻³ |
| ff19SB in OPC | 2.908 kJ mol⁻¹ nm³ | 0.509 nm³ | 32.6 nm⁻³ |

A truncated octahedron of lysozyme with 1 nm of padding contains about 29.4 water molecules per nm³. By this
formula, its pKa values are 1.1 units too high, and a run at pH 7 shows the protein as it is at pH 5.9. In a
cube with 1.2 nm of padding, the numbers are 30.4 molecules and 0.7 units. The offset decreases as the volume of
the box grows. In a box with twice the volume, about 40 % of it is left.

```{figure} ../_static/box-offset.png
:alt: Two panels. On the left, the mean potential against the distance from the protein, in a box with 1 nm of padding and in one with 3.5 nm. It is high inside the protein and below zero in the water, at -9.4 kJ/mol in the small box and at -3.2 in the large one. On the right, the offset of the pKa values against the padding. It falls from about 1.6 units at 0.8 nm to 0.3 units at 3.5 nm.
:width: 100%
:name: box-offset-figure

Lysozyme in boxes of different size. Left: the mean potential in TIP3P, by the distance from the protein. It is
high inside the protein, and its mean over the box is zero, so it is below zero in the water. The smaller the
box, the lower it is. Right: the offset of the pKa values that follows from this. The points were measured in
simulations, and the lines show the formula of this section. Both are relative to the boxes of the calibration.
```

**The analysis corrects for the offset.** A {class}`~protonica.reporters.ProtonationReporter` writes the offset
of the box into every record. {class}`~protonica.analysis.TitrationCurves` and `protonica analyze` subtract it
from the pH before they fit the curve, and they say so below the table. Each point has two pH values. The first
is the pH of its run (`pH`), and the second is the pH to which its fraction belongs (`correctedPH`, or
`pH_corrected` in the files). With `boxOffset=0` nothing is corrected.

**The simulation runs at the pH that you give it.** To see a protein at pH 7, or in the pH range of its acids,
give the simulation a pH that is higher by the offset. A ladder of pH values is shifted in the same way:

```python
from protonica.calibration import boxOffset

volumes = []                                     # after the box has equilibrated
for _ in range(100):
    simulation.step(500)
    volume = simulation.context.getState().getPeriodicBoxVolume()
    volumes.append(volume.value_in_unit(nanometer**3))
offset = boxOffset(simulation, volume=sum(volumes)/len(volumes))
simulation.pH = 7.0 + offset
```

In the box of a protein, you could also use the volume at one moment, with `boxOffset(simulation)`. The error is
then a few hundredths of a pH unit. In the box of a small compound, the volume fluctuates by 1.3 %, which
corresponds to 0.16 pH units.

**Logs without the offset** are not corrected, and a line below the table says so. In this case, give the offset
yourself, with `TitrationCurves.fromLogs("*.pro", boxOffset=1.1)` or `--box-offset 1.1`. You can calculate it
with `boxOffset(simulation, volume=...)` for a simulation that is built like that of the run. The volume is the
mean volume of the run. You can get it from the output of a `StateDataReporter(..., volume=True)` or from the
box vectors of the trajectory.

For amber10 in TIP3P you can also use the formula `0.390*(32.3 - waters/volume)`, with the volume in nm³. For a
run with the {doc}`hybrid engine <hybrid-solvent>` the offset is 0. This engine decides its moves with energies
in implicit solvent, which do not have such an offset.

**The formula does not hold in every box.** Where it does not, `boxOffset()` gives the reason, and the logs do
not contain the offset. There are three cases:

- A box with a membrane or a cosolvent, because their molecules have a potential of their own. For a peptide
  next to a lipid bilayer, Radak et al. ([*J. Chem. Theory Comput.* 2017, **13**,
  5933](https://doi.org/10.1021/acs.jctc.7b00875)) took the offset from the mean potential across the box, in a
  separate run.
- A box whose volume differs from that at 1 bar, such as a box that `addSolvent` has just made. The box of
  lysozyme with 1 nm of padding is then 9 % too large, and for larger boxes the difference is smaller. The
  formula describes water that is missing, and not water whose density is too low. In such a box the acids
  follow the formula and the bases do not. Let the box relax with a barostat first.
- A simulation without a lattice sum, with a water model that Protonica does not know, or with reference
  energies of your own that do not record their [water density](calibration.md).

A volume that is slightly too large is not noticed. For a mean volume the limit is 2 %, which corresponds to up
to 0.3 pH units. The volume at one moment fluctuates, so its limit is higher. It is 2.3 % in the box of a
protein and 4.5 % in the box of a compound, which is 2.4 nm wide.

The offset cancels in the difference between the pKa values of two sites in one box. It also cancels for one
site in two boxes with the same composition, for example with a mutant or with another salt concentration.

The formula comes from Rocklin, Mobley, Dill and Hünenberger ([*J. Chem. Phys.* 2013, **139**,
184103](https://doi.org/10.1063/1.4826261)), who call it the correction for discrete solvent. Huang, Chen,
Wallace and Shen ([*J. Chem. Theory Comput.* 2016, **12**,
5411](https://pmc.ncbi.nlm.nih.gov/articles/PMC5713900)) apply it to constant-pH simulations in explicit water.
With 1 nm of padding, it lowers the pKa values of the acids of lysozyme by 0.9 and that of its histidine by 0.8.

### How accurate the correction is

The formula is only the leading term. It leaves out the charges of the protein, the orientation of the water at
its surface, and the size of the box. To see how much this is, we placed lysozyme into truncated octahedra with
0.8 to 3.5 nm of padding and held it in its shape.

**An acid and a base move together.** In amber10 and TIP3P, we calculated the free energy of the deprotonation
of an acid (Asp 101) and of a base (His 15) with 1.0 and with 2.5 nm of padding. In the smaller box, both are
5.4 kJ/mol higher, which corresponds to 0.94 pKa units. The formula gives 4.0 kJ/mol. After the correction, the
two boxes therefore still differ by 0.24 units.

**The size of the offset.** The offset can also be measured in the frames of a run. It is the mean potential of
the water far from the protein, which would be zero in a box that contains only water. The
[figure above](box-offset-figure) compares it with the formula. The boxes of the calibration have a small offset
of their own. It was not measured but calculated with the formula, and it is subtracted from all values.

The measured offset is nearly the same in both water models. With 1 nm of padding, it is 1.39 pKa units in TIP3P
and 1.42 in OPC, and the formula gives 1.14 and 1.54. After the correction, the pKa values of lysozyme are
therefore still too high by 0.25 units in TIP3P. In OPC they are too low by 0.12 units, which is not more than
the uncertainty of the small boxes. The free energies above suggest that the error in TIP3P is somewhat larger,
because the measured potential explains only 0.10 of the 0.24 units between the two boxes.

A larger box reduces all of these errors. We have tested only one protein, so the correction does not include
them.

**Small compounds.** The effect of the size was also measured for two model compounds, between boxes of 2.3 nm,
as in the calibration, and boxes of 6 nm. In the larger box, the reference energy of cysteine is 1.6 kJ/mol
higher than the formula predicts, and that of lysine is 0.6 kJ/mol lower. This corresponds to 0.3 and 0.1 pKa
units.

The errors that the analysis prints for the pKa values do not include any of these effects.

## A co-ion

Chen and Roux ([*J. Chem. Theory Comput.* 2015, **11**, 3919](https://doi.org/10.1021/acs.jctc.5b00261)) keep
the box neutral. Whenever a proton is added or removed, a water molecule far from the protein becomes an ion, or
an ion becomes water. The result then has no offset, because the potential acts on the ion as it does on the
site. This also works for a membrane.

The method has two disadvantages. Its switches have to be longer, because their work varies more, and it needs
its own reference energies. Protonica does not have this method yet, but it is planned as an option.

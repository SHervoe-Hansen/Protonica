# Constant pH with ff19SB

The constant-pH force field that Protonica ships changes only the charges of a residue between its
protonation states, the convention of Amber's constant-pH module. Amber ff19SB, as shipped with
OpenMM, defines each protonation form as its own template (ASP and ASH, GLU and GLH, HID, HIE and
HIP, LYS and LYN, CYS and CYM), and the two forms of a residue differ in more than their charges:
the atoms whose type changes have different Lennard-Jones parameters, the bonded terms among them
have different parameters, and the residue's CMAP map is a different one. {mod}`protonica.ff19sb`
derives every protonation state of a titratable residue from the ff19SB templates and makes all of
those terms switch with the state, so that each state of the simulation is exactly the ff19SB
residue of that form.

## How the states are built

A residue's states are read off the force field itself: for each template the module builds the
capped tripeptide ACE-X-NME from the template definitions, lets OpenMM assign the parameters, and
collects every term that involves the residue (`extract_template_parameters`). The topology of the
simulation carries the template with every proton (ASH, GLH, HIP, LYS, CYS); a proton that a state's
template lacks stays in place as a dummy with zero charge and zero epsilon, keeping the bonded terms
of the protonated template, so that its contribution is the same constant in every state. The
carboxylates therefore have a single protonated state, the one of the ff19SB template, rather than
the four placements of the shipped constant-pH residues.

The charges, sigma and epsilon of every state are carried by the per-state atom parameters that
{class}`~protonica.offsets.ProtonationLambdas` turns into parameter offsets of the `NonbondedForce`,
particles and 1-4 exceptions alike, as for the shipped force field. The bonds, angles and torsions
whose parameters differ between states are moved into one `CustomBondForce`, `CustomAngleForce` and
`CustomTorsionForce` per site, and the CMAP term into a `CustomCompoundBondForce` that blends the
per-state maps as periodic tabulated functions; their parameters are the state weights' linear
blend of the per-state values, and the weights are the same `protonica_lambda_<site>_<state>`
globals that drive the nonbonded offsets. Two titratable residues next to each other in the chain
share ten scaled 1-4 pairs across the peptide bond whose charge product depends on both states; the
Coulomb part of those pairs goes into a custom force that reads both sites' globals, and their
Lennard-Jones part, which does not change, stays in the `NonbondedForce`. The NCMC switch therefore
needs no change: it interpolates every global linearly on the device and accumulates the work from
the total energy, custom forces included.

Which terms a residue switches is a property of ff19SB: aspartate changes two bonds, three angles,
six torsions, the Lennard-Jones type of one oxygen and its CMAP map; histidine changes twenty-one
bonded terms and keeps its map; lysine changes nothing but its charges.

## Preparing a system

```python
from openmm import app, unit
from protonica.ff19sb import (load_ff19sb, prepare_topology, build_sites,
                              attach_state_dependent_terms)
from protonica.cphsimulation import CpHSimulation
from protonica.integrator import createCpHMDIntegrator

ff = load_ff19sb("amber14/tip3p.xml")
pdb = app.PDBFile("protein.pdb")

# rename the titratable residues to the template with every proton and add the protons
modeller, titratable = prepare_topology(pdb.topology, pdb.positions, ff)
modeller.addSolvent(ff, model="tip3p", padding=1.2 * unit.nanometer)
system = ff.createSystem(modeller.topology, nonbondedMethod=app.PME,
                         nonbondedCutoff=1.0 * unit.nanometer, constraints=app.HBonds,
                         rigidWater=True)

# the sites with their full per-state parameters, and the state-dependent terms
sites, parameters = build_sites(ff, modeller.topology, titratable)
attach_state_dependent_terms(system, modeller.topology, sites, parameters)

sim = CpHSimulation(modeller.topology, system, createCpHMDIntegrator(), sites,
                    reference_energies=reference_table)
sim.context.setPositions(modeller.positions)
```

`build_ff19sb_titration` does the four steps in one call for a system that needs no solvent. The
residue indices in `titratable` default to every residue of a known kind; pass a list to titrate a
subset. The input must carry residue names the PDB reader knows (ASP, GLU, HIS, LYS, CYS and their
protonation forms), because the reader builds the peptide bonds from the names: a file written with
the constant-pH names AS4, GL4 or CYX is refused with an error that says which residues are not
bonded, and is prepared after renaming them to ASP, GLU and CYS. The sites are named by Protonica's residue names (`AS4`, `GL4`, `HIP`, `LYS`, `CYS`), so
the reference p$K_\mathrm{a}$ table and the pre-screen apply as usual.

## What is not covered

- **Reference free energies.** None are calibrated for this parameter set, so `reference_energies`
  has to be passed explicitly; the calibration machinery of {mod}`protonica.calibration` is built
  around the shipped force field and has not been extended.
- **Tyrosine**, for which ff19SB ships no deprotonated template, **titratable residues at a chain
  terminus**, whose terminal templates carry no CMAP term, and **cysteines in a disulfide bridge**:
  all three are skipped with a warning by the default selection and refused with an error when
  asked for explicitly.
- **The hybrid engine**, which decides its moves on the solute's nonbonded energy alone and would
  ignore the bonded and CMAP changes; it refuses these states with an error.
- **The long-range dispersion correction** under PME is computed once by OpenMM from the
  parameters of each site's initial state (the base parameters plus the offsets at the globals'
  default values) and is not updated along a switch. At the deprotonated vertex of an aspartate
  the energy is 0.07 kJ/mol too low at a 0.8 nm cutoff, 0.05 at 0.9 nm and 0.02 at 1.2 nm (the
  protonated form's hydroxyl oxygen carries the larger dispersion coefficient), set by the water
  density and the cutoff rather than the box size: far below the thermal energy, and absorbed by a
  calibration run at the same cutoff, but not zero.

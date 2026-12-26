# The hybrid explicit/implicit-solvent engine

```{warning}
The hybrid engine is a legacy engine: it is kept working, and it is imported from `protonica.hybrid`, not with
`from protonica import *`.
Reference energies are shipped for its default settings (OBC1, `saltcon` 0.1 M, amber10/TIP3P) only.
```

Protonica titrates by nonequilibrium candidate Monte Carlo (NCMC) by default: the charges are switched
gradually while all atoms relax, and the move is accepted on the work that switch does. The hybrid
engine is the alternative Amber uses for explicit-solvent constant-pH MD (Swails, York and Roitberg,
*J. Chem. Theory Comput.* 2014, **10**, 1341). Structural sampling stays in explicit solvent, but each
protonation move is decided in a Generalized Born (GB) model of the solute alone:

1. the waters and monatomic ions are stripped, and the energy change of the proposed charge swap is
   evaluated for the solute in GB;
2. the move is accepted or rejected instantaneously on that energy, with the usual pH and reference terms
   (see the {doc}`acceptance criterion <../theory/acceptance-criterion>`). GB solvent responds to a new
   charge distribution at once, so no switching protocol is needed;
3. only an accepted move touches the explicit system: the charges switch, and the solvent relaxes for a
   short stretch of dynamics with the solute held fixed, so the waters reorganize before structural
   sampling resumes. The work of that relaxation is not part of the acceptance.

An attempt therefore costs two GB energy evaluations of the solute, against the tens of picoseconds of
dynamics of an NCMC switch, and a rejected attempt costs nothing more.

## Selecting it

Pass a {class}`~protonica.hybrid.HybridGBEngine` as the simulation's `engine`:

```python
from protonica.hybrid import HybridGBEngine

engine = HybridGBEngine(gbModel="OBC1",               # Amber igb=2
                        saltConcentration=0.1*molar,  # Amber saltcon
                        relaxationSteps=200)          # Amber ntrelax
simulation = CpHSimulation(topology, system, integrator, sites,
                           titrationInterval=250, engine=engine)
```

These are the defaults, so `HybridGBEngine()` is the same. (Amber also changes two neighbors at once, in a quarter of its
attempts. The nearest thing here is a proton that one passes to the other, which is asked for with
`moveSet=MoveSet(pairProbability=0.25)`.) A sweep costs little, so there can be many. To run the
script of the {doc}`../quickstart` with this engine, add the import and change the lines that set the pace:

```python
simulation = CpHSimulation(..., titrationInterval=250,  # a sweep every 0.5 ps
                           engine=HybridGBEngine())
...
simulation.run(250_000)                                 # 1000 sweeps, not recorded
simulation.reporters.append(ProtonationReporter("states.pro", 250))
simulation.run(5_000_000)                               # 10 ns of dynamics, 20 000 sweeps
```

On a GPU this takes about twenty minutes. The protonated fraction should come out within a few percent of 0.5,
with roughly a third to a half of the attempts accepted. For a protein, `examples/protein_ph_remd/` is a complete
script: lysozyme by {doc}`pH replica exchange <replica-exchange>`.

Everything else is unchanged: the same move set, the same reporter for the protonation states, the
same `step()`, `titrate()` and `run()`, and the same acceptance-rate diagnostics. The hybrid engine takes the place of the NCMC engine, so the settings of a switch (its
two step counts, its driver) have no counterpart here, and neither has `rejectionVelocities`, since a
rejected hybrid move leaves positions and velocities untouched.

| Option | Default | Amber | Meaning |
| --- | --- | --- | --- |
| `gbModel` | `"OBC1"` | `igb=2` | GB model: `"HCT"` (igb=1), `"OBC1"` (igb=2), `"OBC2"` (igb=5), `"GBn"` (igb=7), `"GBn2"` (igb=8). |
| `saltConcentration` | `0.1` mol/L | `saltcon` | Debye screening in the GB evaluation only. The default matches the reference pKa's and the shipped reference energies; the shipped table is refused for another salt. |
| `carboxylateRadius` | `0.13` nm | `cpinutil.py -op` | GB radius of the AS4/GL4 carboxylate oxygens; `None` keeps the standard 1.5 Å. |
| `soluteDielectric` | `1.0` | `intdiel` | Interior dielectric. |
| `solventDielectric` | `78.5` | `extdiel` | Solvent dielectric. |
| `relaxationSteps` | `200` | `ntrelax` | Steps of solvent relaxation after an accepted move; `0` switches without relaxing. |
| `relaxationThermostat` | `True` | | Relax under the MD integrator's Langevin thermostat; `False` for velocity Verlet. |
| `freeze` | `"solute"` | | What stays fixed while the solvent relaxes: `"solute"`, `"titratable"` or `None`. `None` needs a move set that pairs no sites, as the default one. |
| `platform` | the simulation's | | Platform of the GB Context (see below). |

The GB model has no cutoff and no surface-area term (it depends on the radii alone, so it cancels from
every protonation energy). The radii are each model's standard set, assigned from the topology: mbondi2
for OBC1/OBC2, as Amber's constant-pH setup uses, mbondi3 for GBn2. The constant-pH residues need no
table of their own; their dummy protons are hydrogens bonded to their heavy atom like any other. One
exception follows Amber: for explicit-solvent constant pH, `cpinutil.py -op` rewrites the topology with
the carboxylate oxygens of AS4 and GL4 at 1.3 Å instead of mbondi2's 1.5 Å
(`change RADII :AS4,GL4,PRN@OD=,OE=,O1=,O2= 1.3`), because the two dummy protons on each oxygen would
otherwise inflate its effective Born radius (Swails, York and Roitberg 2014). Protonica applies the same
change by default (`carboxylateRadius=0.13`, in nm); it moves the AS4/GL4 reference energies by tens of
kJ/mol and nothing else, and a reference-energy file calibrated with the other radius is refused for a
system that titrates them.
The test suite checks the GB energies against OpenMM's GB energy of the Amber `prmtop` files in
`protonica/tests/amber`, for every protonation state of all six residues.

During the relaxation, the engine's `freeze` selection is what stays fixed (`"solute"` by default:
every non-water atom; `HybridGBEngine(freeze="titratable")` holds the titratable residues alone). As
in Amber, the solvent relaxes under the thermostat: the NCMC propagator is rebuilt
as a Langevin integrator (the LFMiddle discretization of the structural MD, at its temperature and
friction) acting on the mobile atoms only, so the energy released by the new charges is carried off
rather than left in the water. `relaxationThermostat=False` relaxes by constant-energy velocity Verlet
instead. NCMC switches always keep the deterministic velocity Verlet their detailed-balance argument
needs. The relaxation runs as a one-segment switch whose work is discarded, at fixed volume: the
barostat is held off for its duration exactly as during an NCMC switch.

## Where the GB evaluation runs

The GB solute gets its own small OpenMM Context. By default it runs on the simulation's platform, with
the same device and precision, which is where an all-pairs evaluation pays off for a protein. On a CPU
simulation it runs on CPU. Override it with `HybridGBEngine(platform=..., platformProperties=...)`; a GPU named
there computes in mixed precision too, unless the properties name another.
Within a sweep the solute does not move while the moves are evaluated (nor, with the default freeze,
during a relaxation), so each attempt's starting energy is usually reused from the previous attempt and
most attempts cost a single GB evaluation.

The solute is reassembled across the periodic boundary before it is handed to GB: each molecule is
made whole along its bonds, and the other molecules (further chains, a ligand) are put, one after another,
beside the one that their atoms come closest to. This restores a complex, in which each molecule touches
another, as long as there is water between it and its periodic images. Molecules that do not stay together,
such as two proteins that diffuse freely, have no unique non-periodic image and should not be titrated this way.

## What must match the calibration

A run gives quantitative pKa only under the conditions that the reference energies were calibrated in:

| Setting | Value | Another value |
|---|---|---|
| force field, water | `amber10-constph.xml`, TIP3P | is refused, as no table is bundled for it |
| temperature | 298.15 K | is a warning from 2 K on |
| pressure | 1 bar, with a barostat | is not noticed |
| electrostatics | PME, 1.0 nm cutoff | is not noticed |
| GB model | OBC1 (Amber `igb=2`) | is refused, as no table is bundled for it |
| GB salt | 0.1 M (Amber `saltcon`) | is refused |
| dielectric constants | 1 and 78.5 | are refused |
| carboxylate oxygen radius | 1.3 Å (Amber `cpinutil.py`) | is refused where a carboxylate titrates |
| solvent relaxation | 200 steps under the thermostat | is not noticed |

The defaults of `HybridGBEngine()` are these values, so the things to get right yourself are the barostat and the
cutoff. Forgetting the barostat is the classic mistake: the box then keeps the density that `addSolvent` packs it
to, several percent below that of water at 1 bar.

## Reference energies

The hybrid engine's reference energies are GB charging free energies, a different quantity from the
explicit NCMC calibration, so they are never borrowed from it. A simulation finds them as it finds
those of the NCMC engine (see {doc}`titration-settings`), under the engine's own model,
`engine.referenceModel`: `protonica/data/reference_energies/<force field>_<water>/hybrid_<gbModel>.json`,
for example `amber10_tip3p/hybrid_obc1.json`, which is shipped for OBC1 at 0.1 M GB salt, 298.15 K,
calibrated by the procedure below with 44 h of sampling per compound (95 % confidence intervals of
0.03 pKa or better). The file records the GB salt, the dielectric constants and the carboxylate radius
it was calibrated with, and a run with another salt or another dielectric constant, or with another
radius while titrating AS4/GL4, is refused rather than given a mismatched reference. It is calibrated at the default 1.3 Å carboxylate radius, and validated by
titrating each model compound at its half-point for 2 M sweeps: every protonated fraction lies within
0.013 of 50 % (0.02 pKa). Any other GB model has no file, and
constructing a hybrid simulation with it raises a `ValueError` that says so; calibrate one, or pass a
table as `referenceEnergies`, which is used as it is (a table that records another GB salt, dielectric
constant or radius than the engine's is a `UserWarning` then, not an error):

```python
from protonica import ReferenceEnergies

simulation = CpHSimulation(..., engine=HybridGBEngine(),
                           referenceEnergies=ReferenceEnergies({"AS4": -120.0}))
```

The calibration is the same two steps as for NCMC (see {doc}`calibration`), and the same functions carry
it out. {func}`~protonica.calibration.calibrateSite` recognizes a hybrid simulation and estimates each
channel by {func}`~protonica.calibration.hybridChargingFreeEnergy`: the model compound is simulated in
explicit solvent in each end state, the GB energy of switching to the other end state is recorded at
every sample, and the two sets are combined by the Bennett acceptance ratio. No lambda windows are
needed, because the perturbation is a charge swap in continuum solvent. Degenerate microstates are
combined as for NCMC (the degeneracy-free log-mean-exp convention). Titrating at
$\text{pH} = \text{p}K_\text{a}$ then validates the estimate on the chain that actually runs, as for NCMC. The
estimate itself:

```python
from protonica.calibration import (CalibrationProtocol, buildSolvatedModelCompound,
                                   calibrateSite)
from protonica import ReferenceEnergies

simulation = buildSolvatedModelCompound(
    pdb, forcefield, extraForcefieldFiles=["tip3p.xml"],
    pressure=1.0*bar, equilibrationSteps=50_000,
    engine=HybridGBEngine(), platform=platform,
    # blank: the table under calibration is the one being filled
    referenceEnergies=ReferenceEnergies())
protocol = CalibrationProtocol(equilibrationSteps=25_000, productionSteps=1_000_000,
                               sampleInterval=500, numBootstrap=200)
estimates = calibrateSite(simulation, protocol)
```

`buildSolvatedModelCompound(..., engine=HybridGBEngine())` finds the shipped hybrid reference table
unless `referenceEnergies=` is given; to calibrate, pass an empty one, as the top-level
{func}`~protonica.calibration.calibrateReferenceEnergies` does. With
`solvation={"engine": HybridGBEngine()}` that function returns the table of this engine, labelled with
its `referenceModel`; the ionic strength it records is the GB salt, and its `gb` record holds the other
settings of the engine, among them the dielectric constants and the carboxylate radius that a simulation
compares.

## What it is and is not

The hybrid engine is a model of the explicit-solvent semi-grand ensemble rather than an exact sampler of
it, in the same way as Amber's. The protonation energetics come from GB while the conformations come
from explicit solvent, and the relaxation after an acceptance lies outside the acceptance test. The
reference calibration absorbs most of the first point for a model compound. What remains is the error of
GB itself relative to explicit water for the environment of each site in the protein. It is largest for
buried sites, salt bridges and sites near explicit ions, which are exactly where the NCMC engine, being
exact, is worth its cost. The two engines share everything but the move, so the same system can be
titrated both ways and compared site by site.

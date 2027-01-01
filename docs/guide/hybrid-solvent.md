# The hybrid explicit/implicit-solvent engine

```{warning}
The hybrid engine is a legacy engine. It is kept in working order, but you have to import it from
`protonica.hybrid`, because `from protonica import *` does not include it. Reference energies are bundled only
for its default settings (OBC1, `saltcon` 0.1 M, amber10/TIP3P).
```

By default, Protonica titrates with nonequilibrium candidate Monte Carlo (NCMC). The charges are switched
gradually while all atoms relax, and the work of this switch decides whether the move is accepted. The hybrid
engine is an alternative. Amber uses this method for constant-pH MD in explicit solvent (Swails, York and
Roitberg, *J. Chem. Theory Comput.* 2014, **10**, 1341). The structures are still sampled in explicit solvent,
but each protonation move is decided in a Generalized Born (GB) model of the solute alone:

1. The waters and the monatomic ions are removed. The energy change of the proposed swap of charges is
   calculated for the solute in GB.
2. The move is accepted or rejected at once with this energy and the usual pH and reference terms (see the
   {doc}`acceptance criterion <../theory/acceptance-criterion>`). GB solvent responds to a new charge
   distribution immediately, so no gradual switch is needed.
3. Only an accepted move changes the explicit system. The charges are switched, and the solvent relaxes in a
   short stretch of dynamics with the solute held fixed. In this way, the waters can reorganize before the
   sampling of the structures continues. The work of this relaxation is not part of the acceptance.

An attempt therefore costs two GB energy evaluations of the solute, while an NCMC switch costs tens of
picoseconds of dynamics. A rejected attempt has no further cost.

## Selecting the engine

Pass a {class}`~protonica.hybrid.HybridGBEngine` to the simulation as its `engine`:

```python
from protonica.hybrid import HybridGBEngine

engine = HybridGBEngine(gbModel="OBC1",               # Amber igb=2
                        saltConcentration=0.1*molar,  # Amber saltcon
                        relaxationSteps=200)          # Amber ntrelax
simulation = CpHSimulation(topology, system, integrator, sites,
                           titrationInterval=250, engine=engine)
```

These are the defaults, so `HybridGBEngine()` is the same engine. In a quarter of its attempts, Amber also
changes two neighbors at once. The closest equivalent here is a proton transfer from one neighbor to the other,
which you enable with `moveSet=MoveSet(pairProbability=0.25)`.

A sweep costs little, so you can make many of them. To run the script of the {doc}`../quickstart` with this
engine, add the import and change the lines that set the intervals:

```python
simulation = CpHSimulation(..., titrationInterval=250,  # a sweep every 0.5 ps
                           engine=HybridGBEngine())
...
simulation.run(250_000)                                 # 1000 sweeps, not recorded
simulation.reporters.append(ProtonationReporter("states.pro", 250))
simulation.run(5_000_000)                               # 10 ns of dynamics, 20,000 sweeps
```

On a GPU this takes about twenty minutes. The protonated fraction should be within a few percent of 0.5, and
about a third to a half of the attempts should be accepted.

For a protein, you can use the script in `examples/protein_ph_remd/`, which titrates lysozyme with
{doc}`pH replica exchange <replica-exchange>`. It is written for the NCMC engine, so change five things:

- Add `from protonica.hybrid import HybridGBEngine` to the imports.
- Create the simulation with `engine=HybridGBEngine(), moveSet=MoveSet(pairProbability=0.25)`. In a quarter of
  the sweeps, two neighboring sites then try to pass a proton to each other. This is the closest equivalent to
  the moves of two sites in Amber.
- Set `titrationInterval` to 250 steps and `frameInterval` to 50,000 steps.
- Set `equilibrationTime` to about 100 ns, because this engine makes long runs affordable.
- Begin the ladder at a lower pH. With this engine, the pKa values have no
  {ref}`offset from the box <protein-box-offset>`, so the lowest pH has to be lower to reach the most acidic
  sites.

Such a run followed the setup of Swails, York and Roitberg (*J. Chem. Theory Comput.* 2014, **10**, 1341), with
twelve pH values from −3 to 8, 116 ns of equilibration and 150 ns of exchange. Its pKa values have an RMSE of
1.1 compared with experiment. The authors obtained 0.9 with Amber. The largest errors are the same in both. Asp
52 and Asp 119 are too acidic and His 15 is too basic, so these errors come from the force field and the GB
model.

Everything else stays the same. You use the same move set, the same reporter for the protonation states, the
same methods `step()`, `titrate()` and `run()`, and the same statistics of the acceptance. The hybrid engine
replaces the NCMC engine, so it has no settings for a switch (the two step counts and the driver). It also has
no `rejectionVelocities`, because a rejected hybrid move does not change the positions or the velocities.

| Option | Default | Amber | Meaning |
| --- | --- | --- | --- |
| `gbModel` | `"OBC1"` | `igb=2` | The GB model. It can be `"HCT"` (igb=1), `"OBC1"` (igb=2), `"OBC2"` (igb=5), `"GBn"` (igb=7) or `"GBn2"` (igb=8). |
| `saltConcentration` | `0.1` mol/L | `saltcon` | The salt for the Debye screening in the GB evaluation only. The default matches the reference pKa values and the bundled reference energies. The bundled table is refused for another salt. |
| `carboxylateRadius` | `0.13` nm | `cpinutil.py -op` | The GB radius of the carboxylate oxygens of AS4 and GL4. `None` keeps the standard 1.5 Å. |
| `soluteDielectric` | `1.0` | `intdiel` | The dielectric constant of the interior. |
| `solventDielectric` | `78.5` | `extdiel` | The dielectric constant of the solvent. |
| `relaxationSteps` | `200` | `ntrelax` | The steps in which the solvent relaxes after an accepted move. With `0` the charges are switched without a relaxation. |
| `relaxationThermostat` | `True` | | Relax with the Langevin thermostat of the MD integrator. `False` uses velocity Verlet. |
| `freeze` | `"solute"` | | The selection of atoms that stays fixed while the solvent relaxes. It can be `"solute"`, `"titratable"` or `None`. `None` needs a move set that pairs no sites, like the default one. |
| `platform` | that of the simulation | | The platform of the GB Context (see below). |

The GB model has no cutoff and no surface-area term. This term depends only on the radii, so it would cancel
from every protonation energy. The radii are the standard set of each model and are assigned from the topology.
They are mbondi2 for OBC1 and OBC2, as in the constant-pH setup of Amber, and mbondi3 for GBn2. The constant-pH
residues need no table of their own, because their dummy protons are bonded to a heavy atom like any other
hydrogen.

There is one exception, which follows Amber. For constant pH in explicit solvent, `cpinutil.py -op` changes the
topology (`change RADII :AS4,GL4,PRN@OD=,OE=,O1=,O2= 1.3`). The carboxylate oxygens of AS4 and GL4 then have a
radius of 1.3 Å instead of the 1.5 Å of mbondi2. Otherwise the two dummy protons on each oxygen would increase
its effective Born radius (Swails, York and Roitberg 2014). Protonica makes the same change by default
(`carboxylateRadius=0.13`, in nm). It shifts the reference energies of AS4 and GL4 by tens of kJ/mol and affects
nothing else. If a system titrates these residues, a file of reference energies that was calibrated with the
other radius is refused.

The test suite compares the GB energies with those of OpenMM for the Amber `prmtop` files in
`protonica/tests/amber`. It does this for every protonation state of all six residues.

During the relaxation, the `freeze` selection of the engine stays fixed. By default this is `"solute"`, which
means every atom that is not water. `HybridGBEngine(freeze="titratable")` holds only the titratable residues
fixed.

As in Amber, the solvent relaxes under a thermostat. For this, the NCMC propagator is rebuilt as a Langevin
integrator that acts only on the mobile atoms. It has the LFMiddle discretization, the temperature and the
friction of the structural MD. The energy that the new charges release is therefore removed and does not stay in
the water. With `relaxationThermostat=False`, the solvent relaxes with velocity Verlet at constant energy
instead. NCMC switches always keep the deterministic velocity Verlet, because their detailed balance depends on
it.

The relaxation is carried out as a switch with one segment, whose work is discarded. It runs at fixed volume,
because the barostat is inactive during this time, exactly as during an NCMC switch.

## Where the GB evaluation runs

The GB solute has its own small OpenMM Context. By default it runs on the platform of the simulation, with the
same device and precision. For a protein this is an advantage on a GPU, because the evaluation includes all
pairs of atoms. If the simulation runs on the CPU, the GB evaluation runs there too. You can choose another
platform with `HybridGBEngine(platform=..., platformProperties=...)`. A GPU that you name there also computes in
mixed precision, unless the properties name another one.

The solute does not move while the moves of a sweep are evaluated. With the default `freeze`, it also does not
move during a relaxation. The energy at the start of an attempt is therefore usually known from the previous
attempt, and most attempts cost only one GB evaluation.

Before the solute is passed to GB, it is reassembled across the periodic boundary. Each molecule is made whole
along its bonds. The other molecules (further chains, a ligand) are then placed one after another next to the
molecule to which their atoms come closest. This restores a complex in which each molecule touches another one,
as long as there is water between the complex and its periodic images. Some molecules do not stay together, for
example two proteins that diffuse freely. They have no unique non-periodic image, so you should not titrate them
with this engine.

## What must match the calibration

A run gives quantitative pKa values only under the conditions at which the reference energies were calibrated:

| Setting | Value | If you use another value |
|---|---|---|
| force field, water | `amber10-constph.xml`, TIP3P | It is refused, because no table is bundled for it. |
| temperature | 298.15 K | There is a warning if the difference is more than 2 K. |
| pressure | 1 bar, with a barostat | It is not noticed. |
| electrostatics | PME, 1.0 nm cutoff | It is not noticed. |
| GB model | OBC1 (Amber `igb=2`) | It is refused, because no table is bundled for it. |
| GB salt | 0.1 M (Amber `saltcon`) | It is refused. |
| dielectric constants | 1 and 78.5 | They are refused. |
| carboxylate oxygen radius | 1.3 Å (Amber `cpinutil.py`) | It is refused if a carboxylate titrates. |
| solvent relaxation | 200 steps under the thermostat | It is not noticed. |

The defaults of `HybridGBEngine()` have these values, so you only have to set the barostat and the cutoff
correctly. A common mistake is to forget the barostat. The box then keeps the density with which `addSolvent`
packed it, which is several percent below that of water at 1 bar.

## Reference energies

The reference energies of the hybrid engine are GB charging free energies. This is a different quantity from the
result of the explicit NCMC calibration, so the values of one engine are never used for the other. A simulation
finds its table as it does with the NCMC engine (see {doc}`titration-settings`), under the model of the engine,
`engine.referenceModel`. The path is
`protonica/data/reference_energies/<force field>_<water>/hybrid_<gbModel>.json`.

One such table is bundled, `amber10_tip3p/hybrid_obc1.json`. It is for OBC1 at 0.1 M GB salt and 298.15 K, with
the default carboxylate radius of 1.3 Å. It was calibrated with the procedure below and 44 h of sampling per
compound, and its 95 % confidence intervals are 0.03 pKa units or better. For the validation, each model
compound was titrated at its half-point for 2 million sweeps. Every protonated fraction lies within 0.013 of 0.5
(0.02 pKa units).

The file records the GB salt, the dielectric constants and the carboxylate radius of its calibration. A run with
another salt or another dielectric constant is refused, because these reference energies would be wrong for it.
The same is true for another radius if AS4 or GL4 titrates.

There is no file for any other GB model. If you create a hybrid simulation with such a model, a `ValueError`
says so. You then have to calibrate the model or pass a table as `referenceEnergies`. This table is used as it
is. If it records a different GB salt, dielectric constant or radius than the engine has, you get a
`UserWarning` and not an error:

```python
from protonica import ReferenceEnergies

simulation = CpHSimulation(..., engine=HybridGBEngine(),
                           referenceEnergies=ReferenceEnergies({"AS4": -120.0}))
```

The calibration has the same two steps as for NCMC (see {doc}`calibration`), and it uses the same functions.
{func}`~protonica.calibration.calibrateSite` recognizes a hybrid simulation and estimates each channel with
{func}`~protonica.calibration.hybridChargingFreeEnergy`. The model compound is simulated in explicit solvent in
each end state. For every sample, the GB energy of switching to the other end state is recorded. The two sets
are then combined with the Bennett acceptance ratio. No lambda windows are needed, because the perturbation is a
swap of charges in a continuum solvent. Degenerate microstates are combined as for NCMC, with the log-mean-exp
convention that contains no degeneracy.

As for NCMC, the estimate is then validated with a titration at $\text{pH} = \text{p}K_\text{a}$, which uses the
same moves as a real run. The following script makes the estimate:

```python
from protonica.calibration import (CalibrationProtocol, buildSolvatedModelCompound,
                                   calibrateSite)
from protonica import ReferenceEnergies

simulation = buildSolvatedModelCompound(
    pdb, forcefield, extraForcefieldFiles=["tip3p.xml"],
    pressure=1.0*bar, equilibrationSteps=50_000,
    engine=HybridGBEngine(), platform=platform,
    # an empty table, because the values are only being calibrated
    referenceEnergies=ReferenceEnergies())
protocol = CalibrationProtocol(equilibrationSteps=25_000, productionSteps=1_000_000,
                               sampleInterval=500, numBootstrap=200)
estimates = calibrateSite(simulation, protocol)
```

`buildSolvatedModelCompound(..., engine=HybridGBEngine())` uses the bundled hybrid table unless you pass
`referenceEnergies=`. For a calibration, pass an empty table, as the function
{func}`~protonica.calibration.calibrateReferenceEnergies` does by itself. If you call this function with
`solvation={"engine": HybridGBEngine()}`, it returns a table for this engine, labeled with its `referenceModel`.
The ionic strength in this table is the GB salt. Its `gb` record contains the other settings of the engine,
including the dielectric constants and the carboxylate radius that a simulation compares.

## Limits of the engine

The hybrid engine is a model of the semi-grand ensemble in explicit solvent and not an exact sampler of it. The
same is true for the method in Amber. The protonation energies come from GB, while the conformations come from
explicit solvent. In addition, the relaxation after an accepted move is not part of the acceptance test.

For a model compound, the calibration of the reference energies compensates for most of the first point. What
remains in a protein is the error of GB itself, compared with explicit water, for the environment of each site.
This error is largest for buried sites, for salt bridges and for sites near explicit ions. For these sites the
NCMC engine is worth its cost, because it is exact.

The two engines share everything except the move. You can therefore titrate the same system with both of them
and compare the results site by site.

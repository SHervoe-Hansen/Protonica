# Quickstart

A minimal constant-pH run on a capped model compound (aspartate). The same recipe scales to a
full protein (see {doc}`guide/running-cphmd`). The inputs shipped with Protonica are located
through `DATA_DIR`, so the snippet runs from any working directory.

```python
from openmm import app, unit as u
from protonica import DATA_DIR, CpHForceField, ProtonationReporter
from protonica.calibration import buildSolvatedModelCompound

# 1. A constant-pH force field: amber10 plus the carboxyl dummy-proton definitions.
ff = CpHForceField(str(DATA_DIR / "amber10-constph.xml"))

# 2. Build a solvated, energy-minimized titratable system (capped ACE-ASP-NME here).
#    The call finds the titratable sites, adds the titratable protons, solvates in a
#    PME water box, relaxes its density at 1 bar (the shipped reference energies were
#    calibrated at 1 bar), and returns a ready-to-run CpHSimulation.
sim = buildSolvatedModelCompound(
    app.PDBFile(str(DATA_DIR / "pdbs" / "ACE-ASP-NME.pdb")), ff,
    extraForcefieldFiles=["tip3p.xml"],
    padding=1.2 * u.nanometer,
    temperature=298.15 * u.kelvin,
    pressure=1.0 * u.bar, equilibrationSteps=50_000,
)

# 3. Set the solution pH and run. run(n) is n steps of MD with one titration sweep (every
#    site attempts to change state once) each time the step count reaches a multiple of
#    titrationInterval. The protonation states are recorded by a reporter, as a trajectory is.
sim.pH = 4.0
sim.titrationInterval = 1000                             # a sweep every 2 ps of MD
sim.reporters.append(ProtonationReporter("asp_states.pro", 1000, systemName="ACE-ASP-NME"))
sim.run(500_000)                                         # 1 ns of MD, 500 sweeps

print(sim.getTitrationStatistics())                      # how many of the moves were accepted
print(sim.getProtonationStates(asNames=True))            # ["ASH"] or ["ASP"]
```

On a GPU, pass `platform=Platform.getPlatformByName("CUDA"), platformProperties={"Precision": "mixed"}` as
well (`from openmm import Platform`): what OpenMM takes there by itself is single precision, which biases the
titration moves, and the simulation warns of it (see {ref}`running-cphmd <platform-and-precision>`).

The classes a script is written with are imported from `protonica` itself, by name as here or all at
once (`from protonica import *`, as `from openmm.app import *`); {doc}`api/protonica` lists them. A helper
such as `buildSolvatedModelCompound` is imported from its module.

Read the sampled protonation states back from the crash-safe log. At pH 4.0, the model-compound pKa
of aspartate, the protonated fraction should come out near one half:

```python
from protonica import TitrationCurves

point = TitrationCurves.fromLogs("asp_states.pro").sites[0].points[0]
print(f"protonated fraction at pH {point.pH:g}: {point.fraction:.2f} +/- {point.sem:.2f}")
```

Runs at several pH values (or a pH replica-exchange run) give titration curves and fitted pKa the same
way; see {doc}`guide/running-cphmd`.

```{important}
The protonation free energies $\Delta G_\text{ref}$ ship calibrated for the amber10/TIP3P
combination used here, so this run is quantitative as written. For a different force field or
water model, calibrate $\Delta G_\text{ref}$ for that combination first
(see {doc}`guide/calibration`).
```

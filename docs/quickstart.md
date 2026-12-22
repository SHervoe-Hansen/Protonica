# Quickstart

A minimal constant-pH run on a capped model compound (aspartate). The same recipe scales to a
full protein (see {doc}`guide/running-cphmd`). The inputs shipped with Protonica are located
through `DATA_DIR`, so the snippet runs from any working directory.

```python
from openmm import app, unit as u
from protonica import DATA_DIR
from protonica.cphforcefield import CpHForceField
from protonica.calibration import buildSolvatedModelCompound

# 1. A constant-pH force field: amber10 plus the carboxyl dummy-proton definitions.
ff = CpHForceField(str(DATA_DIR / "amber10-constph.xml"))

# 2. Build a solvated, energy-minimized titratable system (capped ACE-ASP-NME here).
#    The builder finds the titratable sites, adds the titratable protons, solvates in a
#    PME water box, relaxes its density at 1 bar (the shipped reference energies were
#    calibrated at 1 bar), and returns a ready-to-run CpHSimulation.
sim = buildSolvatedModelCompound(
    app.PDBFile(str(DATA_DIR / "pdbs" / "ACE-ASP-NME.pdb")), ff,
    hydrodefXML=str(DATA_DIR / "carboxylprotons.xml"),
    extraForcefieldFiles=["tip3p.xml"],
    padding=1.2 * u.nanometer,
    temperature=298.15 * u.kelvin,
    pressure=1.0 * u.bar, equilibrationSteps=50_000,
)

# 3. Set the solution pH and run: each iteration is `mdStepsPerIteration` steps of MD
#    followed by one NCMC titration sweep (every site attempts to change state once).
sim.setpH(4.0)
sim.openProtonationLog("asp_states.pro", systemName="ACE-ASP-NME", overwrite=True)
sim.runCpHMD(iterations=500, mdStepsPerIteration=1000)   # 500 sweeps · 2 ps MD each
sim.closeProtonationLog()

print(f"acceptance rate: {sim.acceptanceRate:.2f}")
for site in sim.titrationSites:
    print(site.residueName, "current state index:", site.currentState)
```

Read the sampled protonation states back from the crash-safe log. At pH 4.0, the model-compound pKa
of aspartate, the protonated fraction should come out near one half:

```python
from protonica.analysis import TitrationCurves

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

# Quickstart: the hybrid engine

This page gets you from nothing to a titration curve with Protonica's hybrid explicit/implicit-solvent
engine, in three steps: one model compound, a protein at one pH, and a protein over a range of pH. Read
{doc}`installation` first; every code block below runs as written.

## What the hybrid engine does

A constant-pH simulation alternates two things: ordinary molecular dynamics at fixed protonation states,
and *titration sweeps*, in which every titratable residue may gain or lose a proton. Protonica offers two
ways of deciding whether such a change is accepted.

- **NCMC** (the default) changes the charges gradually over tens of picoseconds while the water
  reorganizes around them, and accepts on the work this takes. It is exact, and expensive.
- **The hybrid engine** is the scheme Amber uses for explicit solvent (Swails, York and Roitberg,
  *J. Chem. Theory Comput.* 2014). For each attempted change it removes the water and ions, computes the
  energy change of the protein alone in a continuum solvent model (Generalized Born, GB), and accepts or
  rejects at once. Only when a change is accepted does the explicit system notice: the charges switch,
  and the water is allowed 200 steps to relax around them while the protein is held still.

The hybrid engine costs a few GB energy evaluations per attempt instead of a nonequilibrium switch, so
it is much cheaper, and it reproduces Amber's results. It is also a model rather than an exact sampler,
since the energetics come from GB while the structures come from explicit water. For most protein
titrations that is the right trade; the {doc}`guide/hybrid-solvent` page explains the details.

You switch it on with one argument, `engine=HybridGBEngine()`. Everything else (building the system,
running, the protonation log, the analysis) is the same as for NCMC.

## Step 1: one model compound

Start with aspartate capped as ACE-ASP-NME, at pH 4.0, its model-compound pKa. There it should be
protonated half of the time; this is the quickest check that everything is set up correctly.

```python
from openmm import app, unit as u
from protonica import DATA_DIR
from protonica.cphforcefield import CpHForceField
from protonica.calibration import buildSolvatedModelCompound
from protonica.hybrid import HybridGBEngine
from protonica.reporters import ProtonationReporter
from protonica.analysis import TitrationCurves

sim = buildSolvatedModelCompound(
    app.PDBFile(str(DATA_DIR / "pdbs" / "ACE-ASP-NME.pdb")),
    CpHForceField(str(DATA_DIR / "amber10-constph.xml")),
    hydrodefXML=str(DATA_DIR / "carboxylprotons.xml"),
    extraForcefieldFiles=["tip3p.xml"],
    padding=1.2 * u.nanometer,
    temperature=298.15 * u.kelvin,
    pressure=1.0 * u.bar, equilibrationSteps=50_000,   # relax the box at 1 bar (100 ps)
    engine=HybridGBEngine(),                       # the hybrid engine, Amber's settings
)

sim.pH = 4.0
sim.titrationInterval = 250                         # a titration sweep every 0.5 ps of MD
sim.run(250_000)                                    # equilibrate: 0.5 ns, 1000 sweeps
sim.reporters.append(ProtonationReporter("asp_hybrid.pro", 250, systemName="ACE-ASP-NME"))
sim.run(5_000_000)                                  # production: 10 ns, a record every 0.5 ps

point = TitrationCurves.fromLogs("asp_hybrid.pro").sites[0].points[0]
print(f"acceptance {sim.acceptanceRate:.2f}")
print(f"protonated fraction {point.fraction:.2f} +/- {point.sem:.2f}  ({point.verdict})")
```

`buildSolvatedModelCompound` does the whole build in one call: it adds the titratable protons,
solvates the compound in TIP3P, minimizes, and relaxes the density. `run(n)` is `n` steps of MD with
one titration sweep whenever the step count reaches a multiple of `titrationInterval`; the reporter,
once it is among `sim.reporters`, records the protonation states every 250 steps. On a GPU
this takes about twenty minutes, and the protonated fraction should come out within a few percent of
0.5, with roughly a third to a half of the attempts accepted. If it comes out near 0 or 1, something
is set up differently from the calibration (see [What must match the
calibration](#what-must-match-the-calibration) below).

## Step 2: a protein at one pH

For a protein, the build is spelled out step by step. The example below uses hen egg-white lysozyme
(PDB 3LZT, shipped in `examples/protein_ph_remd/`) and titrates its aspartates, glutamates and
histidine at pH 4.

```python
import openmm as mm
from openmm import app, unit as u
from protonica import DATA_DIR
from protonica.cphforcefield import CpHForceField
from protonica.cphsimulation import CpHSimulation
from protonica.hybrid import HybridGBEngine
from protonica.integrator import createCpHMDIntegrator
from protonica.protonationbuilder import ProtonationBuilder, TITRATABLE_NAME_MAP
from protonica.reporters import ProtonationReporter

temperature = 298.15 * u.kelvin

# 1. The structure, without the crystal waters and ions.
pdb = app.PDBFile("examples/protein_ph_remd/3LZT.pdb")
modeller = app.Modeller(pdb.topology, pdb.positions)
modeller.delete([r for r in modeller.topology.residues() if r.name in ("HOH", "NO3", "ACT")])

# 2. The constant-pH force field, TIP3P water and the matching (Joung-Cheatham) ions.
forcefield = CpHForceField(str(DATA_DIR / "amber10-constph.xml"))
forcefield.loadFile("tip3p.xml")
forcefield.loadFile(str(DATA_DIR / "ions_jc_tip3p.xml"))

# 3. Choose the residues to titrate. The builder renames them to their constant-pH forms
#    (ASP -> AS4, GLU -> GL4, HIS -> HIP) and adds the titratable protons.
builder = ProtonationBuilder(modeller, forcefield,
                             hydrodefXML=str(DATA_DIR / "carboxylprotons.xml"))
wanted = {TITRATABLE_NAME_MAP[name] for name in ("ASP", "GLU", "HIS")}
residues = [index for index, name in builder.findTitratableResidues()
            if TITRATABLE_NAME_MAP.get(name, name) in wanted]
sites = builder.initializeTitrationSites(residues)

# 4. Solvate, and build the System with the settings the reference energies were calibrated at:
#    PME with a 1.0 nm cutoff, and a barostat at 1 bar.
solvated = app.Modeller(builder.getTopology(), builder.getPositions())
solvated.addSolvent(forcefield, model="tip3p", padding=1.0 * u.nanometers,
                    boxShape="octahedron", ionicStrength=0.1 * u.molar, neutralize=True)
system = forcefield.createSystem(solvated.topology, nonbondedMethod=app.PME,
                                 nonbondedCutoff=1.0 * u.nanometers,
                                 constraints=app.HBonds, rigidWater=True)
system.addForce(mm.MonteCarloBarostat(1.0 * u.bar, temperature, 25))

# 5. The constant-pH simulation, with the hybrid engine.
integrator = createCpHMDIntegrator(langevinTemperature=temperature,
                                   langevinFrictionCoefficient=1.0 / u.picoseconds,
                                   langevinStepSize=2.0 * u.femtoseconds)
sim = CpHSimulation(solvated.topology, system, integrator, sites,
                    pH=4.0, titrationInterval=250,  # a titration sweep every 0.5 ps of MD
                    platform=mm.Platform.getPlatformByName("CUDA"),
                    platformProperties={"Precision": "mixed"},
                    engine=HybridGBEngine())
sim.context.setPositions(solvated.positions)

# 6. Minimize, equilibrate, run.
sim.minimizeEnergy()
sim.context.setVelocitiesToTemperature(temperature)
sim.step(500_000)                                   # 1 ns of plain MD first: step() never titrates
sim.run(2_500_000)                                  # 5 ns of constant-pH equilibration
sim.reporters.append(ProtonationReporter("hewl_pH4.pro", 250, systemName="HEWL"))
sim.run(25_000_000)                                 # 50 ns of production
print(f"acceptance {sim.acceptanceRate:.3f}")
```

Two things differ from a model compound. First, you choose which residues titrate; leaving out Lys,
Tyr and Cys, as here, is common when you are interested in the acidic range. Second, the acceptance
rate is much lower, typically a few percent, because at any given pH most sites sit far from their pKa
and correctly refuse to change. That is not a problem; what matters is the number of changes each site
makes (see [Is it converged?](#is-it-converged)).

## Step 3: a titration curve

A pKa needs the protonated fraction at several pH values. There are two ways to get them.

- **One run per pH.** Repeat step 2 at each pH, each as its own job writing its own log. Simple, but
  each run samples only the protein conformations it happens to reach, so the curves of residues that
  interact (such as the Glu 35 / Asp 52 pair in lysozyme) can come out ragged.
- **pH replica exchange.** One coupled run with one replica per pH (one MPI rank and GPU each), whose
  replicas periodically swap their pH, so conformations travel across the whole range. This is what
  Swails et al. did, and what we recommend for proteins. `examples/protein_ph_remd/` is a complete,
  ready-to-run version for lysozyme; see {doc}`guide/replica-exchange`.

Either way, the analysis is one command. It reads all the logs, groups the records by pH, and fits a
titration curve to every residue:

```bash
python -m protonica.analysis "hewl_pH*.pro" --out-prefix hewl
```

It prints the fitted pKa of every site and writes `hewl_titration.csv` (the fraction per site and pH),
`hewl_pka.json`, and, if matplotlib is installed, `hewl_titration_curves.png`. The same is available in
Python as {class}`~protonica.analysis.TitrationCurves`.

## What must match the calibration

The hybrid engine's reference energies ($\Delta G_\text{ref}$, the per-residue constants that make each
model compound titrate at its experimental pKa) were calibrated under specific conditions. A production
run gives quantitative pKa only under the same ones:

| setting | value | checked automatically? |
|---|---|---|
| force field / water | `amber10-constph.xml` + TIP3P | no |
| temperature | 298.15 K | no |
| pressure | 1 bar, barostat on | no |
| electrostatics | PME, 1.0 nm cutoff | no |
| GB model | OBC1 (Amber `igb=2`) | yes: another model has no reference file |
| GB salt | 0.1 M (Amber `saltcon`) | yes: a mismatch is refused |
| carboxylate oxygen radius | 1.3 Å (Amber `cpinutil.py`) | yes: a mismatch is refused |
| solvent relaxation | 200 steps under the thermostat | no |

The `HybridGBEngine()` defaults are these values, so in practice the things to get right yourself are
the temperature, the barostat and the cutoff. Forgetting the barostat is the classic mistake: the box
then stays at the density `addSolvent` packed it to, which is several percent too low and shifts
carboxylate pKa by a few tenths.

## Is it converged?

Three things to look at, in this order.

1. **Transitions.** Every site needs many protonation changes at the pH values near its pKa.
   The CSV and {class}`~protonica.analysis.TitrationCurves` report them per site and pH, with a
   verdict: `UNDER-SAMPLED` (fewer than 30 transitions), `STILL DRIFTING` (the first and second half
   of the run disagree), or `equilibrated within error`. Far from a site's pKa, few transitions are
   expected and harmless.
2. **Smooth curves.** The protonated fraction should fall monotonically with pH. A point out of line
   usually means a slow conformational change; pH replica exchange is the cure.
3. **Independent replicates.** The error bars from a single run measure the noise *within* that run,
   and underestimate the real uncertainty. On lysozyme, two independent 150 ns and 419 ns
   replica-exchange runs differed by 0.3 pKa per site on average, while each run's own error bars
   were five times smaller. For numbers you intend to publish, run at least two independent
   replicates and compare them.

## Common pitfalls

- **Forgetting `engine=HybridGBEngine()`**: the simulation then uses the NCMC engine, which is
  correct but far slower; a run that suddenly takes hours per sweep is the sign.
- **No ion parameters**: `addSolvent` with ions needs `ions_jc_tip3p.xml` loaded, as in step 2.
- **Histidine's half-point**: histidine has two titrating protons, so it is half protonated at its
  macroscopic pKa, 6.40, not at the mean of its two channel pKa (6.5 and 7.1).
- **pH replica exchange needs `mpi4py`**, built against the MPI you launch with (see the top-level
  README).

## Where next

- {doc}`guide/running-cphmd`: the full run loop, the protonation log, and reading results.
- {doc}`guide/hybrid-solvent`: the hybrid engine in detail, its options, and how its reference
  energies were calibrated.
- {doc}`guide/replica-exchange`: pH replica exchange.
- {doc}`guide/protonation-states`: what the state indices in the log mean.

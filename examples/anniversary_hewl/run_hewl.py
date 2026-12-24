"""
run_hewl.py -- constant-pH molecular dynamics of hen egg-white lysozyme (HEWL, PDB 4LYT).

Protonica's 2026 anniversary system, written as a plain top-to-bottom OpenMM-style script so it
also serves as a template for titrating your own protein. Set the pH near the top and run:

    python run_hewl.py              # simulate at the pH set below
    PH=3.0 python run_hewl.py       # ...or override it from the environment (handy for a pH sweep)

The sampled protonation states are written to  protonation_data_pH_<pH>.pro  (Protonica's ".pro"
protonation-log format) in the current directory; analyze_hewl.py turns a set of those into
titration curves and fitted pKa.

This is the LONG route -- every step is spelled out: load the PDB, make its titratable residues
titratable with CpHModeller, which adds their protons, solvate, take the titration sites, build the
System, and hand it to CpHSimulation. For the one-call SHORT route on a single model compound, see
examples/model_compound_titration/titrate_model_compound.py.
"""

# ============================ EDIT ME ============================
pH = 7.0                       # solution pH  (or set the $PH environment variable, e.g. for a sweep)
production_sweeps = 2000       # logged titration sweeps to record
equilibration_sweeps = 20      # unlogged sweeps to relax the structure + protonation first
md_steps_per_sweep = 1000      # MD steps between titration attempts  (2 fs x 1000 = 2 ps)
# =================================================================

# Imports
import io
import json
import os
import sys

import openmm as mm
from openmm import app
from openmm import unit as u

# Make the Protonica package importable straight from a source checkout (no `pip install` needed).
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(_HERE))      # examples/anniversary_hewl/ -> repo root
sys.path.insert(0, _ROOT)

from protonica import DATA_DIR
from protonica.cphforcefield import CpHForceField
from protonica.modeller import CpHModeller
from protonica.integrator import createCpHMDIntegrator
from protonica.cphsimulation import CpHSimulation
from protonica.moves import MoveSet
from protonica.ncmc import NCMCEngine
from protonica.reporters import ProtonationReporter

_DATA = DATA_DIR                                      # bundled inputs: the force field

pH = float(os.environ.get("PH", pH))                 # the environment overrides the edit above
temperature = 298.15 * u.kelvin

# ---- Load the initial configuration and topology ------------------------
# 4LYT_cphmd.pdb uses AMBER constant-pH residue names. OpenMM's PDBFile understands HIP and CYX (it
# maps them to HIS/CYS and still finds the disulfides) but NOT AS4/GL4 -- it would leave those
# residues bond-less and break the protein chain. So rename AS4->ASP and GL4->GLU as we read the
# file; addTitratableHydrogens renames them back and adds the titratable protons. A structure that
# already uses standard names needs none of this.
print("Loading initial configuration and topology")
_CPH_TO_STANDARD = {"AS4": "ASP", "GL4": "GLU"}
lines = []
with open(os.path.join(_HERE, "4LYT_cphmd.pdb"), encoding="utf-8") as handle:
    for line in handle:
        if line.startswith(("ATOM", "HETATM")):
            standard = _CPH_TO_STANDARD.get(line[17:20].strip())
            if standard is not None:
                line = line[:17] + f"{standard:>3}" + line[20:]
        lines.append(line)
pdb = app.PDBFile(io.StringIO("".join(lines)))

# ---- Constant-pH force field + titratable sites -------------------------
print("Finding titratable residues and adding titratable protons")
forcefield = CpHForceField(os.path.join(_DATA, "amber10-constph.xml"))
forcefield.loadFile("tip3p.xml")                     # water/ion templates (ship with OpenMM)

# CpHModeller is OpenMM's Modeller with two methods of its own. addTitratableHydrogens makes every
# side chain titratable that the force field has protonation states for (residues=None, the default;
# a list of residue names such as ["ASP", "GLU"] selects those alone) and adds the hydrogens of the
# whole protein. It leaves out, with a warning, the eight cysteines in disulfide bonds and Lys1, the
# residue at the chain end, whose side chain Protonica has no states for.
modeller = CpHModeller(pdb.topology, pdb.positions)
modeller.addTitratableHydrogens(forcefield)

# ---- Solvate in an explicit-water PME box -------------------------------
print("Solvating")
modeller.addSolvent(forcefield, model="tip3p", padding=1.2 * u.nanometers, neutralize=False)

# The titration sites are asked for after the last change to the structure: a site holds the indices
# of its atoms in the topology as it is now. They come in the order of the residues.
sites = modeller.getTitrationSites()
print(f"  {len(sites)} titratable sites "
      f"({', '.join(f'{n}x{sum(s.residueName == n for s in sites)}' for n in sorted({s.residueName for s in sites}))})")

# ---- Create the OpenMM System -------------------------------------------
print("Creating OpenMM System")
system = forcefield.createSystem(modeller.topology, nonbondedMethod=app.PME,
                                 nonbondedCutoff=1.0 * u.nanometers,
                                 constraints=app.HBonds, rigidWater=True)

# Constant pressure. The shipped dG_ref were calibrated at 1 bar with the box sampling NPT, and
# a reference energy is only comparable to a production run in the same ensemble: without the
# barostat this box would stay at Modeller's under-packed density, which is worth several
# kJ/mol in every titration. The NCMC switches are unaffected -- suspendBarostats pins the
# frequency to zero for each switch's duration, so they remain fixed-volume maps.
system.addForce(mm.MonteCarloBarostat(1.0 * u.bar, temperature, 25))

# The CpHMD integrator is a CompoundIntegrator: a Langevin integrator for the structural MD plus an
# NCMC propagation integrator for the titration switches.
integrator = createCpHMDIntegrator(langevinTemperature=temperature,
                                   langevinFrictionCoefficient=1.0 / u.picoseconds,
                                   langevinStepSize=2.0 * u.femtoseconds)

# Fastest available platform: CUDA on a GPU box, otherwise let OpenMM choose.
try:
    platform = mm.Platform.getPlatformByName("CUDA")
    properties = {"Precision": "mixed"}
except Exception:
    platform, properties = None, None

# The constant-pH simulation ties topology, system, integrator and titratable sites together.
# freeze=None lets the WHOLE system relax during each NCMC switch -- the narrowest work
# distributions and the highest acceptance -- and is legal exactly because the move set
# proposes single-site moves only (pairProbability=0): a single-site proposal density reads
# no geometry, so nothing the switch moves can break detailed balance. This is the combination
# the Crooks fluctuation-theorem campaign certified on all six reference compounds.
# PairTransfer moves under freeze=None are an open methods question; to trade this for paired
# proton transfers, use freeze="solute" (or "titratable") with the default move set instead.
# titrationInterval is the number of MD steps between two titration sweeps in sim.run().
sim = CpHSimulation(modeller.topology, system, integrator, sites,
                    titrationInterval=md_steps_per_sweep,
                    platform=platform, platformProperties=properties, engine=NCMCEngine(freeze=None),
                    moveSet=MoveSet(pairProbability=0.0))
sim.context.setPositions(modeller.positions)
# The simulation drew a seed for its random numbers (none was passed); with seed= that number, a
# simulation built on the same structure draws them again.
print(f"Seed of this run's random numbers: {sim.seed}")

# ---- Reference energies (dG_ref) ----------------------------------------
# The dG_ref that anchor each residue's intrinsic pKa ship with Protonica, already calibrated for the
# amber10 / TIP3P combination used here, so the pKa are quantitative out of the box. To swap in your
# own calibration instead (dev/run_calibration.py, or a different force field / water model), drop
# its reference_energies.json next to this script and it overrides the shipped defaults.
reference = os.path.join(_HERE, "reference_energies.json")
if os.path.exists(reference):
    with open(reference, encoding="utf-8") as handle:
        sim.titration.grefMap["residues"].update(json.load(handle)["residues"])
    print(f"Using dG_ref from {os.path.basename(reference)} (overrides the shipped calibration)")
else:
    print("Using Protonica's shipped dG_ref (calibrated for amber10 / TIP3P)")

sim.pH = pH

# ---- Minimise and equilibrate -------------------------------------------
print("Minimizing energy")
sim.minimizeEnergy()
sim.context.setVelocitiesToTemperature(temperature, sim.random.randrange(1, 2**31))

# Relax the density once before any titration is attempted, matching the calibration's own
# 100 ps constant-pressure relaxation, so the box the acceptance ratios see is the equilibrated
# one rather than the packing transient.
print("Relaxing the box at 1 bar (50000 steps, 100 ps)")
sim.step(50000)

# run(n) is n steps of dynamics with a titration sweep at every multiple of titrationInterval.
print(f"Equilibrating ({equilibration_sweeps} unlogged sweeps at pH {pH:g})")
sim.run(equilibration_sweeps * md_steps_per_sweep)

# ---- Production: run constant-pH MD and record the protonation states ---
# The log is a reporter, like a trajectory's: every md_steps_per_sweep it records the state of
# every titratable residue (before the sweep of that step, so a record describes the same instant
# as a trajectory frame written at that step).
output = f"protonation_data_pH_{pH:g}.pro"           # written to the current directory
print(f"Running constant-pH MD at pH {pH:g}  ({production_sweeps} logged sweeps -> {output})")
sim.resetAcceptanceCounts()
sim.reporters.append(ProtonationReporter(output, md_steps_per_sweep, systemName="HEWL_4LYT"))
sim.run(production_sweeps * md_steps_per_sweep)
print(f"Done. Acceptance rate {sim.acceptanceRate:.2f} over {sim.titration.numAttempts} attempts.")

# Particle-mesh-Ewald parameters actually used (as in a standard OpenMM script).
forces = {sim.system.getForce(i).__class__.__name__: sim.system.getForce(i)
          for i in range(sim.system.getNumForces())}
separation, nx, ny, nz = forces["NonbondedForce"].getPMEParametersInContext(sim.context)
print(f"PME: separation {separation}, grid {nx} x {ny} x {nz}")

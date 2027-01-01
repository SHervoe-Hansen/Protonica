"""
Run constant-pH molecular dynamics of hen egg-white lysozyme (HEWL, PDB 4LYT) at one pH.

This is Protonica's anniversary system for 2026. You can also use the script as a starting point for
your own protein. Run it in this folder. It uses the pH that is set below, or the one in the
environment variable PH::

    python run_hewl.py
    PH=3.0 python run_hewl.py

The script writes the protonation states to protonation_data_pH_<pH>.pro. When you have such a log
for each pH, analyze_hewl.py calculates the titration curves and fits the pKa values.

If a job is stopped before the end, for example by its time limit, run the script again in the same
folder. It continues from restart_pH_<pH>.xml, which is written every ten sweeps.
"""
from os import environ
from os.path import exists
from sys import stdout

from openmm import *
from openmm.app import *
from openmm.unit import *
from protonica import *

# ============================ EDIT ME ============================
pH = float(environ.get("PH", 7.0))      # pH of the solution, if the environment variable PH is not set
titrationInterval = 1000                # steps of dynamics between two titration sweeps (2 ps)
relaxationSteps = 50_000                # dynamics without titration, to relax the density at 1 bar (100 ps)
equilibrationSweeps = 20                # sweeps before anything is recorded
productionSweeps = 2000                 # recorded sweeps (4 ns of dynamics)
# =================================================================
temperature = 298.15*kelvin
log, solvated, restart = f"protonation_data_pH_{pH:g}.pro", f"solvated_pH_{pH:g}.pdb", f"restart_pH_{pH:g}.xml"
continued = exists(restart)             # if there is a restart file, this job continues the previous one

# Prepare the structure. By default, every side chain titrates if the force field has protonation
# states for it. To titrate only some of them, add for example residues=["ASP", "GLU"] to
# addTitratableHydrogens(). The eight cysteines in disulfide bonds and Lys1 at the end of the chain
# are left out, with a warning. The first job adds the water, and later jobs read the structure that
# it wrote.
pdb = PDBFile(solvated if continued else "4LYT_cphmd.pdb")
forcefield = CpHForceField("amber10-constph.xml", "tip3p.xml")
modeller = CpHModeller(pdb.topology, pdb.positions)
modeller.addTitratableHydrogens(forcefield)
if not continued:
    modeller.addSolvent(forcefield, model="tip3p", padding=1.2*nanometers, neutralize=False)
    PDBFile.writeFile(modeller.topology, modeller.positions, solvated, keepIds=True)

# Build the system. The reference energies were calibrated with PME and a cutoff of 1 nm, at 1 bar
# and 298.15 K, so do not change these settings. Without the barostat, the box would keep the
# density with which it was packed. This density is too low, and it shifts the pKa values of the
# acids. The volume of the box does not change during a titration switch.
system = forcefield.createSystem(modeller.topology, nonbondedMethod=PME,
                                 nonbondedCutoff=1.0*nanometers, constraints=HBonds)
system.addForce(MonteCarloBarostat(1.0*bar, temperature))
integrator = LangevinMiddleIntegrator(temperature, 1.0/picosecond, 2.0*femtoseconds)

# Create the simulation. In every sweep, each site gets one chance to change its state. Such a
# change is a switch of 40 ps, in which the charges of the site change and all atoms follow. To use
# your own reference energies, add referenceEnergies="my_table.json".
sites = modeller.getTitrationSites()
simulation = CpHSimulation(modeller.topology, system, integrator, sites, pH=pH, titrationInterval=titrationInterval,
                           state=restart if continued else None)
print(f"Lysozyme at pH {pH:g}: {system.getNumParticles()} atoms, {len(sites)} titratable sites, "
      f"seed {simulation.seed}, from step {simulation.currentStep}")
if not continued:
    simulation.context.setPositions(modeller.positions)
    simulation.minimizeEnergy()
    simulation.context.setVelocitiesToTemperature(temperature)
    simulation.step(relaxationSteps)    # step() never titrates
    simulation.run(equilibrationSweeps*titrationInterval)

lastStep = relaxationSteps + (equilibrationSweeps + productionSweeps)*titrationInterval
simulation.reporters.append(ProtonationReporter(log, titrationInterval, append=continued and exists(log)))
simulation.reporters.append(CheckpointReporter(restart, 10*titrationInterval, writeState=True))
simulation.reporters.append(StateDataReporter(stdout, 10*titrationInterval, step=True, temperature=True,
                                              density=True, remainingTime=True, totalSteps=lastStep))
simulation.run(max(0, lastStep - simulation.currentStep))
simulation.saveState(restart)           # if you raise productionSweeps later, the next job makes the run longer
print(simulation.getTitrationStatistics())

"""
run_hewl.py -- constant-pH molecular dynamics of hen egg-white lysozyme (HEWL, PDB 4LYT) at one pH.

Protonica's 2026 anniversary system, and a script to start from for a protein of your own. Run it in this
folder, at the pH that is set below or at another one:

    python run_hewl.py
    PH=3.0 python run_hewl.py

The protonation states go to  protonation_data_pH_<pH>.pro . From one such log for each pH, analyze_hewl.py
makes the titration curves and fits the pKa.

If the job is stopped before the end, by a time limit for example, run it again in the same folder: it goes on
from  restart_pH_<pH>.xml , which is written every ten sweeps.
"""
from os import environ
from os.path import exists
from sys import stdout

from openmm import *
from openmm.app import *
from openmm.unit import *
from protonica import *

# ============================ EDIT ME ============================
pH = float(environ.get("PH", 7.0))      # the pH of the solution: $PH if it is set, or else the number here
titrationInterval = 1000                # steps of dynamics between two titration sweeps (2 ps)
relaxationSteps = 50_000                # dynamics alone, in which the box takes its density at 1 bar (100 ps)
equilibrationSweeps = 20                # sweeps before anything is recorded
productionSweeps = 2000                 # recorded sweeps (4 ns of dynamics)
# =================================================================
temperature = 298.15*kelvin
log, solvated, restart = f"protonation_data_pH_{pH:g}.pro", f"solvated_pH_{pH:g}.pdb", f"restart_pH_{pH:g}.xml"
continued = exists(restart)             # there was a job before this one, and this one goes on from it

# The structure. All side chains that the force field has protonation states for are titrated;
# residues=["ASP", "GLU"] would choose. Left out, with a warning, are the eight cysteines in disulfide bonds
# and Lys1, at the end of the chain. The first job adds the water, and those that go on read what it wrote.
pdb = PDBFile(solvated if continued else "4LYT_cphmd.pdb")
forcefield = CpHForceField("amber10-constph.xml", "tip3p.xml")
modeller = CpHModeller(pdb.topology, pdb.positions)
modeller.addTitratableHydrogens(forcefield)
if not continued:
    modeller.addSolvent(forcefield, model="tip3p", padding=1.2*nanometers, neutralize=False)
    PDBFile.writeFile(modeller.topology, modeller.positions, solvated, keepIds=True)

# The system, under the conditions the reference energies were calibrated for: PME with a cutoff of 1 nm,
# 298.15 K and 1 bar. Without the barostat the box would keep the density it is packed with, which is too low
# and shifts the pKa of the acids. (A box is held at its volume while a titration switch runs.)
system = forcefield.createSystem(modeller.topology, nonbondedMethod=PME,
                                 nonbondedCutoff=1.0*nanometers, constraints=HBonds)
system.addForce(MonteCarloBarostat(1.0*bar, temperature))
integrator = LangevinMiddleIntegrator(temperature, 1.0/picosecond, 2.0*femtoseconds)

# The simulation. All atoms move while a switch changes the charges of a site (freeze=None), which gives the
# highest acceptance. It is exact for moves of one site, so the moves that pass a proton between two sites are
# off (pairProbability=0.0). Reference energies of your own would be given as referenceEnergies="my_table.json".
sites = modeller.getTitrationSites()
simulation = CpHSimulation(modeller.topology, system, integrator, sites, pH=pH, titrationInterval=titrationInterval,
                           engine=NCMCEngine(freeze=None), moveSet=MoveSet(pairProbability=0.0),
                           state=restart if continued else None)
print(f"Lysozyme at pH {pH:g}: {system.getNumParticles()} atoms, {len(sites)} titratable sites, "
      f"seed {simulation.seed}, from step {simulation.currentStep}")
if not continued:
    simulation.context.setPositions(modeller.positions)
    simulation.minimizeEnergy()
    simulation.context.setVelocitiesToTemperature(temperature)
    simulation.step(relaxationSteps)    # nothing titrates in step()
    simulation.run(equilibrationSweeps*titrationInterval)

lastStep = relaxationSteps + (equilibrationSweeps + productionSweeps)*titrationInterval
simulation.reporters.append(ProtonationReporter(log, titrationInterval, append=continued and exists(log)))
simulation.reporters.append(CheckpointReporter(restart, 10*titrationInterval, writeState=True))
simulation.reporters.append(StateDataReporter(stdout, 10*titrationInterval, step=True, temperature=True,
                                              density=True, remainingTime=True, totalSteps=lastStep))
simulation.run(max(0, lastStep - simulation.currentStep))
simulation.saveState(restart)           # with a larger productionSweeps, the next job makes the run longer
print(simulation.getTitrationStatistics())

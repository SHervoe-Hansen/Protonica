"""
Run constant-pH molecular dynamics of one amino acid in water.

This is the shortest Protonica script. It is an ordinary OpenMM script in which the force field, the
modeller and the simulation come from Protonica. A residue between two caps (ACE-<residue>-NME) is
simulated at its pKa, where it has its proton half of the time. The script writes the protonation
states to states.pro and prints the protonated fraction. Run it with::

    python titrate_model_compound.py
"""
from openmm import *
from openmm.app import *
from openmm.unit import *
from protonica import *

# ============================ EDIT ME ============================
residue = "ASP"                         # ASP  CYS  GLU  HIS  LYS  TYR
pH = 4.0                                # pKa: 4.0  8.5  4.4  6.4  10.4  9.6
# =================================================================
temperature = 298.15*kelvin

# Build the structure with the hydrogens of all protonation states, and add a box of water.
pdb = PDBFile(str(DATA_DIR / "pdbs" / f"ACE-{residue}-NME.pdb"))
forcefield = CpHForceField("amber10-constph.xml", "tip3p.xml")
modeller = CpHModeller(pdb.topology, pdb.positions)
modeller.addTitratableHydrogens(forcefield)
modeller.addSolvent(forcefield, model="tip3p", padding=1.2*nanometers, neutralize=False)
sites = modeller.getTitrationSites()

# Create the System. The reference energies were calibrated under these conditions:
# PME with a cutoff of 1 nm, 298.15 K and 1 bar.
system = forcefield.createSystem(modeller.topology, nonbondedMethod=PME,
                                 nonbondedCutoff=1.0*nanometers, constraints=HBonds)
system.addForce(MonteCarloBarostat(1.0*bar, temperature))
integrator = LangevinMiddleIntegrator(temperature, 1.0/picosecond, 2.0*femtoseconds)

# Create the simulation. During run(), the sites try to change their state every
# 1000 steps (2 ps).
simulation = CpHSimulation(modeller.topology, system, integrator, sites, pH=pH,
                           titrationInterval=1000)
simulation.context.setPositions(modeller.positions)

simulation.minimizeEnergy()
simulation.context.setVelocitiesToTemperature(temperature)
simulation.step(50_000)                 # 100 ps of dynamics only, to relax the density
simulation.run(20_000)                  # dynamics and titration, without a record

simulation.reporters.append(ProtonationReporter("states.pro", 1000))
simulation.run(500_000)                 # 1 ns of dynamics with 500 titration sweeps
print(simulation.getTitrationStatistics())

# Calculate the protonated fraction from the recorded states.
point = TitrationCurves.fromLogs("states.pro").sites[0].points[0]
print(f"{residue} at pH {pH:g}: {point.fraction:.2f} +/- {point.sem:.2f} protonated")

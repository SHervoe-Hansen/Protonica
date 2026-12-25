"""
titrate_model_compound.py -- constant-pH molecular dynamics of one amino acid in water.

The shortest Protonica script. It is an ordinary OpenMM script whose force field, modeller and simulation
are Protonica's. A residue between two caps (ACE-<residue>-NME) is simulated at its pKa, where it holds
its proton half of the time; the script writes the protonation states to  states.pro  and prints the
protonated fraction.

    python titrate_model_compound.py
"""
from openmm import *
from openmm.app import *
from openmm.unit import *
from protonica import *

# ============================ EDIT ME ============================
residue = "ASP"                         # ASP  CYS  GLU  HIS  LYS  TYR
pH = 4.0                                # their pKa: 4.0  8.5  4.4  6.4  10.4  9.6
# =================================================================
temperature = 298.15*kelvin

# The structure, with the hydrogens of every protonation state, in a box of water.
pdb = PDBFile(str(DATA_DIR / "pdbs" / f"ACE-{residue}-NME.pdb"))
forcefield = CpHForceField("amber10-constph.xml", "tip3p.xml")
modeller = CpHModeller(pdb.topology, pdb.positions)
modeller.addTitratableHydrogens(forcefield)
modeller.addSolvent(forcefield, model="tip3p", padding=1.2*nanometers, neutralize=False)
sites = modeller.getTitrationSites()

# The system, under the conditions the reference energies were calibrated for: PME with a
# cutoff of 1 nm, 298.15 K and 1 bar.
system = forcefield.createSystem(modeller.topology, nonbondedMethod=PME,
                                 nonbondedCutoff=1.0*nanometers, constraints=HBonds)
system.addForce(MonteCarloBarostat(1.0*bar, temperature))
integrator = LangevinMiddleIntegrator(temperature, 1.0/picosecond, 2.0*femtoseconds)

# A GPU has to compute in mixed precision. In single precision, OpenMM's default, round-off
# biases a titration.
try:
    platform, properties = Platform.getPlatformByName("CUDA"), {"Precision": "mixed"}
except OpenMMException:                 # no CUDA here: OpenMM chooses the platform
    platform, properties = None, None

# The simulation. Every 1000 steps (2 ps) of run(), the sites try to change their state.
simulation = CpHSimulation(modeller.topology, system, integrator, sites, pH=pH,
                           titrationInterval=1000, platform=platform,
                           platformProperties=properties)
simulation.context.setPositions(modeller.positions)

simulation.minimizeEnergy()
simulation.context.setVelocitiesToTemperature(temperature)
simulation.step(50_000)                 # 100 ps of dynamics alone, for the density at 1 bar
simulation.run(20_000)                  # dynamics and titration, not recorded

simulation.reporters.append(ProtonationReporter("states.pro", 1000))
simulation.run(500_000)                 # 1 ns of dynamics, 500 titration sweeps
print(simulation.getTitrationStatistics())

# The protonated fraction, from the record.
point = TitrationCurves.fromLogs("states.pro").sites[0].points[0]
print(f"{residue} at pH {pH:g}: {point.fraction:.2f} +/- {point.sem:.2f} protonated")

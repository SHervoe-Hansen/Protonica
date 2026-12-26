"""
run_ph_remd.py -- titrate a protein over a range of pH with pH replica exchange.

Hen egg-white lysozyme (PDB 3LZT), set up as Swails, York and Roitberg did for Amber (J. Chem. Theory
Comput. 2014, 10, 1341): its seven Asp, two Glu and His 15 titrate, in TIP3P with Na+/Cl-, at twelve pH
values from -3 to 8. Each pH has a replica, on an MPI rank and a GPU of its own. After every titration sweep
the replicas at neighboring pH try to swap their pH, so a conformation reached at one pH carries its
sampling to the others. Launch one rank for each pH, through mpi4py, so that an error on one ends them all:

    mpirun -n 12 python -m mpi4py run_ph_remd.py

A job runs for the clock time set below. Submit the same script again, in the same folder, and it goes on
where the last job stopped (or was killed). The files of the jobs are numbered: job1_replica_0.pro, ...

    protonica analyze "job*_replica_*.pro" --out-prefix hewl        # the titration curves and the pKa
    protonica exchanges exchange.log                                # how well the replicas mixed
    protonica demux "job1_replica_*.xtc" --out-prefix job1_pH_      # one trajectory for each pH

On one GH200 per replica, the 20 hours of the first job are 116 ns of equilibration and about 150 ns of
exchange. That gives an RMSE of about 1.1 pKa against experiment (with Amber, Swails et al. had 0.9). For a
first try, take a tenth of both times.
"""
from os.path import exists
from sys import exit
from time import monotonic

from mpi4py import MPI
from openmm import *
from openmm.app import *
from openmm.unit import *
from protonica import *
from protonica.hybrid import HybridGBEngine

# ============================ EDIT ME ============================
ladder = [-3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8]            # the pH values, one replica and one MPI rank for each
titrated = ["ASP", "GLU", "HIS"]        # the residue types that titrate (Swails et al.: the acids and His)
jobTime = 20*hours                      # how long a job runs: some minutes less than its limit in the queue
equilibrationTime = 116*nanoseconds     # dynamics before the exchange, in the first job, which has to hold it
titrationInterval = 250                 # steps between two titration sweeps, each with a round of swaps (0.5 ps)
frameInterval = 50_000                  # steps between two frames of a trajectory (100 ps)
gpusPerNode = None                      # the GPUs of a node, to refuse any other number of ranks on one
# =================================================================
temperature = 298.15*kelvin
timestep = 2.0*femtoseconds
started = monotonic()

comm = MPI.COMM_WORLD
rank = comm.rank
if comm.size != len(ladder):
    exit(f"Launch one MPI rank per pH value: mpirun -n {len(ladder)} python -m mpi4py run_ph_remd.py")
ranksHere = comm.Split_type(MPI.COMM_TYPE_SHARED).size
if gpusPerNode not in (None, ranksHere):
    exit(f"{ranksHere} ranks on this node ({MPI.Get_processor_name()}), but gpusPerNode = {gpusPerNode}: "
         f"start {gpusPerNode} ranks per node")
platform, properties = replicaPlatform()                    # the ranks on a node take its GPUs in turn

# Is there a run to go on with? exchange.log is its record. Every job has files of its own, with its number.
continued, job = exists("exchange.log"), 1
while exists(f"job{job}_replica_0.pro"):
    job += 1
continued, job = comm.bcast((continued, job))

# The structure. The ions are placed at random, and the replicas have to be copies of one system, so rank 0
# prepares it for all of them. Every later job reads what the first one wrote.
forcefield = CpHForceField("amber10-constph.xml", "tip3p.xml", "ions_jc_tip3p.xml")
modeller = None
if rank == 0 and not continued:
    pdb = PDBFile("3LZT.pdb")
    modeller = CpHModeller(pdb.topology, pdb.positions)
    modeller.delete([r for r in modeller.topology.residues() if r.name in ("HOH", "NO3", "ACT")])
    modeller.addTitratableHydrogens(forcefield, residues=titrated, pH=5.0)      # at pH 5, all three start charged
    modeller.addSolvent(forcefield, model="tip3p", padding=1.0*nanometers, boxShape="octahedron",
                        ionicStrength=0.1*molar)
    PDBFile.writeFile(modeller.topology, modeller.positions, "solvated.pdb", keepIds=True)
elif rank == 0:
    pdb = PDBFile("solvated.pdb")
    modeller = CpHModeller(pdb.topology, pdb.positions)
    modeller.addTitratableHydrogens(forcefield, residues=titrated, pH=5.0)      # they are there: finds the sites
modeller = comm.bcast(modeller)

# The system, under the conditions the reference energies were calibrated for: PME with a cutoff of 1 nm,
# 298.15 K and 1 bar.
system = forcefield.createSystem(modeller.topology, nonbondedMethod=PME,
                                 nonbondedCutoff=1.0*nanometers, constraints=HBonds)
system.addForce(MonteCarloBarostat(1.0*bar, temperature))
integrator = LangevinMiddleIntegrator(temperature, 1.0/picosecond, timestep)

# A simulation for each replica. The hybrid engine decides a move in Generalized Born, as Amber does, and then
# lets the water relax. In a quarter of the sweeps two neighbors try to pass a proton to each other (moveSet), which
# comes nearest to Amber's moves of two sites. For switches in explicit solvent, which are exact and take longer,
# leave out engine= and moveSet=. A sweep is then some 200 ps of switches, so raise titrationInterval and lower
# frameInterval, to 5000 each, say.
sites = modeller.getTitrationSites()
simulation = CpHSimulation(modeller.topology, system, integrator, sites, titrationInterval=titrationInterval,
                           engine=HybridGBEngine(), moveSet=MoveSet(pairProbability=0.25),
                           platform=platform, platformProperties=properties)
where = f"GPU {properties['DeviceIndex']}" if properties else "the CPU"
print(f"[replica {rank:2d}] job {job}: {system.getNumParticles()} atoms, {len(sites)} titratable sites, "
      f"seed {simulation.seed}, {where} of {MPI.Get_processor_name()}", flush=True)

restart = f"replica_{rank}.chk"
if continued:
    simulation.loadCheckpoint(restart)
else:
    simulation.context.setPositions(modeller.positions)
    simulation.minimizeEnergy()
    simulation.context.setVelocitiesToTemperature(temperature)
    simulation.step(round(equilibrationTime/timestep))      # dynamics alone: nothing titrates in step()
    simulation.saveCheckpoint(restart)

# The exchange. Replica r starts at ladder[r], or goes on at the pH it had. Each writes its protonation states
# and a trajectory, with the pH and the states of every frame beside it for "protonica demux".
remd = PHReplicaExchange(simulation, ladder, exchangeLog="exchange.log", resume=continued)
name = f"job{job}_replica_{rank}"
simulation.reporters.append(ProtonationReporter(f"{name}.pro", titrationInterval, sync=False))
simulation.reporters.append(FrameLogReporter(XTCReporter(f"{name}.xtc", frameInterval), f"{name}.frames.pro"))

timeLeft = jobTime - (monotonic() - started)*seconds
remd.runForClockTime(max(timeLeft, 0*seconds), checkpointFile=restart, checkpointInterval=1*hours)
print(f"[replica {rank:2d}] job {job} ends at step {simulation.currentStep}, at pH {remd.pH:g}; "
      f"{simulation.getTitrationStatistics()}", flush=True)

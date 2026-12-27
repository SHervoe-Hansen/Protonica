"""
Titrate a protein over a range of pH values with pH replica exchange.

The protein is hen egg-white lysozyme (PDB 3LZT). The setup follows Swails, York and Roitberg, who
used Amber (J. Chem. Theory Comput. 2014, 10, 1341). The seven Asp, the two Glu and His 15 titrate
in TIP3P water with Na+ and Cl- ions, at twelve pH values from -3 to 8.

Each pH has one replica, which runs on its own MPI rank and its own GPU. After every titration
sweep, the replicas at neighboring pH values try to swap their pH. A conformation that was reached
at one pH therefore also contributes to the sampling at the others. Start one rank for each pH. Run
the script through mpi4py, so that an error on one rank ends all of them::

    mpirun -n 12 python -m mpi4py run_ph_remd.py

A job runs for the time that is set below (jobTime). To continue the run, submit the same script
again in the same folder. It starts where the last job stopped, or from the files that were saved
last if that job was killed. The output files of a job have its number in their names, for example
job1_replica_0.pro. These commands analyze the run::

    protonica analyze "job*_replica_*.pro" --out-prefix hewl        # titration curves and pKa values
    protonica exchanges exchange.log                                # how well the replicas mixed
    protonica demux "job1_replica_*.xtc" --out-prefix job1_pH_      # one trajectory for each pH

On one GH200 GPU per replica, the 20 hours of the first job are enough for 116 ns of equilibration
and about 150 ns of exchange. The pKa values then have an RMSE of about 1.1 compared with
experiment. Swails et al. obtained 0.9 with Amber. For a first test, use a tenth of both times.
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
ladder = [-3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8]            # pH values, one for each replica (and each MPI rank)
titrated = ["ASP", "GLU", "HIS"]        # residue types that titrate (Swails et al. used the acids and His)
jobTime = 20*hours                      # how long a job runs, some minutes less than its time limit in the queue
equilibrationTime = 116*nanoseconds     # dynamics before the exchange, which has to fit into the first job
titrationInterval = 250                 # steps between two titration sweeps, each with a round of swaps (0.5 ps)
frameInterval = 50_000                  # steps between two frames of a trajectory (100 ps)
gpusPerNode = None                      # set to the GPUs per node to stop a run with more or fewer ranks on a node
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
    exit(f"{ranksHere} ranks on this node ({MPI.Get_processor_name()}), but gpusPerNode = {gpusPerNode}. Start "
         f"{gpusPerNode} ranks per node")
platform, properties = replicaPlatform()                    # the ranks on a node take its GPUs in turn

# An exchange.log in this folder means that there is a run to continue. Every job writes its own
# files, with its number in their names.
continued, job = exists("exchange.log"), 1
while exists(f"job{job}_replica_0.pro"):
    job += 1
continued, job = comm.bcast((continued, job))

# Prepare the structure on rank 0 and send it to the other ranks. The replicas have to be copies of
# one system, but the ions are placed at random, so every rank would build a different one. Later
# jobs read the structure that the first job wrote.
forcefield = CpHForceField("amber10-constph.xml", "tip3p.xml", "ions_jc_tip3p.xml")
modeller = None
if rank == 0 and not continued:
    pdb = PDBFile("3LZT.pdb")
    modeller = CpHModeller(pdb.topology, pdb.positions)
    modeller.delete([r for r in modeller.topology.residues() if r.name in ("HOH", "NO3", "ACT")])
    modeller.addTitratableHydrogens(forcefield, residues=titrated, pH=5.0)      # at pH 5, all three types start charged
    modeller.addSolvent(forcefield, model="tip3p", padding=1.0*nanometers, boxShape="octahedron",
                        ionicStrength=0.1*molar)
    PDBFile.writeFile(modeller.topology, modeller.positions, "solvated.pdb", keepIds=True)
elif rank == 0:
    pdb = PDBFile("solvated.pdb")
    modeller = CpHModeller(pdb.topology, pdb.positions)
    modeller.addTitratableHydrogens(forcefield, residues=titrated, pH=5.0)      # finds the sites and adds nothing
modeller = comm.bcast(modeller)

# Build the system. The reference energies were calibrated with PME and a cutoff of 1 nm, at 1 bar
# and 298.15 K, so do not change these settings.
system = forcefield.createSystem(modeller.topology, nonbondedMethod=PME,
                                 nonbondedCutoff=1.0*nanometers, constraints=HBonds)
system.addForce(MonteCarloBarostat(1.0*bar, temperature))
integrator = LangevinMiddleIntegrator(temperature, 1.0/picosecond, timestep)

# Create the simulation of this replica. The hybrid engine decides each move with Generalized Born
# energies, as Amber does, and then lets the water relax. With moveSet=, two neighboring sites try
# to pass a proton to each other in a quarter of the sweeps. This is the closest equivalent to the
# moves of two sites in Amber.
#
# To use switches in explicit solvent instead, leave out engine= and moveSet=. These switches are
# exact but take longer. A sweep then contains about 200 ps of switches, so raise titrationInterval
# and lower frameInterval, for example to 5000 steps each.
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
    simulation.step(round(equilibrationTime/timestep))      # only dynamics, because step() never titrates
    simulation.saveCheckpoint(restart)

# Start the exchange. Replica r starts at ladder[r], or continues at its last pH. Each replica
# writes its protonation states and a trajectory. The FrameLogReporter also writes the pH and the
# protonation states of every frame, which "protonica demux" needs to sort the frames.
remd = PHReplicaExchange(simulation, ladder, exchangeLog="exchange.log", resume=continued)
name = f"job{job}_replica_{rank}"
simulation.reporters.append(ProtonationReporter(f"{name}.pro", titrationInterval, sync=False))
simulation.reporters.append(FrameLogReporter(XTCReporter(f"{name}.xtc", frameInterval), f"{name}.frames.pro"))

timeLeft = jobTime - (monotonic() - started)*seconds
remd.runForClockTime(max(timeLeft, 0*seconds), checkpointFile=restart, checkpointInterval=1*hours)
print(f"[replica {rank:2d}] job {job} ends at step {simulation.currentStep}, at pH {remd.pH:g}, with "
      f"{simulation.getTitrationStatistics()}", flush=True)

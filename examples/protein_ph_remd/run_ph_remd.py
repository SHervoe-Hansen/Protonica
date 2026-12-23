"""
run_ph_remd.py -- titrate a protein over a range of pH with pH replica exchange.

Hen egg-white lysozyme (PDB 3LZT), set up as Swails, York and Roitberg did for Amber
(J. Chem. Theory Comput. 2014, 10, 1341): its seven Asp, two Glu and His 15 titrate, in TIP3P with
Na+/Cl-, at twelve pH values from -3 to 8. One replica runs per MPI rank, one rank per GPU; between
titration sweeps, replicas at neighbouring pH try to swap their pH, so a conformation reached at one
pH carries its sampling to the others. Launch it with one rank per pH value:

    mpirun -n 12 python run_ph_remd.py

and afterwards turn the replica logs into titration curves and pKa:

    python -m protonica.analysis "protonation_data_replica_*.pro" --out-prefix hewl

Each replica also writes a trajectory, in which the pH changes with every accepted swap. Sort the
frames into one trajectory for each pH (to be loaded with solvated.pdb, which the run writes), and see
how well the replicas moved along the ladder, with:

    python -m protonica.demux "trajectory_replica_*.xtc"
    python -m protonica.replica_exchange exchange.log

On one GH200 per replica, the defaults below (116 ns of equilibration, 150 ns of exchange) take about
20 hours, and give an RMSE of about 1.1 pKa against experiment, close to the paper's 0.9 with Amber.
For a first try, cut EQUILIBRATION_NS and PRODUCTION_NS by a factor of ten.
"""

# ============================ EDIT ME ============================
PH_LADDER = [-3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8]   # one replica (and MPI rank) per value
TITRATE = {"ASP", "GLU", "HIS"}       # residue types to titrate (Swails et al.: the acids and His)
ENGINE = "hybrid"                     # "hybrid" (Amber's explicit/GB scheme) or "ncmc"
EQUILIBRATION_NS = 116.0              # MD in the starting protonation states, per replica
PRODUCTION_NS = 150.0                 # constant-pH MD with pH exchanges, per replica
MD_STEPS_PER_SWEEP = 250              # 0.5 ps of MD between titration sweeps (and swap rounds)
FRAME_EVERY_PS = 100.0                # trajectory frames during production (None: no trajectory)
SALT_M = 0.1                          # NaCl added on top of the neutralizing ions
GPUS_PER_NODE = None                  # GPUs per node: set it to refuse any other number of ranks per node
# =================================================================

import os
import sys

import openmm as mm
from openmm import app
from openmm import unit as u

# Make the Protonica package importable straight from a source checkout (no `pip install` needed).
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(_HERE)))

from mpi4py import MPI                                            # noqa: E402

from protonica import DATA_DIR                                    # noqa: E402
from protonica.cphforcefield import CpHForceField                 # noqa: E402
from protonica.cphsimulation import CpHSimulation                 # noqa: E402
from protonica.hybrid import HybridGBEngine                      # noqa: E402
from protonica.integrator import createCpHMDIntegrator            # noqa: E402
from protonica.moves import MoveSet                             # noqa: E402
from protonica.ncmc import NCMCEngine                             # noqa: E402
from protonica.protonationbuilder import ProtonationBuilder, TITRATABLE_NAME_MAP  # noqa: E402
from protonica.replica_exchange import PHReplicaExchange          # noqa: E402
from protonica.reporters import FrameLogReporter, ProtonationReporter  # noqa: E402

comm = MPI.COMM_WORLD
if comm.size != len(PH_LADDER):
    sys.exit(f"Launch one MPI rank per pH value: mpirun -n {len(PH_LADDER)} python run_ph_remd.py")
rank = comm.rank
# One GPU per replica: the ranks sharing a node take its GPUs in the order of their node-local rank
# (without this every rank would run on GPU 0). If the launcher already confined each rank to one GPU
# through CUDA_VISIBLE_DEVICES, as Slurm's --gpus-per-task does, that GPU is device 0 as the rank sees it.
node = comm.Split_type(MPI.COMM_TYPE_SHARED)
if GPUS_PER_NODE is not None and node.size != GPUS_PER_NODE:
    sys.exit(f"{node.size} ranks on this node ({MPI.Get_processor_name()}), but GPUS_PER_NODE = "
             f"{GPUS_PER_NODE}: start {GPUS_PER_NODE} ranks per node")
visible = os.environ.get("CUDA_VISIBLE_DEVICES")
device = "0" if visible is not None and "," not in visible else str(node.rank)
temperature = 298.15 * u.kelvin
_DATA = str(DATA_DIR)


def log(message):
    print(f"[replica {rank:2d}] {message}", flush=True)


# ---- The protein and its titratable sites ---------------------------------
# Strip the crystallographic waters and ions; each alternate location keeps its first conformer.
pdb = app.PDBFile(os.path.join(_HERE, "3LZT.pdb"))
modeller = app.Modeller(pdb.topology, pdb.positions)
modeller.delete([r for r in modeller.topology.residues() if r.name in ("HOH", "NO3", "ACT")])

forcefield = CpHForceField(os.path.join(_DATA, "amber10-constph.xml"))
forcefield.loadFile("tip3p.xml")
forcefield.loadFile(os.path.join(_DATA, "ions_jc_tip3p.xml"))   # Joung-Cheatham ions, as Amber

builder = ProtonationBuilder(modeller, forcefield,
                             hydrodefXML=os.path.join(_DATA, "carboxylprotons.xml"))
# findTitratableResidues lists every residue that could titrate; keep the types asked for. Each is
# renamed to its constant-pH form (ASP -> AS4, GLU -> GL4, HIS -> HIP) and given its titratable protons.
wanted = {TITRATABLE_NAME_MAP[name] for name in TITRATE}
titratable = [index for index, name in builder.findTitratableResidues()
              if TITRATABLE_NAME_MAP.get(name, name) in wanted]
sites = builder.initializeTitrationSites(titratable)

# ---- Solvate and build the System -----------------------------------------
# A 1 nm water buffer in a truncated octahedron, neutralized, plus SALT_M of NaCl. PME electrostatics
# with a 1 nm cutoff and a barostat at 1 bar: the conditions the shipped reference energies were
# calibrated in, which a production run has to share for them to hold.
solvated = app.Modeller(builder.getTopology(), builder.getPositions())
solvated.addSolvent(forcefield, model="tip3p", padding=1.0 * u.nanometers, boxShape="octahedron",
                    ionicStrength=SALT_M * u.molar, neutralize=True)
system = forcefield.createSystem(solvated.topology, nonbondedMethod=app.PME,
                                 nonbondedCutoff=1.0 * u.nanometers,
                                 constraints=app.HBonds, rigidWater=True)
system.addForce(mm.MonteCarloBarostat(1.0 * u.bar, temperature, 25))
if FRAME_EVERY_PS:
    # The frames of all replicas are later sorted into one trajectory per pH, so the copies of the
    # system the ranks built must have the same atoms. Where the ions start differs between them;
    # their number, and that of the waters, should not.
    if len(set(comm.allgather(solvated.topology.getNumAtoms()))) != 1:
        sys.exit("The replicas were built with different numbers of atoms; start the run again.")
    if rank == 0:                                   # the structure to load the trajectories with
        app.PDBFile.writeFile(solvated.topology, solvated.positions, "solvated.pdb")

# ---- The constant-pH simulation, one per replica ---------------------------
integrator = createCpHMDIntegrator(langevinTemperature=temperature,
                                   langevinFrictionCoefficient=1.0 / u.picoseconds,
                                   langevinStepSize=2.0 * u.femtoseconds)
try:
    platform = mm.Platform.getPlatformByName("CUDA")
    properties, where = {"Precision": "mixed", "DeviceIndex": device}, f"GPU {device}"
except Exception:                                   # no GPU: correct, but far too slow for production
    platform, properties, where = mm.Platform.getPlatformByName("CPU"), {}, "the CPU"
    log("CUDA is not available; running on the CPU platform")
if ENGINE == "hybrid":
    # Each move decided in Generalized Born (Amber's igb=2, saltcon 0.1 M), applied instantly, then
    # 200 steps of solvent relaxation around the fixed protein.
    engine_options = dict(engine=HybridGBEngine())
else:
    # Nonequilibrium switches with the whole system relaxing, single-site moves only.
    engine_options = dict(engine=NCMCEngine(freeze=None), moveSet=MoveSet(pairProbability=0.0))
sim = CpHSimulation(solvated.topology, system, integrator, sites, platform=platform,
                    platformProperties=properties, titrationInterval=MD_STEPS_PER_SWEEP, **engine_options)
sim.context.setPositions(solvated.positions)
log(f"{system.getNumParticles()} atoms, {len(sites)} titratable sites, engine {ENGINE}, "
    f"seed {sim.seed}, {where} of {MPI.Get_processor_name()}")

# ---- Equilibrate in Amber's default states ---------------------------------
# Carboxylates deprotonated, histidine doubly protonated, as the paper started.
default_states = []
for site in sites:
    counts = [state.protonCount for state in site.protonationStates]
    default_states.append(counts.index(max(counts) if site.residueName == "HIP" else min(counts)))
sim.protonation.setStateVector(default_states)
sim.minimizeEnergy()
sim.context.setVelocitiesToTemperature(temperature, sim.random.randrange(1, 2**31))
steps_per_ns = 500_000
sim.step(int(EQUILIBRATION_NS * steps_per_ns))
log(f"equilibrated {EQUILIBRATION_NS:g} ns")

# ---- Constant-pH MD with pH replica exchange --------------------------------
# Replica r starts at PH_LADDER[r]; after every sweep, replicas at neighbouring pH try to swap. Each
# replica's log follows its own trajectory: every MD_STEPS_PER_SWEEP steps it records the protonation
# states and the pH they were sampled at. Rank 0 writes which replica held which pH after every round
# of swaps to exchange.log.
remd = PHReplicaExchange(sim, PH_LADDER, exchangeLog="exchange.log", overwrite=True)
states = ProtonationReporter(f"protonation_data_replica_{rank}.pro", MD_STEPS_PER_SWEEP,
                             systemName="HEWL_3LZT", ionicStrength=SALT_M * u.molar, sync=False)
sim.reporters.append(states)
# The trajectory goes through a FrameLogReporter, which notes the step, pH and protonation states of
# every frame in a frame log beside it: an XTC file has no place for them, and protonica.demux needs
# the pH to sort the frames. It is attached here, once the replica has its pH.
frame_log = None
if FRAME_EVERY_PS:
    trajectory = app.XTCReporter(f"trajectory_replica_{rank}.xtc",
                                 round(FRAME_EVERY_PS * steps_per_ns / 1000))
    frame_log = FrameLogReporter(trajectory, f"trajectory_replica_{rank}.frames.pro",
                                 systemName="HEWL_3LZT", ionicStrength=SALT_M * u.molar)
    sim.reporters.append(frame_log)
sweeps = int(PRODUCTION_NS * steps_per_ns / MD_STEPS_PER_SWEEP)
remd.run(sweeps * MD_STEPS_PER_SWEEP)               # a sweep and a round of swaps every MD_STEPS_PER_SWEEP
states.close()
if frame_log is not None:
    frame_log.close()
remd.close()

log(f"done; ends at pH {remd.pH:g}; titration acceptance {sim.acceptanceRate:.3f}")
if rank == 0:
    pairs = ", ".join(f"{a:g}/{b:g}: {acc:.2f}"
                      for a, b, acc in zip(remd.ladder, remd.ladder[1:], remd.acceptance))
    log(f"swap acceptance by neighbour pair  {pairs}")

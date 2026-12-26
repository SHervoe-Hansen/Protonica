# SQUID (The University of Osaka)

SQUID is the supercomputer of the Cybermedia Center at The University of Osaka. Its GPU nodes carry
eight NVIDIA A100 each and are allocated whole, so a pH replica exchange run takes eight replicas per
node, one per GPU, and the number of replicas is a multiple of eight. Everything on this page was
checked on the machine in October 2026. The job scripts are the ones that ran then, but for the launch
line and the names of the driver's settings, which were changed in December. The
[Cybermedia Center's pages](https://www.hpc.cmc.osaka-u.ac.jp/en/) have the current queues, limits and
modules.

## Installation

Build the environment as in {doc}`../installation`, then add `mpi4py` compiled against Intel MPI,
the MPI the jobs below are launched with:

```bash
git clone https://github.com/SHervoe-Hansen/Protonica.git
cd Protonica
mamba env create -f environment.yml   # OpenMM from conda-forge
conda activate protonica
pip install -e .
module load BaseCPU/2026              # Intel MPI 2021.11; its mpicc is now first in PATH
MPICC=$(which mpicc) pip install --no-binary=mpi4py mpi4py
python -c "from mpi4py import MPI; print(MPI.Get_library_version())"
```

The last line must print `Intel(R) MPI Library 2021.11`. If it names OpenMPI or MPICH, that `mpi4py`
was built against another MPI (conda's own `mpi4py` is such a build; `--no-binary=mpi4py` is what
forces the compilation), and under `#PBS -T intmpi` every rank of it believes it is rank 0 of 1: every
replica runs at the same pH, nothing is exchanged, and nothing complains.

OpenMM's CUDA build has to be one the nodes' driver supports. With driver 590 the CUDA 13 builds work;
if conda resolves a build for a CUDA newer than the driver, pin `cuda-version` in `environment.yml`
(13.0 at the time of writing). The check needs no job, since the front-end nodes have a Quadro RTX 6000:

```bash
python -c "
import openmm as mm
print([mm.Platform.getPlatform(i).getName()
       for i in range(mm.Platform.getNumPlatforms())])"
```

must list `CUDA`. The job scripts below activate the environment with `source ~/.bashrc` followed by
`conda activate protonica`, that is, through the block `conda init` writes into `~/.bashrc`; if your
shell is set up differently, change those two lines.

## Running with the queueing system

The scheduler is NEC's NQSV: `qsub script.sh` submits a request, `qstat` lists yours, `qdel <id>`
cancels one, and the directives in a script start with `#PBS`. `#PBS -b N` asks for `N` whole GPU
nodes of eight A100 each, so a request runs `8 × N` replicas, eight per node. Two MPI stacks are
installed, and both provide an `mpirun`: OpenMPI 4.1 comes with `module load BaseGPU/2025` and Intel
MPI 2021.11 with `module load BaseCPU/2026`. `#PBS -T intmpi` tells NQSV that the job uses the latter,
the one `mpi4py` above was built against.

(squid-one-replica-per-gpu)=
### One replica per GPU

OpenMM runs on GPU 0 unless told otherwise. Eight ranks on a node then share one A100 and run at an
eighth of the speed each while seven GPUs idle, and nothing reports it; the first runs on SQUID did
exactly this, with 29 replicas on one GPU. Intel MPI does not set `CUDA_VISIBLE_DEVICES`, so the script
picks the GPU itself:

```python
from protonica import CpHSimulation, replicaPlatform

platform, properties = replicaPlatform()       # the ranks on a node take its GPUs in turn
simulation = CpHSimulation(..., platform=platform, platformProperties=properties)
```

{func}`~protonica.replica_exchange.replicaPlatform` stops a run with more ranks than GPUs on a node. The example
driver `examples/protein_ph_remd/run_ph_remd.py` uses it, and with `gpusPerNode = 8` set in its `EDIT ME`
block it refuses fewer than eight as well.

Such a check is what turned the wrong launch line below into an error after two seconds instead of a week
on one GPU. The driver's pH ladder needs one value per rank, so its length
is a multiple of eight; for the example's range of −3 to 8, two nodes take
`ladder = [-3 + 11 * i / 15 for i in range(16)]` (0.73 pH units apart) and four nodes the same with
`/ 31` and `range(32)` (0.35 apart). The driver refuses to start when the count does not match.

### The launch line

With `#PBS -T intmpi`, NQSV sets `NQSV_MPIOPTS` to `-machinefile <file>`, and the manual's
`mpirun ${NQSV_MPIOPTS} -np N` is right for a CPU job that uses every core. That file lists each node
with its 76 cores (`gpu0705:76`), and with a machinefile Intel MPI ignores `-ppn`, so
`mpirun ${NQSV_MPIOPTS} -np 32 -ppn 8` on four nodes puts all 32 ranks on the first node; setting
`I_MPI_JOB_RESPECT_PROCESS_PLACEMENT=0` changes nothing. The launch line that works, and the one SQUID's
FAQ recommends for this case, passes the node list instead:

```bash
mpirun -hostfile "$PBS_NODEFILE" -np $((NODES * 8)) -ppn 8 python -m mpi4py run_ph_remd.py
```

`$PBS_NODEFILE` names each node once, `-ppn 8` is honoured, and NQSV's launcher is still used (NQSV
sets it through `I_MPI_HYDRA_BOOTSTRAP_EXEC`, not through `NQSV_MPIOPTS`). Verified on two nodes: the
first form put 16 of 16 ranks on one node, this one 8 and 8. A one-node test cannot tell the two
apart, which is why the test job below takes two. `-m mpi4py` runs the script through `mpi4py`, which ends every rank when one of them fails. Without it the
others would wait for that rank until the job's limit.

### The test job

Both scripts expect the driver and its structure (`run_ph_remd.py` and `3LZT.pdb` from the example, or
your own) in the submission directory, read the number of nodes from the allocation, and start eight
ranks per node. Replace `hpXXXXXX` with your group. The test takes two nodes of the `DBG` queue for
about three minutes. Give it a directory of its own: the driver goes on with a run that it finds.

```bash
#!/bin/bash
#------ 10-minute DBG-class test: 16 short replicas on two nodes, one A100 each ------#
#PBS -q DBG
#PBS --group=hpXXXXXX
#PBS -b 2
#PBS -l gpunum_job=8
#PBS -l elapstim_req=00:10:00
#PBS -T intmpi
#PBS -N phremd_test
#
# DBG: 10 minutes, up to 2 whole GPU nodes, a short wait. Two nodes on purpose: the launch
# line must spread the ranks over the nodes, which a 1-node test cannot check. The run
# itself takes ~3 minutes.

cd "$PBS_O_WORKDIR"
# batch shells may lack the module command
type module >/dev/null 2>&1 || source /etc/profile.d/modules.sh
module load BaseCPU/2026              # Intel MPI 2021.11, the one mpi4py was built against
source ~/.bashrc                      # conda's init block
conda activate protonica
export OMP_NUM_THREADS=1

NODES=$(wc -l < "$PBS_NODEFILE")      # one line per node
NP=$((NODES * 8))
echo "$NODES node(s) x 8 GPUs -> $NP replicas, 8 per node"
nvidia-smi --query-gpu=index,name,driver_version,compute_mode,mig.mode.current --format=csv
python -c "
import openmm as mm
print('OpenMM', mm.__version__, [mm.Platform.getPlatform(i).getName()
                                 for i in range(mm.Platform.getNumPlatforms())])"

# A copy of the driver with sixteen pH values: 0.1 ns of equilibration, 3 minutes in all.
sed -e 's/^ladder = .*/ladder = [-3 + 11 * i \/ 15 for i in range(16)]/' \
    -e 's/^gpusPerNode = .*/gpusPerNode = 8/' \
    -e 's/^equilibrationTime = .*/equilibrationTime = 0.1*nanoseconds/' \
    -e 's/^jobTime = .*/jobTime = 3*minutes/' run_ph_remd.py > run_ph_remd_test.py

# The proof: 8 python processes on 8 DIFFERENT GPUs of this node while it runs, and
# afterwards 16 different "GPU k of <node>" lines, 8 per node (each replica reports its
# GPU and node when it starts).
( sleep 60; echo "=== compute apps at 60 s ==="
  nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv ) &
SECONDS=0
# the launch line of the production job
mpirun -hostfile "$PBS_NODEFILE" -np $NP -ppn 8 \
    python -m mpi4py run_ph_remd_test.py | tee mpirun.out
wait
echo "=== replica -> GPU/node (must be $NP different lines, 8 per node); the run took $SECONDS s ==="
grep -o 'GPU [0-9] of [^ ]*' mpirun.out | sort | uniq -c
```

In its `.o` file, the `compute apps` block must list eight `python` processes with eight different
`gpu_uuid`, and the last block 16 lines, `GPU 0 of gpu0705` to `GPU 7 of gpu0706`, each with a count
of 1. The `.e` file must not contain `ranks on this node`.

### The production job

```bash
#!/bin/bash
#------ pH-REMD with Protonica on SQUID: 8 replicas per node, one A100 each ------#
#PBS -q SQUID
#PBS --group=hpXXXXXX
#PBS -b 4
#PBS -l gpunum_job=8
#PBS -l elapstim_req=120:00:00
#PBS -T intmpi
#PBS -N phremd
#
# The one knob is -b, the number of whole 8-GPU nodes: 1, 2, 3, 4 nodes -> 8, 16, 24, 32
# replicas; the driver's ladder must have that many values. -T intmpi because mpi4py in
# the protonica environment is built against Intel MPI 2021.11 (BaseCPU/2026); launched
# with OpenMPI's mpirun instead, every rank would believe it is rank 0 of 1.

cd "$PBS_O_WORKDIR"
# batch shells may lack the module command
type module >/dev/null 2>&1 || source /etc/profile.d/modules.sh
module load BaseCPU/2026
source ~/.bashrc                      # conda's init block
conda activate protonica
export OMP_NUM_THREADS=1

NODES=$(wc -l < "$PBS_NODEFILE")      # one line per node
NP=$((NODES * 8))
echo "$NODES node(s) x 8 GPUs -> $NP replicas, 8 per node"
nvidia-smi --query-gpu=index,name,driver_version,compute_mode --format=csv

# Not "mpirun ${NQSV_MPIOPTS} ...": with -T intmpi that is "-machinefile <file>" whose
# lines say "gpuNNNN:76" (76 cores per node), and with a machinefile Intel MPI ignores
# -ppn, so on more than one node all the ranks land on the first node. SQUID's FAQ: pass
# $PBS_NODEFILE (one line per node) as -hostfile instead, then -ppn 8 is honoured; NQSV's
# launcher is still used (it is set through I_MPI_HYDRA_BOOTSTRAP*). The driver stops if
# it finds anything but 8 ranks on a node.
mpirun -hostfile "$PBS_NODEFILE" -np $NP -ppn 8 python -m mpi4py run_ph_remd.py
```

The driver stops after its `jobTime`, 20 hours unless it is changed. To go on, submit the same script again from
the same directory: the driver finds the run by its `exchange.log`, continues it, and numbers its files
(`job2_replica_0.pro` and so on).

## Good to know

### Queues

`DBG` gives up to two whole GPU nodes for ten minutes after a wait of minutes to an hour, and is the
one to test in. `SQUID` gives whole GPU nodes, `-b N` of them, for up to 120 hours. `SQUID-S` shares a
node and gives at most four GPUs, so it cannot hold a run of eight replicas per node and is not used
here. A GPU node has eight A100 (40 GB, SXM4), 76 CPU cores and, at the time of writing, driver 590,
which runs the CUDA 13 builds of OpenMM.

### Output files

A request with `-b N` writes `<name>.o<id>` and `<name>.e<id>` into the submission directory, each with
a `job:0000` … `job:000N` section per node. The `.e` file collects stderr, which includes the modules'
loading messages and Python's error messages, so a job that stops at once has its reason there.

### Speed

Lysozyme in a 1 nm octahedron of TIP3P, about 16 000 atoms at a 2 fs step, runs at about 600 ns/day
per replica on one A100 as plain MD, and at about 190 ns/day once the hybrid engine's titration sweeps
run every 0.5 ps, since a sweep's GB evaluations cost about 0.15 s and dominate. The 20 hours of the
example's first job are therefore 116 ns of equilibration and about 120 ns of exchange per replica, on
however many nodes it has, since every replica has its own GPU. Sharing shows as a clean division: two
replicas on one GPU get about 280 ns/day each of plain MD, eight get an eighth.

### When something is off

`N ranks on this node (gpu0705), but gpusPerNode = 8`
: The launch line put more than eight ranks on a node. Use the `-hostfile "$PBS_NODEFILE" … -ppn 8`
  line above; `mpirun ${NQSV_MPIOPTS} … -ppn 8` fails this way on more than one node.

Every replica reports the same pH, or `comm.size` is 1
: `mpi4py` was built against a different MPI than the job launches with. Check
  `MPI.Get_library_version()` in the environment, and `#PBS -T intmpi` together with
  `module load BaseCPU/2026` in the script.

`nvidia-smi` shows every `python` process on one GPU, and the run is eight times too slow
: The script does not ask for a GPU of its own; see {ref}`One replica per GPU <squid-one-replica-per-gpu>`.

`CUDA` is missing from OpenMM's platform list
: The conda OpenMM is built for a CUDA the driver does not support; pin `cuda-version` as above.

The job ends at once and the `.o` file is empty
: Read the `.e` file; the module messages come first, the reason last.

```{seealso}
{doc}`../guide/replica-exchange` for what the exchange does and how to analyze its logs, and
{doc}`../guide/hybrid-solvent` for the engine that the example titrates with.
```

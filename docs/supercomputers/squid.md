# SQUID (The University of Osaka)

SQUID is the supercomputer of the Cybermedia Center at The University of Osaka. Each GPU node has eight NVIDIA
A100 GPUs, and nodes are allocated whole. A pH replica exchange therefore has eight replicas per node, one on
each GPU, and the number of replicas is a multiple of eight.

Everything on this page was checked on the machine in October 2026. The job scripts are the ones that ran at
that time, except for the launch line and the names of the settings of the driver, which were changed in
December. The [pages of the Cybermedia Center](https://www.hpc.cmc.osaka-u.ac.jp/en/) have the current queues,
limits and modules.

## Installation

Build the environment as described in {doc}`../installation`. Then add `mpi4py`, compiled against Intel MPI,
which launches the jobs below:

```bash
git clone https://github.com/SHervoe-Hansen/Protonica.git
cd Protonica
mamba env create -f environment.yml   # OpenMM from conda-forge
conda activate protonica
pip install -e .
module load BaseCPU/2026              # puts mpicc of Intel MPI 2021.11 first in PATH
MPICC=$(which mpicc) pip install --no-binary=mpi4py mpi4py
python -c "from mpi4py import MPI; print(MPI.Get_library_version())"
```

The last line must print `Intel(R) MPI Library 2021.11`. If it names OpenMPI or MPICH, your `mpi4py` was built
against another MPI. The `mpi4py` package of conda is such a build, and `--no-binary=mpi4py` forces the
compilation. Under `#PBS -T intmpi`, every rank of such a build believes that it is rank 0 of 1. All replicas
then run at the same pH and nothing is exchanged, but there is no error message.

The driver of the nodes has to support the CUDA build of OpenMM. Driver 590 works with the CUDA 13 builds. If
conda resolves a build for a CUDA version that is newer than the driver, pin `cuda-version` in `environment.yml`
(13.0 at the time of writing). You can check this without a job, because the front-end nodes have a Quadro RTX
6000:

```bash
python -c "
import openmm as mm
print([mm.Platform.getPlatform(i).getName()
       for i in range(mm.Platform.getNumPlatforms())])"
```

The output must contain `CUDA`. The job scripts below activate the environment with `source ~/.bashrc` followed
by `conda activate protonica`. This uses the block that `conda init` writes into `~/.bashrc`. If your shell is
set up differently, change these two lines.

## Running with the queueing system

The scheduler is NQSV from NEC. `qsub script.sh` submits a request, `qstat` lists your requests, and `qdel <id>`
cancels one. The directives in a script start with `#PBS`. `#PBS -b N` requests `N` whole GPU nodes with eight
A100 each, so a request runs `8 × N` replicas, eight per node.

Two versions of MPI are installed, and both provide an `mpirun`. OpenMPI 4.1 comes with
`module load BaseGPU/2025`, and Intel MPI 2021.11 comes with `module load BaseCPU/2026`. The directive
`#PBS -T intmpi` selects Intel MPI for the job, because `mpi4py` was built against it above.

(squid-one-replica-per-gpu)=
### One replica per GPU

By default, OpenMM runs on GPU 0. The eight ranks on a node then share one A100, and each of them runs at an
eighth of the speed while seven GPUs are idle. Nothing reports this. It has happened on SQUID with 29 replicas
on one GPU. Intel MPI does not set `CUDA_VISIBLE_DEVICES`, so the script has to choose the GPU itself:

```python
from protonica import CpHSimulation, replicaPlatform

platform, properties = replicaPlatform()       # one GPU for each rank on a node
simulation = CpHSimulation(..., platform=platform, platformProperties=properties)
```

{func}`~protonica.replica_exchange.replicaPlatform` stops a run that has more ranks than GPUs on a node. The
example driver `examples/protein_ph_remd/run_ph_remd.py` uses this function. If you set `gpusPerNode = 8` in its
`EDIT ME` block, it also refuses to run with fewer than eight ranks on a node. With such a check, the wrong
launch line below gives an error after two seconds. Without it, the job would run on one GPU for a week.

The pH ladder of the driver needs one value per rank, so its length is a multiple of eight. The eight values of
the example from 1 to 8 need one node. For two nodes, use `ladder = [1 + 7 * i / 15 for i in range(16)]`, in
which the values are 0.47 pH units apart. For four nodes, use the same expression with `/ 31` and `range(32)`,
in which they are 0.23 apart. The driver refuses to start if the numbers do not match.

### The launch line

With `#PBS -T intmpi`, NQSV sets `NQSV_MPIOPTS` to `-machinefile <file>`. The manual gives the line
`mpirun ${NQSV_MPIOPTS} -np N`, which is right for a CPU job that uses every core. The machinefile lists each
node with its 76 cores (`gpu0705:76`), and with a machinefile Intel MPI ignores `-ppn`. On four nodes,
`mpirun ${NQSV_MPIOPTS} -np 32 -ppn 8` therefore puts all 32 ranks on the first node. Setting
`I_MPI_JOB_RESPECT_PROCESS_PLACEMENT=0` does not change this.

The following launch line works. It passes the list of nodes instead, as the FAQ of SQUID recommends for this
case:

```bash
mpirun -hostfile "$PBS_NODEFILE" -np $((NODES * 8)) -ppn 8 python -m mpi4py run_ph_remd.py
```

`$PBS_NODEFILE` names each node once, so Intel MPI follows `-ppn 8`. The launcher of NQSV is still used, because
NQSV sets it with `I_MPI_HYDRA_BOOTSTRAP_EXEC` and not with `NQSV_MPIOPTS`. This was tested on two nodes. The
line with `${NQSV_MPIOPTS}` put all 16 ranks on one node, and this one put 8 on each. A test on one node cannot
show the difference, so the test job below uses two.

The option `-m mpi4py` runs the script through `mpi4py`, which ends every rank when one of them fails. Without
it, the others would wait for that rank until the time limit of the job.

### The test job

Both scripts expect the driver and its structure in the directory from which you submit them. These are
`run_ph_remd.py` and `3LZT.pdb` from the example, or your own files. The scripts read the number of nodes from
the allocation and start eight ranks per node. Replace `hpXXXXXX` with your group. The test takes two nodes of
the `DBG` queue for about three minutes. Run it in a separate directory, because the driver continues any run
that it finds.

```bash
#!/bin/bash
# Short test in DBG: 16 replicas on two nodes, one A100 each
#PBS -q DBG
#PBS --group=hpXXXXXX
#PBS -b 2
#PBS -l gpunum_job=8
#PBS -l elapstim_req=00:10:00
#PBS -T intmpi
#PBS -N phremd_test
#
# The DBG queue gives up to 2 whole GPU nodes for 10 minutes, after a short wait. This
# test uses two nodes, because the launch line must spread the ranks over the nodes and a
# single node cannot show this. The run takes about 3 minutes.

cd "$PBS_O_WORKDIR"
# the module command can be missing in a batch shell
type module >/dev/null 2>&1 || source /etc/profile.d/modules.sh
module load BaseCPU/2026              # Intel MPI 2021.11, used to build mpi4py
source ~/.bashrc                      # conda's init block
conda activate protonica
export OMP_NUM_THREADS=1

NODES=$(wc -l < "$PBS_NODEFILE")      # one line per node
NP=$((NODES * 8))
echo "$NODES node(s) x 8 GPUs -> $NP replicas, 8 per node"
nvidia-smi --format=csv \
    --query-gpu=index,name,driver_version,compute_mode,mig.mode.current
python -c "
import openmm as mm
print('OpenMM', mm.__version__, [mm.Platform.getPlatform(i).getName()
                                 for i in range(mm.Platform.getNumPlatforms())])"

# Make a copy of the driver with sixteen pH values. It equilibrates for 0.1 ns and stops
# after 3 minutes.
sed -e 's/^ladder = .*/ladder = [1 + 7 * i \/ 15 for i in range(16)]/' \
    -e 's/^gpusPerNode = .*/gpusPerNode = 8/' \
    -e 's/^equilibrationTime = .*/equilibrationTime = 0.1*nanoseconds/' \
    -e 's/^jobTime = .*/jobTime = 3*minutes/' run_ph_remd.py > run_ph_remd_test.py

# While the job runs, there must be 8 python processes on 8 different GPUs of this node.
# Every replica reports its GPU and its node when it starts, so at the end there must be
# 16 different lines "GPU k of <node>", 8 for each node.
( sleep 60; echo "=== compute apps at 60 s ==="
  nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv ) &
SECONDS=0
# same launch line as in the production job
mpirun -hostfile "$PBS_NODEFILE" -np $NP -ppn 8 \
    python -m mpi4py run_ph_remd_test.py | tee mpirun.out
wait
echo "=== the GPUs of the replicas: $NP different lines, 8 per node ($SECONDS s) ==="
grep -o 'GPU [0-9] of [^ ]*' mpirun.out | sort | uniq -c
```

Check the two output files of the job. In the `.o` file, the `compute apps` block must list eight `python`
processes with eight different `gpu_uuid`. The last block must have 16 lines, from `GPU 0 of gpu0705` to
`GPU 7 of gpu0706`, each with a count of 1. The `.e` file must not contain `ranks on this node`.

### The production job

```bash
#!/bin/bash
# pH replica exchange with Protonica on SQUID, 8 replicas per node, one A100 each
#PBS -q SQUID
#PBS --group=hpXXXXXX
#PBS -b 4
#PBS -l gpunum_job=8
#PBS -l elapstim_req=120:00:00
#PBS -T intmpi
#PBS -N phremd
#
# Set -b to the number of nodes. Each node has 8 GPUs, so 1, 2, 3 or 4 nodes run 8, 16, 24
# or 32 replicas, and the ladder in the driver must have as many values. "-T intmpi" is
# needed because mpi4py in the protonica environment is built with Intel MPI 2021.11
# (BaseCPU/2026). With the mpirun of OpenMPI, every rank would be rank 0 of 1.

cd "$PBS_O_WORKDIR"
# the module command can be missing in a batch shell
type module >/dev/null 2>&1 || source /etc/profile.d/modules.sh
module load BaseCPU/2026
source ~/.bashrc                      # conda's init block
conda activate protonica
export OMP_NUM_THREADS=1

NODES=$(wc -l < "$PBS_NODEFILE")      # one line per node
NP=$((NODES * 8))
echo "$NODES node(s) x 8 GPUs -> $NP replicas, 8 per node"
nvidia-smi --query-gpu=index,name,driver_version,compute_mode --format=csv

# Do not use "mpirun ${NQSV_MPIOPTS} ...". With -T intmpi this passes a machine file whose
# lines are "gpuNNNN:76", because a node has 76 cores. Intel MPI then ignores -ppn, and
# all ranks start on the first node. The FAQ of SQUID recommends -hostfile with
# $PBS_NODEFILE, which has one line per node. Then -ppn 8 works. The launcher of NQSV is
# still used, because it is set in I_MPI_HYDRA_BOOTSTRAP*. The driver stops if there are
# not exactly 8 ranks on a node.
mpirun -hostfile "$PBS_NODEFILE" -np $NP -ppn 8 python -m mpi4py run_ph_remd.py
```

The driver stops after its `jobTime`, which is 20 hours unless you change it. To continue the run, submit the
same script again from the same directory. The driver finds the run by its `exchange.log`, continues it, and
numbers its files (`job2_replica_0.pro` and so on).

## Good to know

### Queues

- `DBG` gives up to two whole GPU nodes for ten minutes, after a wait of minutes to an hour. Use this queue for
  tests.
- `SQUID` gives `-b N` whole GPU nodes for up to 120 hours.
- `SQUID-S` shares a node and gives at most four GPUs. A run with eight replicas per node does not fit there, so
  this page does not use it.

A GPU node has eight A100 GPUs (40 GB, SXM4) and 76 CPU cores. At the time of writing it has driver 590, which
works with the CUDA 13 builds of OpenMM.

### Output files

A request with `-b N` writes `<name>.o<id>` and `<name>.e<id>` into the submission directory. Each of them has
one section per node, from `job:0000` to `job:000N`. The `.e` file contains stderr, with the messages of the
loaded modules and Python's error messages. If a job stops at once, you find the reason there.

### Speed

Lysozyme in a 1 nm octahedron of TIP3P has about 16,000 atoms. With a step of 2 fs, plain MD runs at about 600
ns/day per replica on one A100. The switches of the example run at nearly this speed. A sweep with its switches
and 10 ps of dynamics should therefore take about as long as on {doc}`Miyabi-G <miyabi-g>`, which is 67 seconds.
This does not depend on the number of nodes, because every replica has its own GPU. With the hybrid engine and a
sweep every 0.5 ps, the same system runs at about 190 ns/day. The GB evaluations of a sweep take about 0.15 s,
which is most of the time.

If replicas share a GPU, they also share its speed. Two replicas on one GPU get about 280 ns/day each of plain
MD, and eight replicas get an eighth each.

### When something goes wrong

`N ranks on this node (gpu0705), but gpusPerNode = 8`
: The launch line put more than eight ranks on a node. Use the line above with `-hostfile "$PBS_NODEFILE"` and
  `-ppn 8`. A line with `mpirun ${NQSV_MPIOPTS}` and `-ppn 8` fails in this way on more than one node.

Every replica reports the same pH, or `comm.size` is 1
: `mpi4py` was built against a different MPI than the one that launches the job. Check
  `MPI.Get_library_version()` in the environment, and `#PBS -T intmpi` together with `module load BaseCPU/2026`
  in the script.

`nvidia-smi` shows every `python` process on one GPU, and the run is eight times too slow
: The script does not select a GPU for each rank (see {ref}`One replica per GPU <squid-one-replica-per-gpu>`).

`CUDA` is missing from OpenMM's platform list, or the error `CUDA_ERROR_UNSUPPORTED_PTX_VERSION`
: The OpenMM from conda was built for a CUDA version that the driver does not support. Pin `cuda-version` as
  described above.

The job ends at once and the `.o` file is empty
: Read the `.e` file. The messages of the modules come first and the reason comes last.

```{seealso}
{doc}`../guide/replica-exchange` explains what the exchange does and how to analyze its logs.
{doc}`../guide/hybrid-solvent` describes the engine of the example.
```

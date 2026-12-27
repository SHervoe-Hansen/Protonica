# Miyabi-G (JCAHPC: The University of Tokyo and University of Tsukuba)

Miyabi is the supercomputer of JCAHPC, run jointly by the Information Technology Center of The
University of Tokyo and the Center for Computational Sciences of the University of Tsukuba, and
offered through HPCI. Its GPU partition, Miyabi-G, has 1,120 nodes with one NVIDIA GH200 Grace
Hopper Superchip each: a 72-core Grace CPU (aarch64, so no x86 binaries) and one H100 GPU with 96
GB, which `nvidia-smi` reports as `NVIDIA GH200 120GB`. Nodes are allocated whole, so a pH replica
exchange run takes one replica per node and the number of replicas equals the number of nodes; a job
of twelve replicas is a job of twelve nodes. Everything on this page was checked on the machine in
November 2026 with a fresh installation. The job scripts are the ones that ran then, but for the launch
line and the names of the driver's settings, which were changed in December. The
Information Technology Center's
[Miyabi service page](https://www.cc.u-tokyo.ac.jp/en/supercomputer/miyabi/service/) has the
current queues, limits and the user's guide, and its
[system specification](https://www.cc.u-tokyo.ac.jp/en/supercomputer/miyabi/system.php) the hardware.

## Installation

The login nodes are Grace CPUs as well, so the environment is built on them and for `linux-aarch64`,
which conda-forge serves OpenMM's CUDA builds for. Home directories have a 50 GB quota; `/work/<group>`
is where the environment and the runs go. If you have no conda yet, install Miniforge there and let it
write its block into `~/.bashrc`, which the job scripts below source:

```bash
cd /work/hpXXXXXX/$USER
curl -L -O https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-aarch64.sh
bash Miniforge3-Linux-aarch64.sh -b -p /work/hpXXXXXX/$USER/miniforge3
/work/hpXXXXXX/$USER/miniforge3/bin/conda init bash    # then open a new shell
```

The repository is private at the time of writing: clone it over SSH with a key registered with your
GitHub account (an HTTPS clone asks for a username and fails on the login node). Then build the
environment as in {doc}`../installation` and add `mpi4py` compiled against HPC-X, the Open MPI the
jobs below are launched with. Its `mpicc` is on the path of every shell, interactive or batch,
through the `nvidia/25.9` and `nv-hpcx/25.9` modules Miyabi loads by default, and it wraps NVIDIA's
`nvc`, which is why `OMPI_CC=gcc` is needed for Python's compiler flags:

```bash
git clone git@github.com:SHervoe-Hansen/Protonica.git
cd Protonica
mamba env create -f environment.yml   # OpenMM from conda-forge, built for CUDA
conda activate protonica
pip install -e .
OMPI_CC=gcc MPICC=$(which mpicc) pip install --no-binary=mpi4py mpi4py
mpirun -n 1 python -c "from mpi4py import MPI; print(MPI.Get_library_version())"
```

The last line must print `Open MPI v4.1.9a1` (HPC-X). It is run under `mpirun` on purpose: on Miyabi
a Python process that imports `mpi4py` outside of `mpirun` dies with `An error occurred in
MPI_Init_thread`, because the singleton initialisation of this Open MPI fails on the login nodes.
That is not a broken installation, just the way to check it. If the line names another MPI, that
`mpi4py` was built against it (conda's own `mpi4py` is such a build; `--no-binary=mpi4py` forces the
compilation), and under `mpirun` every rank believes it is rank 0 of 1.

The test suite runs on the login node, on the CPU, in less than ten minutes. The node is shared, so give OpenMM two
threads, which are enough:

```bash
OPENMM_CPU_THREADS=2 pytest -q -m 'not slow'  # some 2800 tests; the CUDA ones are skipped
```

The login nodes have no GPU, so OpenMM's platform list there is `['Reference', 'CPU']` and the CUDA
check has to run in a job; the test job below prints it. The nodes' driver (615.71.09, in December 2026) is made for CUDA
13.4, and `environment.yml` resolves to the libraries of 13.5 by now. Keep to the driver's version: take the
comment sign from the line `cuda-version<=13.4` in `environment.yml` before the environment is made, or say
`mamba install -n protonica "cuda-version<=13.4"` afterwards. The header of `nvidia-smi` on a node names the version of its driver.

## Running with the queueing system

The scheduler is PBS Pro with a site-specific `qstat`: `qsub script.sh` submits, `qstat` lists your
jobs (the `-u` flag does not exist; `qstat -H` shows finished ones, `qstat --rsc -x` the queues and
their limits, `qstat --limit` your project's, `qstat --nodeuse` how full the machine is), and
`qdel <id>` cancels. Directives start with `#PBS`: `-q` the queue, `-W group_list=hpXXXXXX` the
project, `-l select=N:mpiprocs=1` `N` whole nodes with one MPI process each, `-l walltime=`,
`-j oe` to merge stderr into the output file, and `-N` the name.

(miyabi-one-replica-per-node)=
### One replica per node

With one GPU per node there is no GPU to choose, and the job's shape does the placement: PBS
exports into every job the node list as Open MPI's default hostfile
(`OMPI_MCA_orte_default_hostfile`) and a mapping policy of `mpiprocs` ranks per node
(`OMPI_MCA_rmaps_base_mapping_policy`; a test with `mpiprocs=2` showed `ppr:2:node`), so under
`select=N:mpiprocs=1` a plain `mpirun -n N` starts one rank per node without a hostfile or mapping
option of its own. In the example driver
`examples/protein_ph_remd/run_ph_remd.py`, set

```python
gpusPerNode = 1                       # Miyabi-G: one GH200 per node
```

in its `EDIT ME` block, and the run refuses to start with two ranks on a node (as `mpiprocs=2` would
give). Each rank then uses device 0, the node's only GPU. The driver's `ladder` needs one value
per rank, that is, one per node: the example's twelve values from −3 to 8 take `select=12`, and
`select=24` takes the same range in steps of 0.48, `[-3 + 11 * i / 23 for i in range(24)]`. The
driver stops at once when the count does not match.

(miyabi-launch-line)=
### The launch line

```bash
mpirun -n "$NODES" python -m mpi4py run_ph_remd.py
```

with `NODES=$(wc -l < "$PBS_NODEFILE")`, which has one line per node under `mpiprocs=1` (and two
per node under `mpiprocs=2`, which is how the first symptom below arises). `-m mpi4py` runs the script through `mpi4py`, which ends every rank when one of them fails. Without it the
others would wait for that rank until the job's limit.

The environment of the ranks is the job script's on the first node only. PBS exports
`OMPI_MCA_mca_base_env_list=LD_LIBRARY_PATH;PATH` into every job, and those two variables are what a
rank on another node is given of the script's. The conda environment that the script activates
therefore works on every node, but any other variable that it exports (`PYTHONPATH`,
`OPENMM_CPU_THREADS`, `OMP_NUM_THREADS`) is missing on all nodes but the first. Hand such a variable
on with `env`:

```bash
mpirun -n "$NODES" env OPENMM_CPU_THREADS=8 python -m mpi4py run_ph_remd.py
```

and not with `mpirun -x VAR`, which Open MPI refuses to combine with that list: `mpirun` aborts at
once with `You have attempted to pass environment variables to Open MPI with both the "-x" method
and by setting the MCA parameter "mca_base_env_list"` and an `ORTE_ERROR_LOG` line. On the login
node, where PBS sets nothing, the same `mpirun -x` works, so this is only found out in a job. PBS
also starts the job in `$HOME`, not where `qsub` ran, so the scripts `cd "$PBS_O_WORKDIR"` first.

### The test job

Both scripts expect the driver and its structure (`run_ph_remd.py` and `3LZT.pdb` from the example,
or your own) in the submission directory, read the number of nodes from the allocation, and start one
rank per node. Replace `hpXXXXXX` with your group. The test takes two nodes of the `debug-g` queue for
three minutes. Give it a directory of its own: the driver goes on with a run that it finds.

```bash
#!/bin/bash
#------ 30-minute debug-g test: 2 short replicas on two nodes, one GH200 each ------#
#PBS -q debug-g
#PBS -W group_list=hpXXXXXX
#PBS -l select=2:mpiprocs=1
#PBS -l walltime=00:30:00
#PBS -N phremd_test
#PBS -j oe
#
# debug-g: up to 16 nodes for 30 minutes, a wait of minutes to an hour. Two nodes on
# purpose: the launch line must put one rank on each node, which a 1-node test cannot
# check. The run itself takes ~3 minutes.

cd "$PBS_O_WORKDIR"                   # PBS starts the job in $HOME
source ~/.bashrc                      # conda's init block
conda activate protonica
export UCX_WARN_UNUSED_ENV_VARS=n     # silences a harmless warning of UCX on every rank

NODES=$(wc -l < "$PBS_NODEFILE")      # one line per node with mpiprocs=1
echo "$NODES node(s) x 1 GH200 -> $NODES replicas, one per node:"; cat "$PBS_NODEFILE"
nvidia-smi --query-gpu=index,name,driver_version,compute_mode --format=csv
python -c "
import openmm as mm
print('OpenMM', mm.__version__, [mm.Platform.getPlatform(i).getName()
                                 for i in range(mm.Platform.getNumPlatforms())])"

# A copy of the driver with two pH values and one GPU per node: 0.1 ns of equilibration,
# 3 minutes in all.
sed -e 's/^ladder = .*/ladder = [2, 6]/' \
    -e 's/^gpusPerNode = .*/gpusPerNode = 1/' \
    -e 's/^equilibrationTime = .*/equilibrationTime = 0.1*nanoseconds/' \
    -e 's/^jobTime = .*/jobTime = 3*minutes/' run_ph_remd.py > run_ph_remd_test.py

# The proof: one python process on this node's GPU while it runs, and afterwards one line
# "GPU 0 of <node>" per node, all different (each replica reports its GPU and node when it
# starts).
( sleep 45; echo "=== compute apps on $(hostname) at 45 s ==="
  nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv ) &
SECONDS=0
# the launch line of the production job
mpirun -n "$NODES" python -m mpi4py run_ph_remd_test.py | tee mpirun.out
wait
echo "=== the GPUs of the replicas: $NODES different lines, one per node ($SECONDS s) ==="
grep -o 'GPU 0 of [^ ,]*' mpirun.out | sort | uniq -c
```

In its `.o` file, `$PBS_NODEFILE` must list two different nodes, the `nvidia-smi` line must name the
`GH200` and its driver, the platform list must contain `CUDA`, the `compute apps` block must show one
`python` process, and the last block two lines, `GPU 0 of mgNNNN` for two different nodes, each with
a count of 1; the run takes about three minutes. The file must not contain `ranks on this node` or `finds no
GPU`.

### The production job

```bash
#!/bin/bash
#------ pH-REMD with Protonica on Miyabi-G: one replica per node, one GH200 each ------#
#PBS -q regular-g
#PBS -W group_list=hpXXXXXX
#PBS -l select=12:mpiprocs=1
#PBS -l walltime=48:00:00
#PBS -N phremd
#PBS -j oe
#
# The one knob is select=N, the number of nodes: N nodes -> N replicas, and the driver's
# ladder must have N values, with gpusPerNode = 1. regular-g sorts jobs by size into
# small-g (1-16 nodes), medium-g (17-64) and large-g (65-128), all limited to 48 h. The
# driver stops after its jobTime.

cd "$PBS_O_WORKDIR"                   # PBS starts the job in $HOME
source ~/.bashrc                      # conda's init block
conda activate protonica
export UCX_WARN_UNUSED_ENV_VARS=n

NODES=$(wc -l < "$PBS_NODEFILE")      # one line per node with mpiprocs=1
echo "$NODES node(s) x 1 GH200 -> $NODES replicas"
nvidia-smi --query-gpu=index,name,driver_version --format=csv

# mpiprocs=1 maps one rank per node, so -n $NODES puts one on each. Never add "-x VAR" to
# this line: PBS exports OMPI_MCA_mca_base_env_list into every job, and mpirun aborts when
# the two are mixed. Write "env VAR=value python ..." instead: an export in this script
# reaches the first node only.
mpirun -n "$NODES" python -m mpi4py run_ph_remd.py
```

This script was checked by submitting it unchanged into the debug queue with the queue and limit
overridden on the command line, `qsub -q debug-g -l walltime=00:30:00 phremd.sh`, which `debug-g`
allows for up to 16 nodes: all twelve replicas reported twelve different nodes, and the job was then
cancelled. Jobs with these directives in `regular-g`, of 12 and 24 nodes and up to 46 hours, have run
the group's production.

To go on, submit the same script again from the same directory. The driver finds the run by its
`exchange.log`, continues it, and numbers its files (`job2_replica_0.pro` and so on), so jobs can also be
queued in a chain, `qsub -W depend=afterany:<id> phremd.sh`.

## Good to know

### Queues

| queue | nodes | limit | what for |
|---|---|---|---|
| `debug-g` | 1–16 | 30 min | the test job; waits of minutes to an hour |
| `short-g` | 1–8 | 8 h | short runs |
| `regular-g` → `small-g` | 1–16 | 48 h | production of up to 16 replicas (the busiest queue) |
| `regular-g` → `medium-g` | 17–64 | 48 h | production of 17–64 replicas |
| `regular-g` → `large-g` | 65–128 | 48 h | |
| `regular-g` → `x-large-g` | 129–256 | 24 h | |

Submit to `regular-g`; the size picks the sub-queue, and `qstat` lists the job under it. `qstat
--rsc -x` prints these limits as they stand, and `qstat --limit` how many jobs and nodes the project
may have at once. A job's cost is one token per node-hour (`qstat` shows them next to each job: a
12-node run of 1.12 h cost 13.4), so a 24-replica day costs 576 tokens. Ask for the queue's full
walltime and let the driver's own `jobTime` end the run: the projected start time `qstat` prints in
parentheses is pessimistic (jobs projected 15 h ahead have started after 4–6 h), and a run killed at
the walltime loses what it made since it last saved its restart files, up to an hour. The header of
`qstat` names the next scheduled stop of the machine; plan the walltime around it.

### Output files

With `-j oe`, the job writes one file, `<name>.o<id>`, into the directory `qsub` ran in, with stderr
merged into it; it is visible while the job runs. Without `-j oe` there is also `<name>.e<id>`.
Python's own output appears line by line because the drivers print with `flush=True`. The replica
logs (`job1_replica_<rank>.pro`) go wherever the driver writes them, that is, the
submission directory for the example.

### Speed

Lysozyme in a 1 nm octahedron of TIP3P, about 16,000 atoms at a 2 fs step, runs at about 550 ns/day
per replica on one GH200 as plain MD, and at about 240 ns/day once the hybrid engine's titration
sweeps run every 0.5 ps, so the example's defaults (116 ns of equilibration, 150 ns of exchange per
replica) take about 20 hours. A larger system shows where the time goes: a 94,000-atom insulin fibril
layer with 22 titrating sites runs at 306 ns/day as plain MD and at 93 ns/day (12 replicas) or 87
ns/day (24 replicas) in pH-REMD. Of each 0.5 ps cycle, 141 ms is MD, about 130 ms the titration
sweep, and the rest waiting at the swap for the replica that accepted the most moves that cycle; the
wait grows slowly with the number of replicas (6 % from 12 to 24), and `exchangeInterval` in
{class}`~protonica.replica_exchange.PHReplicaExchange`, which makes the rounds of swaps rarer than
the sweeps, is the knob that reduces it.

### When something is off

`mpirun` aborts at once with `You have attempted to pass environment variables to Open MPI with both the "-x" method and by setting the MCA parameter "mca_base_env_list"`
: The launch line has `-x VAR`, which PBS's `OMPI_MCA_mca_base_env_list` rules out inside a job.
  Write `env VAR=value python …` after `mpirun -n "$NODES"` instead; see
  {ref}`The launch line <miyabi-launch-line>`.

`An error occurred in MPI_Init_thread` from a plain `python` on the login node
: `mpi4py` cannot initialise as a singleton here. Run the check (and anything that imports
  `mpi4py`) under `mpirun -n 1`.

Every replica reports the same pH, or `comm.size` is 1
: `mpi4py` was built against another MPI than HPC-X. Rebuild it with `OMPI_CC=gcc MPICC=$(which
  mpicc) pip install --no-binary=mpi4py mpi4py` and check `MPI.Get_library_version()` under `mpirun`.

`2 ranks on this node (mgNNNN), but gpusPerNode = 1: start 1 ranks per node`
: The job asked for `mpiprocs=2`: `$PBS_NODEFILE` then lists each node twice, `NODES` is doubled,
  and PBS maps two ranks per node. With one GPU per node it must be `select=N:mpiprocs=1`.

`Launch one MPI rank per pH value: mpirun -n 12 python -m mpi4py run_ph_remd.py`
: `select=N` and the length of `ladder` differ; `NODES` is read from the allocation, so change the
  ladder or `select`.

`OpenMM finds no GPU, so the replicas run on the CPU`, or `CUDA` is missing from the platform list
: On the login node that is normal (no GPU). In a job, the conda OpenMM is built for a CUDA the
  driver does not support; pin `cuda-version` as above.

`No such file or directory: '3LZT.pdb'`
: The script did not `cd "$PBS_O_WORKDIR"`; PBS starts every job in `$HOME`.

`qstat: error: unrecognized arguments: -u`
: The site's `qstat` has its own flags; plain `qstat` lists your jobs, `qstat -H` the finished ones.

`UCX  WARN  unused environment variable: UCX_CUDA_IPC_ENABLE_MNNVL`, once per rank
: Harmless; `export UCX_WARN_UNUSED_ENV_VARS=n` in the script removes it.

```{seealso}
{doc}`../guide/replica-exchange` for what the exchange does and how to analyze its logs, and
{doc}`../guide/hybrid-solvent` for the engine that the example titrates with.
```

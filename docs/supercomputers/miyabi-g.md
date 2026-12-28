# Miyabi-G (JCAHPC: The University of Tokyo and University of Tsukuba)

Miyabi is the supercomputer of JCAHPC. It is run jointly by the Information Technology Center of The University
of Tokyo and the Center for Computational Sciences of the University of Tsukuba, and it is available through
HPCI. Its GPU partition, Miyabi-G, has 1120 nodes with one NVIDIA GH200 Grace Hopper Superchip each. This chip
combines a 72-core Grace CPU and one H100 GPU with 96 GB. The CPU is an aarch64 processor, so x86 binaries do
not work. `nvidia-smi` reports the GPU as `NVIDIA GH200 120GB`.

Nodes are allocated whole. A pH replica exchange therefore has one replica per node, and the number of replicas
is equal to the number of nodes. A job with eight replicas needs eight nodes.

Everything on this page was checked on the machine in November 2026 with a fresh installation. The job scripts
are the ones that ran at that time, except for the launch line and the names of the settings of the driver,
which were changed in December. The [Miyabi service
page](https://www.cc.u-tokyo.ac.jp/en/supercomputer/miyabi/service/) of the Information Technology Center has
the current queues, the limits and the user's guide. The hardware is described in its [system
specification](https://www.cc.u-tokyo.ac.jp/en/supercomputer/miyabi/system.php).

## Installation

The login nodes have Grace CPUs as well, so you can build the environment there. The platform is
`linux-aarch64`, for which conda-forge provides CUDA builds of OpenMM. Home directories have a quota of 50 GB.
Put the environment and the runs into `/work/<group>` instead. If you do not have conda yet, install Miniforge
there and let it write its block into `~/.bashrc`, which the job scripts below read:

```bash
cd /work/hpXXXXXX/$USER
curl -L -O https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-aarch64.sh
bash Miniforge3-Linux-aarch64.sh -b -p /work/hpXXXXXX/$USER/miniforge3
/work/hpXXXXXX/$USER/miniforge3/bin/conda init bash    # then open a new shell
```

The repository is private at the time of writing. Clone it over SSH with a key that is registered with your
GitHub account. An HTTPS clone asks for a username and fails on the login node.

Then build the environment as described in {doc}`../installation` and add `mpi4py`. It has to be compiled
against HPC-X, the Open MPI that launches the jobs below. The `mpicc` of HPC-X is on the path of every shell,
interactive or batch, because Miyabi loads the modules `nvidia/25.9` and `nv-hpcx/25.9` by default. It is a
wrapper for NVIDIA's compiler `nvc`, so you need `OMPI_CC=gcc` for Python's compiler flags:

```bash
git clone git@github.com:SHervoe-Hansen/Protonica.git
cd Protonica
mamba env create -f environment.yml   # OpenMM from conda-forge, built for CUDA
conda activate protonica
pip install -e .
OMPI_CC=gcc MPICC=$(which mpicc) pip install --no-binary=mpi4py mpi4py
mpirun -n 1 python -c "from mpi4py import MPI; print(MPI.Get_library_version())"
```

The last line must print `Open MPI v4.1.9a1` (HPC-X). It uses `mpirun` on purpose. On Miyabi, a Python process
that imports `mpi4py` without `mpirun` dies with `An error occurred in MPI_Init_thread`, because the singleton
initialization of this Open MPI fails on the login nodes. This does not mean that the installation is broken. It
only means that you have to run the check under `mpirun`.

If the line names another MPI, your `mpi4py` was built against that one. The `mpi4py` package of conda is such a
build, and `--no-binary=mpi4py` forces the compilation. Under `mpirun`, every rank would then believe that it is
rank 0 of 1.

The test suite runs on the login node, on the CPU, in less than ten minutes. The node is shared, so give OpenMM
two threads, which are enough:

```bash
OPENMM_CPU_THREADS=2 pytest -q -m 'not slow'  # about 2800 tests, without those for CUDA
```

The login nodes have no GPU, so OpenMM's platform list there is `['Reference', 'CPU']`. The CUDA check has
to run in a job, and the test job below prints its result.

The driver of the nodes (615.71.09 in December 2026) is made for CUDA 13.4, but `environment.yml` resolves to
the libraries of 13.5 by now. With these libraries, OpenMM stops with the error
`CUDA_ERROR_UNSUPPORTED_PTX_VERSION`, so stay with the version of the driver. To do this, remove the comment
sign from the line `cuda-version<=13.4` in `environment.yml` before you create the environment. You can also run
`mamba install -n protonica "cuda-version<=13.4"` afterwards. On a node, the header of `nvidia-smi` shows the
version of its driver.

With the libraries of 13.4, all tests for the GPU passed on the nodes, with OpenMM 8.4, 8.5 and 8.6. We
recommend OpenMM 8.6, because it runs the dynamics of lysozyme 8 % faster than the older versions.

## Running with the queueing system

The scheduler is PBS Pro with a `qstat` that is specific to this site:

- `qsub script.sh` submits a job.
- `qstat` lists your jobs. It has no `-u` flag. `qstat -H` shows the finished jobs, `qstat --rsc -x` the queues
  and their limits, `qstat --limit` the limits of your project, and `qstat --nodeuse` how full the machine is.
- `qdel <id>` cancels a job.

The directives in a script start with `#PBS`:

- `-q` is the queue.
- `-W group_list=hpXXXXXX` is the project.
- `-l select=N:mpiprocs=1` requests `N` whole nodes with one MPI process each.
- `-l walltime=` is the time limit.
- `-j oe` merges stderr into the output file.
- `-N` is the name of the job.

(miyabi-one-replica-per-node)=
### One replica per node

With one GPU per node, there is no GPU to choose, and the shape of the job places the replicas. PBS exports two
settings for Open MPI into every job. One is the list of nodes as the default hostfile
(`OMPI_MCA_orte_default_hostfile`). The other is a mapping policy with `mpiprocs` ranks per node
(`OMPI_MCA_rmaps_base_mapping_policy`), and a test with `mpiprocs=2` showed `ppr:2:node`. With
`select=N:mpiprocs=1`, a plain `mpirun -n N` therefore starts one rank per node. You do not need a hostfile or a
mapping option.

In the `EDIT ME` block of the example driver `examples/protein_ph_remd/run_ph_remd.py`, set

```python
gpusPerNode = 1                       # Miyabi-G: one GH200 per node
```

The run then refuses to start if there are two ranks on a node, as with `mpiprocs=2`. Each rank uses device 0,
the only GPU of its node.

The `ladder` of the driver needs one value per rank, which is one per node. The eight values of the example from
1 to 8 need `select=8`. With `select=16` you can cover the same range in steps of 0.47, with
`[1 + 7 * i / 15 for i in range(16)]`. The driver stops at once if the numbers do not match.

(miyabi-launch-line)=
### The launch line

```bash
mpirun -n "$NODES" python -m mpi4py run_ph_remd.py
```

The number of nodes comes from `NODES=$(wc -l < "$PBS_NODEFILE")`. This file has one line per node with
`mpiprocs=1`. With `mpiprocs=2` it has two lines per node, which causes the error `2 ranks on this node` in the
list at the end of this page. The option `-m mpi4py` runs the script through `mpi4py`, which ends every rank
when one of them fails. Without it, the others would wait for that rank until the time limit of the job.

Only the ranks on the first node have the full environment of the job script. PBS exports
`OMPI_MCA_mca_base_env_list=LD_LIBRARY_PATH;PATH` into every job, and a rank on another node gets only these two
variables from the script. The conda environment that the script activates therefore works on every node. Any
other variable that the script exports (`PYTHONPATH`, `OPENMM_CPU_THREADS`, `OMP_NUM_THREADS`) is missing on all
nodes except the first. Pass such a variable on with `env`:

```bash
mpirun -n "$NODES" env OPENMM_CPU_THREADS=8 python -m mpi4py run_ph_remd.py
```

Do not use `mpirun -x VAR` for this, because Open MPI refuses to combine it with that list. `mpirun` then aborts
at once with `You have attempted to pass environment variables to Open MPI with both the "-x" method and by
setting the MCA parameter "mca_base_env_list"` and an `ORTE_ERROR_LOG` line. On the login node, where PBS sets
nothing, the same `mpirun -x` works, so you notice the problem only in a job.

PBS also starts the job in `$HOME`, and not in the directory where you ran `qsub`. For this reason the scripts
first run `cd "$PBS_O_WORKDIR"`.

### The test job

Both scripts expect the driver and its structure in the directory from which you submit them. These are
`run_ph_remd.py` and `3LZT.pdb` from the example, or your own files. The scripts read the number of nodes from
the allocation and start one rank per node. Replace `hpXXXXXX` with your group. The test takes two nodes of the
`debug-g` queue for three minutes. Run it in a separate directory, because the driver continues any run that it
finds.

```bash
#!/bin/bash
# Short test in debug-g: 2 replicas on two nodes, one GH200 each
#PBS -q debug-g
#PBS -W group_list=hpXXXXXX
#PBS -l select=2:mpiprocs=1
#PBS -l walltime=00:30:00
#PBS -N phremd_test
#PBS -j oe
#
# The debug-g queue gives up to 16 nodes for 30 minutes, after a wait of minutes to an
# hour. This test uses two nodes, because the launch line must put one rank on each node
# and a single node cannot show this. The run takes about 3 minutes.

cd "$PBS_O_WORKDIR"                   # PBS starts the job in $HOME
source ~/.bashrc                      # conda's init block
conda activate protonica
export UCX_WARN_UNUSED_ENV_VARS=n     # turns off a harmless warning of UCX

NODES=$(wc -l < "$PBS_NODEFILE")      # one line per node with mpiprocs=1
echo "$NODES node(s) x 1 GH200 -> $NODES replicas, one per node:"; cat "$PBS_NODEFILE"
nvidia-smi --query-gpu=index,name,driver_version,compute_mode --format=csv
python -c "
import openmm as mm
print('OpenMM', mm.__version__, [mm.Platform.getPlatform(i).getName()
                                 for i in range(mm.Platform.getNumPlatforms())])"

# Make a copy of the driver with two pH values and one GPU per node. It equilibrates for
# 0.1 ns and stops after 3 minutes.
sed -e 's/^ladder = .*/ladder = [2, 6]/' \
    -e 's/^gpusPerNode = .*/gpusPerNode = 1/' \
    -e 's/^equilibrationTime = .*/equilibrationTime = 0.1*nanoseconds/' \
    -e 's/^jobTime = .*/jobTime = 3*minutes/' run_ph_remd.py > run_ph_remd_test.py

# While the job runs, there must be one python process on the GPU of this node. Every
# replica reports its GPU and its node when it starts, so at the end there must be one
# line "GPU 0 of <node>" for each node.
( sleep 45; echo "=== compute apps on $(hostname) at 45 s ==="
  nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv ) &
SECONDS=0
# same launch line as in the production job
mpirun -n "$NODES" python -m mpi4py run_ph_remd_test.py | tee mpirun.out
wait
echo "=== the GPUs of the replicas: $NODES different lines, one per node ($SECONDS s) ==="
grep -o 'GPU 0 of [^ ,]*' mpirun.out | sort | uniq -c
```

Check the `.o` file of the job:

- `$PBS_NODEFILE` lists two different nodes.
- The `nvidia-smi` line names the `GH200` and its driver.
- The platform list contains `CUDA`.
- The `compute apps` block shows one `python` process.
- The last block has two lines, `GPU 0 of mgNNNN` for two different nodes, each with a count of 1.

The file must not contain `ranks on this node` or `finds no GPU`. The run takes about three minutes.

### The production job

```bash
#!/bin/bash
# pH replica exchange with Protonica on Miyabi-G, one replica and one GH200 per node
#PBS -q regular-g
#PBS -W group_list=hpXXXXXX
#PBS -l select=8:mpiprocs=1
#PBS -l walltime=48:00:00
#PBS -N phremd
#PBS -j oe
#
# Set select=N to the number of replicas, because every replica gets one node. The ladder
# in the driver must have N values, and gpusPerNode must be 1. The regular-g queue sorts
# the jobs by size into small-g (1-16 nodes), medium-g (17-64) and large-g (65-128). All
# of them have a limit of 48 h. The driver stops after its jobTime.

cd "$PBS_O_WORKDIR"                   # PBS starts the job in $HOME
source ~/.bashrc                      # conda's init block
conda activate protonica
export UCX_WARN_UNUSED_ENV_VARS=n

NODES=$(wc -l < "$PBS_NODEFILE")      # one line per node with mpiprocs=1
echo "$NODES node(s) x 1 GH200 -> $NODES replicas"
nvidia-smi --query-gpu=index,name,driver_version --format=csv

# With mpiprocs=1, "-n $NODES" puts one rank on each node. Do not add "-x VAR" to this
# line. PBS sets OMPI_MCA_mca_base_env_list in every job, and mpirun stops with an error
# if both are used. An export in this script only reaches the first node, so write
# "env VAR=value python ..." to set a variable for all ranks.
mpirun -n "$NODES" python -m mpi4py run_ph_remd.py
```

You can check the script by submitting it unchanged to the debug queue, with another queue and time limit on the
command line: `qsub -q debug-g -l walltime=00:30:00 phremd.sh`. The `debug-g` queue allows this for up to 16
nodes. In our test with twelve nodes, the twelve replicas reported twelve different nodes. The developers have
used jobs with these directives for production in `regular-g`, with 8, 12 and 24 nodes and up to 46 hours.

To continue a run, submit the same script again from the same directory. The driver finds the run by its
`exchange.log`, continues it, and numbers its files (`job2_replica_0.pro` and so on). You can therefore also
queue several jobs in a chain, with `qsub -W depend=afterany:<id> phremd.sh`.

## Good to know

### Queues

| queue | submit to | nodes | limit | use it for |
|---|---|---|---|---|
| `debug-g` | `debug-g` | 1-16 | 30 min | the test job, after a wait of minutes to an hour |
| `short-g` | `short-g` | 1-8 | 8 h | short runs |
| `small-g` | `regular-g` | 1-16 | 48 h | production with up to 16 replicas (the busiest queue) |
| `medium-g` | `regular-g` | 17-64 | 48 h | production with 17-64 replicas |
| `large-g` | `regular-g` | 65-128 | 48 h | |
| `x-large-g` | `regular-g` | 129-256 | 24 h | |

If you submit to `regular-g`, the size of the job selects the sub-queue, and `qstat` lists the job there.
`qstat --rsc -x` prints the current limits. `qstat --limit` shows how many jobs and nodes the project can have
at once.

A job costs one token per node-hour, and `qstat` shows the tokens next to each job. For example, a run of 1.12 h
on 12 nodes cost 13.4 tokens. A day with 24 replicas costs 576 tokens.

Request the full walltime of the queue and let the `jobTime` of the driver end the run. There are two reasons
for this. The projected start time that `qstat` prints in parentheses is pessimistic, and jobs that were
projected 15 h ahead have started after 4 to 6 h. In addition, a run that is killed at the walltime loses
everything since it last saved its restart files, which can be up to an hour. The header of `qstat` shows the
next scheduled stop of the machine. Plan the walltime around it.

### Output files

With `-j oe`, the job writes one file, `<name>.o<id>`, into the directory where you ran `qsub`. It also contains
stderr, and you can read it while the job runs. Without `-j oe` there is also a file `<name>.e<id>`. The output
of Python appears line by line, because the drivers print with `flush=True`. The logs of the replicas
(`job1_replica_<rank>.pro`) are in the directory into which the driver writes them. For the example, this is the
submission directory.

### Speed

Lysozyme in a 1 nm octahedron of TIP3P has about 16,000 atoms. With a step of 2 fs, plain MD runs at about 550
ns/day per replica on one GH200. In the example, a sweep contains about seven switches of 40 ps, and 10 ps of
dynamics follow it. All replicas wait for the one with the most switches, so this takes about 67 seconds. The 12
hours of a job are therefore enough for about 620 sweeps.

With the hybrid engine and a sweep every 0.5 ps, the same system runs at about 240 ns/day. A larger system shows
where the time goes. A layer of an insulin fibril with 94,000 atoms and 22 titrating sites runs at 306 ns/day as
plain MD. In pH-REMD with the hybrid engine it runs at 93 ns/day with 12 replicas and at 87 ns/day with 24
replicas. In each cycle of 0.5 ps, the MD takes 141 ms and the titration sweep about 130 ms. The rest is the
time that the replicas wait at the swap for the one that accepted the most moves in this cycle. This wait grows
slowly with the number of replicas (6 % from 12 to 24). You can reduce it with the `exchangeInterval` of
{class}`~protonica.replica_exchange.PHReplicaExchange`, which makes the rounds of swaps less frequent than the
sweeps.

### When something goes wrong

`mpirun` aborts at once with
`You have attempted to pass environment variables to Open MPI with both the "-x" method and by setting the MCA parameter "mca_base_env_list"`
: The launch line contains `-x VAR`, which does not work inside a job because PBS sets
  `OMPI_MCA_mca_base_env_list`. Write `env VAR=value python ...` after `mpirun -n "$NODES"` instead (see
  {ref}`The launch line <miyabi-launch-line>`).

`An error occurred in MPI_Init_thread` from a plain `python` on the login node
: `mpi4py` cannot initialize as a singleton here. Run the check, and anything else that imports `mpi4py`, under
  `mpirun -n 1`.

Every replica reports the same pH, or `comm.size` is 1
: `mpi4py` was built against an MPI other than HPC-X. Rebuild it with
  `OMPI_CC=gcc MPICC=$(which mpicc) pip install --no-binary=mpi4py mpi4py` and check `MPI.Get_library_version()`
  under `mpirun`.

`2 ranks on this node (mgNNNN), but gpusPerNode = 1. Start 1 ranks per node`
: The job requested `mpiprocs=2`. `$PBS_NODEFILE` then lists each node twice, `NODES` is doubled, and PBS maps
  two ranks to each node. With one GPU per node, the request must be `select=N:mpiprocs=1`.

`Launch one MPI rank per pH value: mpirun -n 8 python -m mpi4py run_ph_remd.py`
: `select=N` and the length of `ladder` are different. `NODES` is read from the allocation, so change the ladder
  or `select`.

`CUDA_ERROR_UNSUPPORTED_PTX_VERSION`
: The CUDA libraries are newer than the driver. Pin `cuda-version` as described above.

`OpenMM finds no GPU, so the replicas run on the CPU`, or `CUDA` is missing from the platform list
: On the login node this is normal, because it has no GPU. In a job, the reason can be a build of OpenMM without
  CUDA, which conda sometimes chooses. `conda list cuda-nvrtc` then shows no package. Ask for another version of
  Python or OpenMM, for example with `mamba install "python=3.14" "openmm=8.6.1"`.

`No such file or directory: '3LZT.pdb'`
: The script did not run `cd "$PBS_O_WORKDIR"`. PBS starts every job in `$HOME`.

`qstat: error: unrecognized arguments: -u`
: The `qstat` of this site has its own flags. Plain `qstat` lists your jobs, and `qstat -H` lists the finished
  ones.

`UCX  WARN  unused environment variable: UCX_CUDA_IPC_ENABLE_MNNVL`, once per rank
: This is harmless. The line `export UCX_WARN_UNUSED_ENV_VARS=n` in the script removes the warning.

```{seealso}
{doc}`../guide/replica-exchange` explains what the exchange does and how to analyze its logs.
{doc}`../guide/hybrid-solvent` describes the engine of the example.
```

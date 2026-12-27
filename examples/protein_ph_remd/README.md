# Protein titration by pH replica exchange

*A Protonica example ([more examples](../README.md)).*

This example titrates hen egg-white lysozyme from pH −3 to 8 in one run with pH replica exchange. The setup
follows Swails, York and Roitberg, who used Amber (*J. Chem. Theory Comput.* 2014, **10**, 1341):

- The structure is PDB [3LZT](3LZT.pdb).
- The seven Asp, the two Glu and His 15 titrate.
- The solvent is TIP3P water with Na⁺ and Cl⁻ ions, in a truncated octahedron.
- The titration uses the hybrid explicit/GB engine.

Twelve replicas run at the same time. Each of them has its own pH value and its own MPI rank with one GPU.
Between the titration sweeps, replicas at neighboring pH values try to swap their pH. A conformation that was
reached at one pH therefore also contributes to the sampling at the others.

This keeps the titration curves of coupled sites smooth, for example those of the catalytic pair Glu 35 and
Asp 52. With an independent run at each pH, every run would stay in the conformation in which it started.

## Running it

[`run_ph_remd.py`](run_ph_remd.py) needs `mpi4py`, built against the MPI of your cluster (see the installation
notes in the README of the repository). Start one rank for each pH value. Run the script through `mpi4py`, so
that an error on one rank ends all of them:

```bash
mpirun -n 12 python -m mpi4py run_ph_remd.py
```

For example, in a PBS job on twelve nodes with one GPU each:

```bash
#PBS -l select=12:mpiprocs=1
#PBS -l walltime=21:00:00
cd $PBS_O_WORKDIR
mpirun -n 12 python -m mpi4py run_ph_remd.py
```

If the nodes have several GPUs, the ranks on a node take its GPUs in turn (`replicaPlatform()`). If the launcher
already gives each rank its own GPU through `CUDA_VISIBLE_DEVICES`, the rank uses that one. The run stops if a
node with several GPUs has more ranks than GPUs. If you set `gpusPerNode` to the number of GPUs of a node, it
also stops if there are fewer ranks than GPUs. The *Supercomputers* pages of the documentation
(`docs/supercomputers/`) contain job scripts that were tested on specific machines.

The settings that you may want to change are at the top of the script. They are the pH ladder, the residues that
titrate, the duration of a job, and the length of the equilibration in the first job. A job stops by itself
after `jobTime`, which is 20 hours. On GH200 GPUs, this is enough for 116 ns of equilibration and about 150 ns
of exchange for every replica. The equilibration has to fit into the first job. For a first test, use a tenth of
both times.

**To continue a run**, submit the same script again in the same folder. It recognizes the run by its
`exchange.log`, loads the restart files, and continues where the last job stopped. If that job was killed, the
script continues from the files that were saved last, at most one hour before. The rounds after that point are
run again. To start a new run, use another folder.

The run writes the following files. `<rank>` goes from 0 to 11, and `<job>` is the number of the job, starting
at 1.

| file | contents |
|------|---------------|
| `job<job>_replica_<rank>.pro` | The protonation states at every titration sweep. |
| `job<job>_replica_<rank>.xtc` | A frame every `frameInterval` steps (100 ps). |
| `job<job>_replica_<rank>.frames.pro` | The step, pH and protonation states of each frame. |
| `exchange.log` | The pH of every replica after each round of swaps, for all jobs. |
| `solvated.pdb` | The solvated system, which you need to load the trajectories. |
| `replica_<rank>.chk` | The checkpoint that the next job loads. |

The coordinates of a replica form one continuous trajectory, but its pH changes with every accepted swap. The
files of a replica therefore contain data from all pH values that it visited. Every record and every frame is
stored with its pH, and the commands below use this to sort them.

## Analyzing it

```bash
protonica analyze "job*_replica_*.pro" --out-prefix hewl
```

This command groups the records into one time series for each pH and fits a Hill curve to every site. It prints
a table of the pKa values and writes `hewl_titration.csv` and `hewl_pka.json`. If matplotlib is installed, it
also draws `hewl_titration_curves.png`.

To look at the structures at one pH, sort the frames of the twelve trajectories of a job by pH:

```bash
protonica demux "job1_replica_*.xtc" --out-prefix job1_pH_
```

This writes one trajectory for each pH, from `job1_pH_-3.0.xtc` to `job1_pH_8.0.xtc`. Each trajectory has a
frame log `job1_pH_<value>.frames.pro` with the protonation states of its frames. The frames are copied as they
are, so nothing is lost by compressing them a second time. Load the trajectories with `solvated.pdb` as the
topology.

The exchange log shows how well the replicas moved along the ladder:

```bash
protonica exchanges exchange.log
```

This command prints the swap acceptance of every pair of neighbors. It also prints how many round trips each
replica made from one end of the ladder to the other and back. The page on replica exchange in the user guide
(`docs/guide/replica-exchange.md`) describes both commands, and it explains what is needed to continue a run.

## What to expect

With the default settings, the fitted pKa values have an RMSE of about 1.1 compared with experiment. Swails et
al. obtained 0.9 with Amber. Every replica visits the whole pH ladder.

| site    | Protonica | Swails et al. | experiment |
|---------|-----------|---------------|------------|
| Glu 7   | 2.9       | 3.4           | 2.6        |
| His 15  | 6.6       | 6.4           | 5.5        |
| Asp 18  | 2.6       | 2.8           | 2.8        |
| Glu 35  | 5.9       | 6.3           | 6.1        |
| Asp 48  | 2.0       | 2.3           | 1.4        |
| Asp 52  | 1.7       | 2.2           | 3.6        |
| Asp 66  | 2.4       | 1.9           | 1.2        |
| Asp 87  | 1.7       | 2.0           | 2.2        |
| Asp 101 | 4.0       | 4.4           | 4.5        |
| Asp 119 | 1.3       | 1.5           | 3.5        |

The largest errors are those of Asp 52 and Asp 119, which are too acidic, and of His 15, which is too basic. The
results of Amber have the same errors. They therefore come from the force field and the GB model and not from
the sampling. The experimental values were measured by NMR (Webb et al., *Proteins* 2011, **79**, 685).

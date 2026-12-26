# Protein titration by pH replica exchange

*A Protonica example ([more examples](../README.md)).*

Titrates hen egg-white lysozyme over pH −3 to 8 in one coupled run, set up as Swails, York and Roitberg
did with Amber (*J. Chem. Theory Comput.* 2014, **10**, 1341): PDB [3LZT](3LZT.pdb); its seven Asp, two
Glu and His 15 titrate; TIP3P in a truncated octahedron with Na⁺/Cl⁻; the hybrid explicit/GB engine.

Twelve replicas run, one per pH value and one per MPI rank (one GPU each). Between titration sweeps,
replicas at neighbouring pH try to swap their pH, so a conformation reached at one pH carries its
sampling to the others. That is what keeps the titration curves of coupled sites, such as the
catalytic Glu 35 / Asp 52 pair, smooth where independent runs at each pH stay stuck in whichever
conformation they started in.

## Running it

[`run_ph_remd.py`](run_ph_remd.py) needs `mpi4py` built against your cluster's MPI (see the
installation notes in the top-level README). Launch one rank per pH value, through `mpi4py`, so that an
error on one rank ends all of them:

```bash
mpirun -n 12 python -m mpi4py run_ph_remd.py
```

For example, in a PBS job on twelve single-GPU nodes:

```bash
#PBS -l select=12:mpiprocs=1
#PBS -l walltime=21:00:00
cd $PBS_O_WORKDIR
mpirun -n 12 python -m mpi4py run_ph_remd.py
```

On nodes with several GPUs, the ranks on a node take its GPUs in turn (`replicaPlatform()`), unless the
launcher shows each rank a GPU of its own through `CUDA_VISIBLE_DEVICES`, and a run with more ranks than
GPUs on a node stops. Set `gpusPerNode` to the node's GPU count and it refuses fewer as well. The
documentation's *Supercomputers* pages (`docs/supercomputers/`) hold job scripts tested on specific
machines.

The settings at the top of the script (the pH ladder, which residues titrate, how long a job runs and how much
of the first one is equilibration) are the ones to edit. A job stops by itself after `jobTime`, 20 hours. On GH200
GPUs, that is 116 ns of equilibration and about 150 ns of exchange for every replica. The equilibration has to fit
into the first job. For a first try, take a tenth of both times.

**To go on**, submit the same script again in the same folder. It finds the run by its `exchange.log`, loads the
restart files, and continues where the last job stopped. If that job was killed, it continues from the files saved
last, which are at most an hour older, and makes the rounds since then again. To start afresh, use another folder.

The run writes, with `<rank>` from 0 to 11 and `<job>` counting the jobs from 1:

| file | what it holds |
|------|---------------|
| `job<job>_replica_<rank>.pro` | The protonation states at every titration sweep. |
| `job<job>_replica_<rank>.xtc` | A frame every `frameInterval` steps (100 ps). |
| `job<job>_replica_<rank>.frames.pro` | The step, pH and protonation states of each frame. |
| `exchange.log` | Which replica held which pH after every round of swaps, for all jobs. |
| `solvated.pdb` | The solvated system, to load the trajectories with. |
| `replica_<rank>.chk` | The checkpoint that the next job loads. |

A replica follows its own trajectory while its pH changes with every accepted swap, so each of its
files is a mixture of all the pH values it visited. Every record and every frame notes the pH it was
sampled at, and the steps below sort by it.

## Analysing it

```bash
protonica analyze "job*_replica_*.pro" --out-prefix hewl
```

This regroups the records by pH into one time series per pH, fits a Hill curve to every site, prints the
pKa table, and writes `hewl_titration.csv`, `hewl_pka.json` and, with matplotlib,
`hewl_titration_curves.png`.

To look at the structures sampled at one pH, sort the frames of a job's twelve trajectories by pH:

```bash
protonica demux "job1_replica_*.xtc" --out-prefix job1_pH_
```

This writes one trajectory for each pH, `job1_pH_-3.0.xtc` to `job1_pH_8.0.xtc`, each with a frame log
`job1_pH_<value>.frames.pro` that holds the protonation states of its frames. The frames are copied as they
are, so nothing is lost to a second compression. Load them with `solvated.pdb` as the topology.

How well the replicas moved along the ladder is in the exchange log:

```bash
protonica exchanges exchange.log
```

It prints the swap acceptance of every neighbour pair and the number of round trips each replica made
from one end of the ladder to the other and back. The user guide's page on replica exchange
(`docs/guide/replica-exchange.md`) describes both commands, and what continuing a run rests on.

## What to expect

With the defaults, the fitted pKa reach an RMSE of about 1.1 against experiment (Swails et al. with
Amber: 0.9), with every replica visiting the whole pH ladder:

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

The largest errors (Asp 52 and 119 too acidic, His 15 too basic) are shared with Amber's results, and
so come from the force field and the GB model rather than from the sampling. The experimental values are
approximate; a paper to check them against is Webb et al., *Proteins* 2011, **79**, 685.

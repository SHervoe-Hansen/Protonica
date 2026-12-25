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
#PBS -l walltime=24:00:00
cd $PBS_O_WORKDIR
mpirun -n 12 python -m mpi4py run_ph_remd.py
```

On nodes with several GPUs, the ranks on a node take its GPUs in turn (`replicaPlatform()`), unless the
launcher shows each rank a GPU of its own through `CUDA_VISIBLE_DEVICES`, and a run with more ranks than
GPUs on a node stops. Set `GPUS_PER_NODE` to the node's GPU count and it refuses fewer as well. The
documentation's *Supercomputers* pages (`docs/supercomputers/`) hold job scripts tested on specific
machines.

The settings at the top of the script (the pH ladder, which residues titrate, the engine, and the
equilibration and production lengths) are the ones to edit. With the defaults, 116 ns of equilibration
and 150 ns of exchange per replica, the run takes about 20 hours on GH200 GPUs. For a first try, divide
both lengths by ten.

The run writes, with `<rank>` from 0 to 11:

| file | what it holds |
|------|---------------|
| `protonation_data_replica_<rank>.pro` | The protonation states after every titration sweep. |
| `trajectory_replica_<rank>.xtc` | A frame every `FRAME_EVERY_PS` (100 ps) of the production run. |
| `trajectory_replica_<rank>.frames.pro` | The step, pH and protonation states of each frame. |
| `exchange.log` | Which replica held which pH after every round of swaps. |
| `solvated.pdb` | The solvated system, to load the trajectories with. |

A replica follows its own trajectory while its pH changes with every accepted swap, so each of its
files is a mixture of all the pH values it visited. Every record and every frame notes the pH it was
sampled at, and the steps below sort by it.

## Analysing it

```bash
protonica analyze "protonation_data_replica_*.pro" --out-prefix hewl
```

This regroups the records by pH into one time series per pH, fits a Hill curve to every site, prints the
pKa table, and writes `hewl_titration.csv`, `hewl_pka.json` and, with matplotlib,
`hewl_titration_curves.png`.

To look at the structures sampled at one pH, sort the frames of the twelve trajectories by pH:

```bash
protonica demux "trajectory_replica_*.xtc"
```

This writes one trajectory for each pH, `pH_-3.0.xtc` to `pH_8.0.xtc`, each with a frame log
`pH_<value>.frames.pro` that holds the protonation states of its frames. The frames are copied as they
are, so nothing is lost to a second compression. Load them with `solvated.pdb` as the topology.

How well the replicas moved along the ladder is in the exchange log:

```bash
protonica exchanges exchange.log
```

It prints the swap acceptance of every neighbour pair and the number of round trips each replica made
from one end of the ladder to the other and back. The user guide's page on replica exchange
(`docs/guide/replica-exchange.md`) describes both commands, and how to continue a run that stopped.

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
so come from the force field and the GB model rather than from the sampling.

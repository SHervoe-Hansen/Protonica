# pH replica exchange

```{warning}
Protonica is under active development. None of the API calls are final.
```

A protein titrated by independent constant-pH runs, one per pH, samples each pH only from the
conformations its own run reaches. A site whose pKa depends on a slow conformational change (a salt
bridge forming, a loop opening) then titrates differently at neighbouring pH values for no reason other
than which conformation each run happened to sit in, and its titration curve comes out ragged or too
steep. pH replica exchange (pH-REMD) removes that: the runs at neighbouring pH periodically try to swap
their pH, so a conformation reached at one pH carries its sampling to the others.

## How it works

Every replica is an ordinary {class}`~protonica.cphsimulation.CpHSimulation`, one per MPI rank, with
either titration engine. The configurations, velocities and protonation states stay with their
replica and only the pH moves. Two replicas share every term of the Hamiltonian except the pH, so the
reference energies and pKa terms cancel and a swap between replicas at $\text{pH}_i$ and
$\text{pH}_j$ is accepted with

$$
P_\text{acc} = \min\left\{1,\; \exp\left[\ln 10\,(N_i - N_j)(\text{pH}_i - \text{pH}_j)\right]\right\},
$$

where $N$ is a replica's total number of titratable protons. Neighbour pairs alternate between
(0,1)(2,3)… and (1,2)(3,4)… on successive rounds. All ranks gather every replica's pH and proton count
in one `allgather` and draw the same random numbers from a shared seed, so they reach the same
decisions without a coordinator.

## Running it

```python
from mpi4py import MPI
from protonica.replica_exchange import PHReplicaExchange

ladder = [-3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8]          # one pH per rank
sim = ...                                                  # build and equilibrate as usual
sim.openProtonationLog(f"replica_{MPI.COMM_WORLD.rank}.pro")
remd = PHReplicaExchange(sim, ladder)                      # rank r starts at ladder[r]
remd.run(cycles=300_000, md_steps_per_cycle=250)           # a sweep, then a swap round, per cycle
print(remd.acceptance)                                     # swap acceptance per neighbour pair
```

Launch it with one rank per GPU, e.g. `mpirun -n 12 python run.py`; `mpi4py` must be built against
the MPI that launches it, and on nodes with several GPUs each rank must pick its own (the
{doc}`../supercomputers/index` pages have the launch lines and job scripts tested on each machine).
Each replica's log records the pH of every sweep, and
{mod}`protonica.analysis` regroups the records by pH, ordered by MD step, into one time series per pH
before fitting the titration curves:

```bash
python -m protonica.analysis "replica_*.pro" --out-prefix my_protein
```

The example `examples/protein_ph_remd/` runs lysozyme this way, after Swails, York and Roitberg
(*J. Chem. Theory Comput.* 2014, **10**, 1341), and reaches an RMSE of about 1.1 pKa against
experiment (theirs, with Amber: 0.9).

The swap acceptance falls as the ladder spacing and the number of titrating sites grow. If a pair's
acceptance in `remd.acceptance` drops toward zero, the ladder is too coarse there and the replicas
on either side no longer mix.

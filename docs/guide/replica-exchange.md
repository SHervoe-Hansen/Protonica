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
from protonica import CpHSimulation, PHReplicaExchange, ProtonationReporter, replicaPlatform

ladder = [-3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8]          # one pH per rank
platform, properties = replicaPlatform()                  # a GPU for each rank
sim = CpHSimulation(topology, system, integrator, sites, titrationInterval=250,
                    platform=platform, platformProperties=properties)
...                                                       # minimized and equilibrated as usual
remd = PHReplicaExchange(sim, ladder, exchangeLog="exchange.log")   # rank r starts at ladder[r]
sim.reporters.append(ProtonationReporter(f"replica_{MPI.COMM_WORLD.rank}.pro", 250))
remd.run(75_000_000)                # 150 ns: every 250 steps a sweep, then a round of swaps
print(remd.acceptance)              # swap acceptance per neighbour pair
```

`remd.run(n)` is the simulation's own `run(n)` with the swaps added: `n` steps of dynamics, a
titration sweep whenever the step count reaches a multiple of the simulation's `titrationInterval`,
and after the sweep a round of swaps. To swap less often than the sites titrate, give the rounds an
interval of their own, a multiple of the simulation's:
`PHReplicaExchange(sim, ladder, exchangeInterval=1000)`. One round alone is `remd.exchange()`.
Every rank calls `run` with the same number of steps; the replicas compare their step counts and
intervals first, and all of them refuse a run on which they do not agree, since replicas that came to
different numbers of rounds would wait for each other for ever. The reporters are asked in the same
check, for their next report: Protonica's open their logs at that question, so if one replica's
cannot (a directory that is not there, a log of another system to continue), every rank refuses the
run and names that replica and its error. A reporter that opens its file only when it writes, as
OpenMM's `CheckpointReporter` does, is not found out here.

Launch it with one rank per GPU, and through `mpi4py`: `mpirun -n 12 python -m mpi4py run.py`. An error on
one rank then ends all of them. Under a plain `python run.py` the others would wait for that rank, at the next
round or for what it was to hand them, until the queue ends the job. `mpi4py` must be built against the MPI
that launches it (the {doc}`../supercomputers/index` pages have a launch line and job scripts for each machine).

A simulation that is told nothing runs on the first GPU of its node, in single
precision, and so would every rank on that node. {func}`~protonica.replica_exchange.replicaPlatform` gives the
ranks on a node its GPUs in turn, in mixed precision. It stops the run, on every rank, where a node has fewer
GPUs than ranks, which is what a wrong launch line does, and says so where several share the one GPU of a node.

The replicas have to be copies of one system. What is known of a pH is put together from every replica that
held it, so {class}`~protonica.replica_exchange.PHReplicaExchange` compares them when it is made, and refuses,
on every rank, replicas with other titration sites, another temperature, or other reference energies or pKa
values. Solvating is random: let one rank prepare the structure and hand it to the others, or they may differ in
their number of waters, which is a warning (the frames of one pH then cannot make one trajectory):

```python
modeller = None
if comm.rank == 0:
    modeller = CpHModeller(pdb.topology, pdb.positions)
    modeller.addTitratableHydrogens(forcefield, residues=["ASP", "GLU", "HIS"])
    modeller.addSolvent(forcefield, padding=1.0 * unit.nanometers, ionicStrength=0.1 * unit.molar)
modeller = comm.bcast(modeller, root=0)                   # comm = MPI.COMM_WORLD
```

Each replica's log records, every 250 steps here, the pH the replica ran at and its protonation
states, and {mod}`protonica.analysis` regroups the records by pH, ordered by MD step, into one time
series per pH before fitting the titration curves:

```bash
protonica analyze "replica_*.pro" --out-prefix my_protein
```

The example `examples/protein_ph_remd/` runs lysozyme this way, after Swails, York and Roitberg
(*J. Chem. Theory Comput.* 2014, **10**, 1341), and reaches an RMSE of about 1.1 pKa against
experiment (theirs, with Amber: 0.9).

The swap acceptance falls as the ladder spacing and the number of titrating sites grow. If a pair's
acceptance in `remd.acceptance` drops toward zero, the ladder is too coarse there and the replicas
on either side no longer mix.

Each replica draws its random numbers from its own simulation's seed, and the swaps from the seed
given to `PHReplicaExchange` (`seed=`, rank 0's). A simulation built without a seed draws one, so
the replicas differ without the script doing anything, as long as it sets no seed on their
integrators either. A script that does seed its simulations gives each rank another one,
`CpHSimulation(..., seed=base + MPI.COMM_WORLD.rank)`: two replicas with one seed would be driven by
the same thermostat noise and decide their moves on the same numbers, and `PHReplicaExchange`
refuses to start them, as it refuses replicas whose integrators carry one and the same seed. See
{doc}`titration-settings` for what a seed reaches.

## A trajectory for each pH

Because the coordinates stay with their replica while the pH moves, the trajectory a replica writes
passes through every pH that replica visited, whereas most analysis wants the ensemble at one pH. A
trajectory file has no field for the pH of a frame, and the step in its frame headers does not lead
back to the protonation log either, since OpenMM numbers the frames it writes by their count times the
report interval and not by the simulation step. The trajectory is therefore written through a
{class}`~protonica.reporters.FrameLogReporter`. It wraps the reporter that writes the trajectory and,
in the same call that writes a frame, appends one record to a *frame log* beside it, holding the
simulation step and time, the pH, and the state of every titratable residue. Record $i$ of the frame
log describes frame $i$ of the trajectory.

```python
from openmm import app
from protonica import ProtonationReporter, FrameLogReporter

rank = MPI.COMM_WORLD.rank
remd = PHReplicaExchange(sim, ladder, exchangeLog="exchange.log")
sim.reporters.append(FrameLogReporter(app.XTCReporter(f"replica_{rank}.xtc", 5000),
                                      f"replica_{rank}.frames.pro"))
sim.reporters.append(ProtonationReporter(f"replica_{rank}.pro", 250))
remd.run(75_000_000)
```

Attach the reporters once `PHReplicaExchange` has been constructed, because that is what places each
replica on the ladder. Frames written before it, during an equilibration at one common pH for
instance, belong to no pH of the ladder and cannot be sorted. The report interval is free, as long as
every replica uses the same one. After the run, one command sorts the files of the replicas by pH:

```bash
protonica demux "replica_*.xtc" "replica_*.pro"
```

For every pH of the ladder it writes three files, named after the pH as in `pH_4.0.xtc` or
`pH_-1.5.xtc`:

| File | Contents |
|---|---|
| `pH_<value>.xtc` | The frames sampled at that pH, in order of time. |
| `pH_<value>.frames.pro` | Its frame log: the step, time and protonation states of each frame. |
| `pH_<value>.pro` | The records of the protonation logs at that pH. |

The option `--out-prefix` replaces the `pH_` and may hold a directory, `--overwrite` replaces files
that exist, and `--frame-log-suffix` names the frame logs when they were not given the usual
`.frames.pro`. The frames of the replicas are matched by their simulation step, and at every step
each pH of the ladder must be held by exactly one replica. If it is not, because the pattern misses a
replica or also matches the files of another run, the command stops with an error instead of writing a
trajectory with frames of another pH in it.
The frames of an XTC file are copied as the bytes they are, which is fast, does not compress the
coordinates a second time, and needs no trajectory library. Only the step and time in each frame
header are replaced, by those of the simulation. A run that was killed leaves the replicas with files
of unequal length; the steps every replica has are kept, and the command says what it left out.

The sorted protonation logs hold the same records as the replicas' logs in another order, so
{mod}`protonica.analysis` gives the same curves from either set and should be given one of them. A
pattern such as `"replica_*.pro"` also matches the frame logs; the analysis leaves those out and says
so, since their records repeat moments the protonation logs already hold.

The frame log has the format of a protonation log (see {doc}`running-cphmd`), so the protonation
states that go with a frame are read with {func}`~protonica.io.loadLog`:

```python
from protonica.io import loadLog

records = loadLog("pH_4.0.frames.pro")["records"]
records[120]["states"]              # of frame 120 of pH_4.0.xtc: {residueId: state index}
```

The command sorts XTC trajectories. `FrameLogReporter` wraps any reporter, a `DCDReporter` as well,
and for a trajectory in another format {func}`~protonica.demux.planDemux` reads the frame logs and
returns, for each pH, the replica and the frame every frame is to be taken from, which is all a
trajectory library needs:

```python
from protonica.demux import planDemux

plan = planDemux([f"replica_{r}.frames.pro" for r in range(12)])
replica, frame = plan.source(5)     # frame t at pH plan.ladder[5] is frame[t] of replica[t]
```

## The exchange log

Given `exchangeLog=`, rank 0 writes a small text file with one line per round of swaps. After a few
comment lines that hold the ladder, the seed of the swaps and the seed of every replica's simulation
(in the order of the replicas, which is what it takes to repeat the run), each line gives the round,
the MD step and time it took place at, and the ladder position of every replica after it:

```text
0 0 0.0000 0 1 2
1 250 0.5000 1 0 2
2 500 1.0000 1 0 2
3 750 1.5000 0 1 2
```

Each `.pro` log is the record of one replica; the exchange log is the record of the run as a whole.
Its summary is printed by

```bash
protonica exchanges exchange.log
```

```text
3 replicas · pH 2, 3, 4 · 20 rounds of swaps · steps 0 to 5000

swap acceptance by neighbour pair
  pH 2 / 3            1.000   (10 of 10)
  pH 3 / 4            0.300   (3 of 10)

round trips over the whole ladder, by replica
  replica 0        0
  replica 1        1
  replica 2        1
  in all           2
```

A round trip is counted each time a replica has gone from one end of the ladder to the other and
back. It measures what the acceptance does not. Every pair of a ladder can swap often while the
replicas still stay within a few rungs of where they started, and then a conformation found at low pH
never reaches high pH, which was the purpose of coupling the runs. A run in which few replicas
complete a round trip is too short for its ladder, or the ladder has a pair that rarely swaps.

{func}`~protonica.replica_exchange.loadExchangeLog` returns the same record as an
{class}`~protonica.replica_exchange.ExchangeLog`, with the acceptance, the round trips and the ladder
position of every replica after every round as arrays. Its
{meth}`~protonica.replica_exchange.ExchangeLog.indexAt` gives the ladder position of every replica at
any MD step, from a source independent of the replicas' own logs.

## Continuing a run

A run that stopped, at the end of a job's walltime for instance, is continued in three parts. The
state of each replica (coordinates, velocities, box, step counter and protonation states) is saved
and restored by the script, as for any OpenMM simulation. The state of the run (which replica is at
which pH, where the alternation of the pairs stood, and the acceptance counts) is restored from the
exchange log by `resume=True`. And the output files are appended to instead of replaced.

```python
name = f"replica_{MPI.COMM_WORLD.rank}"
sim = ...                                                  # build as before, without equilibrating
sim.loadState(f"{name}.xml")                               # coordinates, velocities, box, step, time,
                                                           # and the protonation states

remd = PHReplicaExchange(sim, ladder, exchangeLog="exchange.log", resume=True)
sim.reporters.append(FrameLogReporter(app.XTCReporter(f"{name}.xtc", 5000, append=True),
                                      f"{name}.frames.pro", append=True))
sim.reporters.append(ProtonationReporter(f"{name}.pro", 250, append=True))
remd.run(75_000_000)

sim.saveState(f"{name}.xml")                               # for the next continuation
```

A saved state holds the protonation state of every site next to the coordinates, and
{meth}`~protonica.cphsimulation.CpHSimulation.loadState` (like
{meth}`~protonica.cphsimulation.CpHSimulation.loadCheckpoint`) reads them back, so nothing else has to
be written for them; {doc}`running-cphmd` describes what a load keeps and what it refuses. Load before
the `PHReplicaExchange` is made, which reads the replica's step from the simulation.

The first part of the run ends with the same last line. `resume=True` continues from the last
round in the exchange log, so the state of every replica must be the one it had when that round was
written. That is the case when the state is saved after `run` has returned and nothing ran afterwards.
The walltime is therefore best budgeted inside the script, with `run` called for as many steps as fit
and the state saved before the queue ends the job. Every replica then stands at the same step, which
`run` asks for: it refuses, on all ranks, to continue replicas whose step counts differ.

A job that is killed in the middle of `run` leaves the exchange log and the output files ahead of the
last saved state. Continuing from that state is possible, and a warning says that the simulation is at
an earlier step than the log's last round. The replicas then take the pH of that last round, which is
not the one their saved state was sampled at, and the steps in between are run and numbered a second
time, so the appended files hold them twice. Protonica does not cut the files back to the saved state.
The same warning appears when the replicas are restored without their step counter, for instance from
coordinates alone; the pH assignment is then right, but the step numbers start over.

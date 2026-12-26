# pH replica exchange

A protein titrated by independent constant-pH runs, one per pH, samples each pH only from the
conformations its own run reaches. A site whose pKa depends on a slow conformational change (a salt
bridge forming, a loop opening) then titrates differently at neighboring pH values for no reason other
than which conformation each run happened to sit in, and its titration curve comes out ragged or too
steep. pH replica exchange (pH-REMD) removes that: the runs at neighboring pH periodically try to swap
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

where $N$ is a replica's total number of titratable protons. Neighbor pairs alternate between
(0,1)(2,3)… and (1,2)(3,4)… on successive rounds. All ranks gather every replica's pH and proton count
in one `allgather` and draw the same random numbers from a shared seed, so they reach the same
decisions without a coordinator.

```{raw} html
<figure class="align-center">
```
```{raw} html
:file: ../_static/ph-remd.svg
```
```{raw} html
<figcaption><p><span class="caption-text">Four replicas over six rounds of swaps, as an example. The pH moves between the replicas, and the coordinates stay with theirs.</span></p></figcaption>
</figure>
```

## Running it

```python
from mpi4py import MPI
from openmm import *
from openmm.app import *
from openmm.unit import *
from protonica import *

comm = MPI.COMM_WORLD
ladder = [1, 2, 3, 4, 5, 6, 7, 8]         # one pH per rank: rank r starts at ladder[r]
platform, properties = replicaPlatform()  # a GPU for each rank
simulation = CpHSimulation(topology, system, integrator, sites, titrationInterval=5000,
                           platform=platform, platformProperties=properties)
...                                       # minimize, equilibrate with step(): no pH yet

remd = PHReplicaExchange(simulation, ladder, exchangeLog="exchange.log")
simulation.reporters.append(ProtonationReporter(f"replica_{comm.rank}.pro", 5000))
remd.run(5_000_000)               # 10 ns: every 5000 steps a sweep, then a round of swaps
print(remd.acceptance)            # swap acceptance per neighbor pair
```

The switches decide how long that takes. A sweep makes one of 40 ps for {ref}`somewhat more than half of the sites
<what-a-sweep-costs>`, so for ten sites the 1000 sweeps of this run are about 250 ns of switching, beside its 10 ns of
dynamics.

`examples/protein_ph_remd/run_ph_remd.py` is a complete script, for lysozyme. It uses the legacy
{doc}`hybrid engine <hybrid-solvent>`, whose attempts cost a small part of a switch, and goes at that engine's pace: a sweep
and a round of swaps every 250 steps, for 150 ns. Its comments say what to change for NCMC switches, there with
`freeze=None`, so that the protein relaxes in them as well.

`remd.run(n)` is the simulation's own `run(n)` with the swaps added: `n` steps of dynamics, a
titration sweep whenever the step count reaches a multiple of the simulation's `titrationInterval`,
and after the sweep a round of swaps. To swap less often than the sites titrate, give the rounds an
interval of their own, a multiple of the simulation's:
`PHReplicaExchange(simulation, ladder, exchangeInterval=10_000)`. One round alone is `remd.exchange()`.
Every rank calls `run` with the same number of steps; the replicas compare their step counts and
intervals first, and all of them refuse a run on which they do not agree, since replicas that came to
different numbers of rounds would wait for each other for ever. The reporters are asked in the same
check, for their next report: Protonica's open their logs at that question, so if one replica's
cannot (a directory that is not there, a log of another system to continue), every rank refuses the
run and names that replica and its error. A reporter that opens its file only when it writes, as
OpenMM's `CheckpointReporter` does, is not found out here.

Launch it with one rank per GPU, and through `mpi4py`: `mpirun -n 8 python -m mpi4py run.py`. An error on
one rank then ends all of them. Under a plain `python run.py` the others would wait for that rank, at the next
round or for what it was to hand them, until the queue ends the job. `mpi4py` must be built against the MPI
that launches it (the {doc}`../supercomputers/index` pages have a launch line and job scripts for each machine).

A simulation that is told nothing runs on the first GPU of its node, and so would every rank on that node.
{func}`~protonica.replica_exchange.replicaPlatform` gives the ranks on a node its GPUs in turn. It stops the run, on
every rank, where a node has fewer GPUs than ranks, which is what a wrong launch line does, and says so where
several share the one GPU of a node.

The replicas have to be copies of one system. What is known of a pH is put together from every replica that
held it, so {class}`~protonica.replica_exchange.PHReplicaExchange` compares them when it is made, and refuses,
on every rank, replicas with other titration sites, another temperature, or other reference energies or pKa
values. The temperature is compared at every round of swaps as well, because a script may change it on the
integrator. The forces are not compared: a restraint on one replica only is not noticed. Solvating is random: let
one rank prepare the structure and hand it to the others, or they may differ in
their number of waters, which is a warning (the frames of one pH then cannot make one trajectory):

```python
modeller = None
if comm.rank == 0:
    modeller = CpHModeller(pdb.topology, pdb.positions)
    modeller.addTitratableHydrogens(forcefield, residues=["ASP", "GLU", "HIS"])
    modeller.addSolvent(forcefield, padding=1.0*nanometers, ionicStrength=0.1*molar)
modeller = comm.bcast(modeller)
```

Each replica's log records, every 5000 steps here, the pH the replica ran at and its protonation
states, and {mod}`protonica.analysis` regroups the records by pH, ordered by MD step, into one time
series per pH before fitting the titration curves:

```bash
protonica analyze "replica_*.pro" --out-prefix my_protein
```

The example runs lysozyme this way with the hybrid engine, after Swails, York and Roitberg (*J. Chem. Theory Comput.*
2014, **10**, 1341), and reaches an RMSE of about 1.1 pKa against experiment (theirs, with Amber: 0.9).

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
remd = PHReplicaExchange(simulation, ladder, exchangeLog="exchange.log")
name = f"replica_{comm.rank}"
simulation.reporters.append(FrameLogReporter(XTCReporter(f"{name}.xtc", 5000),
                                             f"{name}.frames.pro"))
simulation.reporters.append(ProtonationReporter(f"{name}.pro", 5000))
remd.run(5_000_000)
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
`.frames.pro`. While they are written, the files have `.unfinished` after their names. They take their
names when all of them are complete, so a command that fails before that leaves the files that were there
(and `--overwrite` needs the space for both). One that was killed leaves its unfinished files too: delete
them before the next one.

The frames of the replicas are matched by their simulation step, and at every step
each pH of the ladder must be held by exactly one replica. If it is not, because the pattern misses a
replica or also matches the files of another run, the command stops with an error instead of writing a
trajectory with frames of another pH in it.
The frames of an XTC file are copied as the bytes they are, which is fast, does not compress the
coordinates a second time, and needs no trajectory library. Only the step and time in each frame
header are replaced, by those of the simulation. A run that was killed leaves the replicas with files
of unequal length; the steps every replica has are kept, and the command says what it left out.

The sorted protonation logs hold the same records as the replicas' logs in another order. Give
{mod}`protonica.analysis` the logs of the replicas. In a sorted log the next record may come from another
replica, so a site that never changed its state seems to change it, and gets a pKa like any other; the
analysis warns when it reads one. A pattern such as `"replica_*.pro"` also matches the frame logs; the
analysis leaves those out and says so, since their records repeat moments the protonation logs already hold.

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

plan = planDemux([f"replica_{r}.frames.pro" for r in range(8)])
replica, frame = plan.source(5)   # frame t at pH plan.ladder[5] is frame[t] of replica[t]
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

swap acceptance by neighbor pair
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
any MD step, from a source independent of the replicas' own logs. (Not for a run of which a job was killed and
rounds were made again: a step stands for two moments there.)

## Continuing a run

A production run takes several jobs. Each goes on where the one before it stopped, from two things: a file of
every replica (a checkpoint or a state: coordinates, velocities, box, step counter and protonation states), and
the exchange log, which knows which replica was at which pH, where the alternation of the pairs stood, and how
many swaps were tried and accepted. One script serves the first job and all that follow it:

```python
from os.path import exists

continued, job = exists("exchange.log"), 1        # is there a run to go on with?
while exists(f"job{job}_replica_0.pro"):          # the jobs count themselves
    job += 1
continued, job = comm.bcast((continued, job))

simulation = ...                                  # build as before
restart = f"replica_{comm.rank}.chk"              # every replica has a file of its own
if continued:
    simulation.loadCheckpoint(restart)
else:
    ...                                           # minimize and equilibrate
    simulation.saveCheckpoint(restart)

remd = PHReplicaExchange(simulation, ladder, exchangeLog="exchange.log", resume=continued)
name = f"job{job}_replica_{comm.rank}"            # and every job writes output of its own
simulation.reporters.append(FrameLogReporter(XTCReporter(f"{name}.xtc", 5000),
                                             f"{name}.frames.pro"))
simulation.reporters.append(ProtonationReporter(f"{name}.pro", 5000))

remd.runForClockTime(23.5*hours, checkpointFile=restart, checkpointInterval=1*hours)
```

The same job script can then be submitted again and again, or in a chain. The example does this; its first job
writes the solvated structure to a file as well, from which the later ones build the simulation.

{meth}`~protonica.replica_exchange.PHReplicaExchange.runForClockTime` runs as `run` does until the time is up,
and writes the files that the next job loads, at the end and, with `checkpointInterval`, on the way. It goes by
the clock of replica 0, which tells the others after every round of swaps whether to go on. (Replicas that each
looked at their own clock, in a loop of the script's, would not stop after the same round, and one that made
another would wait for the rest for ever.) The time runs from the call, so subtract what the job needs before it.
It is overrun by the block of dynamics the replicas are in and by the writing of the files; leave some minutes
over.

The files the replicas go on from have to be of one step: `run` and `runForClockTime` refuse, on all ranks, to
continue replicas whose step counts differ. `runForClockTime` sees to that. The replicas write after the same round
of swaps, each to `<file>.new`, and the new files take the places of the old ones when all are complete. If a disk
is full or the job is killed, the files of the time before are still there. A job that is killed while it writes
leaves a `<file>.new` behind, incomplete, which the next one writes over. (Only if the next job is *refused*, because
its replicas stand at different steps, was the last one killed in the very moment the files changed places. The ones
still called `<file>.new` are complete then: rename them, and it runs.) With `run`, the script saves the files itself
once it has returned. Do not continue from the files of OpenMM's `CheckpointReporter`: it writes before the sweep and
the swaps of its step, so a replica may have gone on to another pH than its file is of.

`resume=True` gives every replica the pH that the exchange log has for the step it stands at, so load its file
before the `PHReplicaExchange` is made. When the job before ended by itself, that is the last round in the log. When
it was killed, the log goes on past the files. The replicas then continue from the round their files are of (or from
the start, if they are of the equilibration), the rounds after it are made again, and a warning names the round. For
the same reason every job writes output of its own: the files of a killed job hold steps that the next one makes
again, and a file that is appended to would hold them twice. (Replicas restored from coordinates alone stand at step
0, before every round. They continue at the pH of the log's last round, and a warning says that the steps are
numbered a second time; set `simulation.currentStep` to go on counting.)

The analysis takes the logs of all jobs at once, as every record holds its pH (of a second, independent exchange, in a
call of its own). Only if the first job, or the first one at a pH, failed and was started again, leave out what the
failed one logged: it looks like another exchange, and a part of the burn-in would be averaged. The trajectories are
sorted one job at a time, since frames are matched by their step:

```bash
protonica analyze "job*_replica_*.pro"
protonica demux "job1_replica_*.xtc" "job1_replica_*.pro" --out-prefix job1_pH_
```

What a killed job wrote after its last files is sampled as well as the rest, and may be used with it.

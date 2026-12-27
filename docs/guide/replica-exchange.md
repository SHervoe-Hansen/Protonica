# pH replica exchange

You can titrate a protein with independent constant-pH runs, one for each pH. Each run then samples its pH only
with the conformations that it reaches by itself. This is a problem for a site whose pKa depends on a slow
conformational change, such as the formation of a salt bridge or the opening of a loop. Such a site titrates
differently at neighboring pH values only because each run happened to be in another conformation. Its titration
curve becomes irregular or too steep.

pH replica exchange (pH-REMD) solves this problem. The runs at neighboring pH values regularly try to swap their
pH. A conformation that was reached at one pH therefore also contributes to the sampling at the others.

## How it works

Every replica is an ordinary {class}`~protonica.cphsimulation.CpHSimulation` on its own MPI rank. You can use
either titration engine. The configurations, velocities and protonation states stay with their replica, and only
the pH moves. Two replicas share every term of the Hamiltonian except the pH, so the reference energies and the
pKa terms cancel. A swap between the replicas at $\text{pH}_i$ and $\text{pH}_j$ is accepted with the
probability

$$
P_\text{acc} = \min\left\{1,\; \exp\left[\ln 10\,(N_i - N_j)(\text{pH}_i - \text{pH}_j)\right]\right\},
$$

where $N$ is the total number of titratable protons of a replica. The neighbor pairs alternate from round to
round. One round tries the pairs (0,1), (2,3) and so on, and the next round tries (1,2), (3,4) and so on. In
each round, all ranks collect the pH and the proton count of every replica with one `allgather`. They also draw
the same random numbers from a shared seed. All ranks therefore reach the same decisions without a coordinator.

```{raw} html
<figure class="align-center">
```
```{raw} html
:file: ../_static/ph-remd.svg
```
```{raw} html
<figcaption><p><span class="caption-text">An example with four replicas and six rounds of swaps. The pH moves between the replicas, and each replica keeps its coordinates.</span></p></figcaption>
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
ladder = [1, 2, 3, 4, 5, 6, 7, 8]         # one pH per rank, rank r starts at ladder[r]
platform, properties = replicaPlatform()  # one GPU for each rank
simulation = CpHSimulation(topology, system, integrator, sites, titrationInterval=5000,
                           platform=platform, platformProperties=properties)
...                                       # minimize, equilibrate with step(), no pH yet

remd = PHReplicaExchange(simulation, ladder, exchangeLog="exchange.log")
simulation.reporters.append(ProtonationReporter(f"replica_{comm.rank}.pro", 5000))
remd.run(5_000_000)               # 10 ns, with a sweep and an exchange every 5000 steps
print(remd.acceptance)            # acceptance of the swaps for each neighbor pair
```

The switches decide how long this run takes. A sweep makes a switch of 40 ps for
{ref}`somewhat more than half of the sites <what-a-sweep-costs>`. With ten sites, the 1000 sweeps of this run
are about 250 ns of switches, in addition to the 10 ns of dynamics.

`examples/protein_ph_remd/run_ph_remd.py` is a complete script for lysozyme. It uses the legacy
{doc}`hybrid engine <hybrid-solvent>`, whose attempts cost only a small part of a switch, and its intervals are
chosen for this engine. It makes a sweep and a round of swaps every 250 steps, for 150 ns. The comments in the
script explain what to change for NCMC switches.

`remd.run(n)` works like `run(n)` of the simulation, with the swaps added. It runs `n` steps of dynamics and
makes a titration sweep whenever the step count reaches a multiple of the `titrationInterval` of the simulation.
A round of swaps follows after the sweep. If you want fewer rounds of swaps than sweeps, give the rounds their
own interval, which must be a multiple of the titration interval:
`PHReplicaExchange(simulation, ladder, exchangeInterval=10_000)`. Call `remd.exchange()` for a single round.

Every rank has to call `run` with the same number of steps. The replicas first compare their step counts and
their intervals. If these do not agree, all replicas refuse the run. Without this check, they would come to
different numbers of rounds, and some of them would wait for the others forever.

At the same time, the reporters are asked for their next report. The reporters of Protonica open their logs at
this point. This can fail on one replica, for example because a folder does not exist or because the log to be
continued belongs to another system. Every rank then refuses the run, and the error names the replica and the
reason. Some reporters open their file only when they write, for example the `CheckpointReporter` of OpenMM.
Their errors are not found by this check.

Start the script with one rank per GPU and through `mpi4py`: `mpirun -n 8 python -m mpi4py run.py`. An error on
one rank then ends all of them. With a plain `python run.py`, the other ranks would wait until the queue ends
the job, either at the next round or for data from the failed rank. The `mpi4py` package must be built against
the MPI that launches it. The {doc}`../supercomputers/index` pages have a launch line and job scripts for each
machine.

A simulation without a `platform` runs on the first GPU of its node, and so would every other rank on this node.
{func}`~protonica.replica_exchange.replicaPlatform` distributes the GPUs of a node among its ranks. If a node
has several GPUs, but fewer than ranks, the function stops the run on every rank. This is usually the result of
a wrong launch line. If several ranks share the only GPU of a node, there is a warning.

The replicas have to be copies of one system, because the results for one pH are collected from every replica
that had this pH. {class}`~protonica.replica_exchange.PHReplicaExchange` therefore compares the replicas when
you create it. If they differ in their titration sites, temperatures, reference energies or pKa values, every
rank refuses to start. The temperature is compared again at every round of swaps, because a script may change it
on the integrator. The forces are not compared, so a restraint on only one replica is not noticed.

The result of `addSolvent` is partly random, so the replicas could get different numbers of waters. The frames
of one pH could then not be combined into one trajectory, and a warning says so. To avoid this, let one rank
prepare the structure and send it to the others:

```python
modeller = None
if comm.rank == 0:
    modeller = CpHModeller(pdb.topology, pdb.positions)
    modeller.addTitratableHydrogens(forcefield, residues=["ASP", "GLU", "HIS"])
    modeller.addSolvent(forcefield, padding=1.0*nanometers, ionicStrength=0.1*molar)
modeller = comm.bcast(modeller)
```

Each replica has its own log. In this example, it records the pH and the protonation states of the replica every
5000 steps. {mod}`protonica.analysis` groups the records by pH and sorts them by MD step, which gives one time
series for each pH. It then fits the titration curves:

```bash
protonica analyze "replica_*.pro" --out-prefix my_protein
```

The example script runs lysozyme in this way with the hybrid engine, following Swails, York and Roitberg (*J.
Chem. Theory Comput.* 2014, **10**, 1341). It reaches an RMSE of about 1.1 pKa units against experiment. The
authors reached 0.9 with Amber.

The swap acceptance decreases if the spacing of the ladder or the number of titrating sites increases. If the
acceptance of a pair in `remd.acceptance` drops toward zero, the ladder is too coarse at this point, and the
replicas on the two sides no longer mix.

Each replica draws its random numbers from the seed of its own simulation. The swaps use the seed that rank 0
passes to `PHReplicaExchange` as `seed=`. A simulation without a seed draws its own, so the replicas are
different by default, as long as your script does not set a seed on their integrators. If you want to seed the
simulations, give each rank a different seed, for example `CpHSimulation(..., seed=base + MPI.COMM_WORLD.rank)`.
Two replicas with the same seed would get the same thermostat noise and decide their moves with the same
numbers. `PHReplicaExchange` refuses to start such replicas. It also refuses replicas whose integrators have the
same seed. {doc}`titration-settings` explains what a seed affects.

## A trajectory for each pH

The coordinates stay with their replica while the pH moves. The trajectory of a replica therefore passes through
every pH that the replica visited, but most analyses need the ensemble at one pH. A trajectory file has no field
for the pH of a frame. The step in its frame headers does not lead back to the protonation log either, because
it is not the simulation step. OpenMM calculates it from the number of frames that it has written and the report
interval.

For this reason, write the trajectory through a {class}`~protonica.reporters.FrameLogReporter`. It wraps the
reporter that writes the trajectory. Each time a frame is written, it adds one record to a second file, the
*frame log*. This record contains the simulation step and time, the pH, and the state of every titratable
residue. Record $i$ of the frame log describes frame $i$ of the trajectory.

```python
remd = PHReplicaExchange(simulation, ladder, exchangeLog="exchange.log")
name = f"replica_{comm.rank}"
simulation.reporters.append(FrameLogReporter(XTCReporter(f"{name}.xtc", 5000),
                                             f"{name}.frames.pro"))
simulation.reporters.append(ProtonationReporter(f"{name}.pro", 5000))
remd.run(5_000_000)
```

Add the reporters after you have created the `PHReplicaExchange`, because each replica gets its place on the
ladder only then. Frames that were written earlier, for example during an equilibration at one common pH, belong
to no pH of the ladder and cannot be sorted. You can choose the report interval freely, but it has to be the
same for every replica. After the run, one command sorts the files of the replicas by pH:

```bash
protonica demux "replica_*.xtc" "replica_*.pro"
```

For every pH of the ladder it writes three files. Their names contain the pH, for example `pH_4.0.xtc` or
`pH_-1.5.xtc`:

| File | Contents |
|---|---|
| `pH_<value>.xtc` | The frames sampled at that pH, in order of time. |
| `pH_<value>.frames.pro` | The frame log of this trajectory, with the step, time and protonation states of each frame. |
| `pH_<value>.pro` | The records of the protonation logs at that pH. |

The command has three options:

- `--out-prefix` replaces the `pH_` at the beginning of the names. It can contain a directory.
- `--overwrite` replaces files that already exist.
- `--frame-log-suffix` gives the ending of the frame logs, if it is not the usual `.frames.pro`.

While the files are written, their names end in `.unfinished`. They get their final names when all of them are
complete. If the command fails before that, the files that existed before are still there. With `--overwrite`,
the disk therefore needs space for the old and the new files. If the command is killed, its unfinished files
remain. Delete them before you run it again.

The frames of the replicas are matched by their simulation step. At every step, each pH of the ladder must
belong to exactly one replica. This is not the case if your pattern misses a replica or also matches the files
of another run. The command then stops with an error, because the trajectory would contain frames of another pH.

The frames of an XTC file are copied byte for byte. This is fast, it does not compress the coordinates a second
time, and it needs no trajectory library. Only the step and the time in the header of each frame are replaced by
those of the simulation. A run that was killed leaves files of different lengths. The command then keeps the
steps that all replicas have, and it reports what it left out.

The sorted protonation logs contain the same records as the logs of the replicas, but in another order. Use the
logs of the replicas for {mod}`protonica.analysis`. In a sorted log, the next record may come from another
replica. A site that never changed its state then seems to change it, and it gets a pKa like any other site. The
analysis gives a warning when it reads such a log. A pattern such as `"replica_*.pro"` also matches the frame
logs. The analysis leaves these out and says so, because their records repeat what is already in the protonation
logs.

A frame log has the format of a protonation log (see {doc}`running-cphmd`). You can therefore read the
protonation states of a frame with {func}`~protonica.io.loadLog`:

```python
from protonica.io import loadLog

records = loadLog("pH_4.0.frames.pro")["records"]
records[120]["states"]              # of frame 120 of pH_4.0.xtc: {residueId: state index}
```

The command sorts only XTC trajectories, but a `FrameLogReporter` can wrap any reporter, for example a
`DCDReporter`. For a trajectory in another format, use {func}`~protonica.demux.planDemux`. It reads the frame
logs and returns, for each pH, the replica and the frame from which every frame has to be taken. A trajectory
library needs nothing else to sort the frames:

```python
from protonica.demux import planDemux

plan = planDemux([f"replica_{r}.frames.pro" for r in range(8)])
replica, frame = plan.source(5)   # frame t at pH plan.ladder[5] is frame[t] of replica[t]
```

## The exchange log

If you pass `exchangeLog=`, rank 0 writes a small text file with one line per round of swaps. The file starts
with a few comment lines. They contain the ladder, the seed of the swaps and the seed of the simulation of every
replica, in the order of the replicas. With these seeds you can repeat the run. Each line after them contains
the round, the MD step and the time at which it took place, and the ladder position of every replica after it:

```text
0 0 0.0000 0 1 2
1 250 0.5000 1 0 2
2 500 1.0000 1 0 2
3 750 1.5000 0 1 2
```

Each `.pro` log is the record of one replica, and the exchange log is the record of the whole run. The following
command prints a summary of it:

```bash
protonica exchanges exchange.log
```

```text
3 replicas, pH 2, 3, 4, 20 rounds of swaps, steps 0 to 5000

swap acceptance by neighbor pair
  pH 2 / 3            1.000   (10 of 10)
  pH 3 / 4            0.300   (3 of 10)

round trips over the whole ladder, by replica
  replica 0        0
  replica 1        1
  replica 2        1
  in all           2
```

A round trip is counted each time a replica has gone from one end of the ladder to the other and back. This
number shows something that the acceptance does not show. Every pair of a ladder can swap often while the
replicas still stay within a few positions of where they started. A conformation that was found at low pH then
never reaches high pH, although this is the purpose of the exchange. If few replicas complete a round trip, the
run is too short for its ladder, or the ladder has a pair that rarely swaps.

{func}`~protonica.replica_exchange.loadExchangeLog` returns the same record as an
{class}`~protonica.replica_exchange.ExchangeLog`. This object contains the acceptance, the round trips, and the
ladder position of every replica after every round, all as arrays. Its method
{meth}`~protonica.replica_exchange.ExchangeLog.indexAt` returns the ladder position of every replica at any MD
step. This information does not depend on the logs of the replicas. The method does not work if a job of the run
was killed and some rounds were made again, because a step then stands for two different moments.

## Continuing a run

A production run takes several jobs. Each job continues where the previous one stopped, and it needs two things
for this:

- **A file of every replica.** This is a checkpoint or a state. It contains the coordinates, velocities, box,
  step counter and protonation states.
- **The exchange log.** It records which replica was at which pH, which pairs are tried in the next round, and
  how many swaps were tried and accepted.

The following script works for the first job and for all later ones:

```python
from os.path import exists

continued, job = exists("exchange.log"), 1        # is there a run to continue?
while exists(f"job{job}_replica_0.pro"):          # find the number of this job
    job += 1
continued, job = comm.bcast((continued, job))

simulation = ...                                  # build as before
restart = f"replica_{comm.rank}.chk"              # one checkpoint file per replica
if continued:
    simulation.loadCheckpoint(restart)
else:
    ...                                           # minimize and equilibrate
    simulation.saveCheckpoint(restart)

remd = PHReplicaExchange(simulation, ladder, exchangeLog="exchange.log", resume=continued)
name = f"job{job}_replica_{comm.rank}"            # each job writes its own output files
simulation.reporters.append(FrameLogReporter(XTCReporter(f"{name}.xtc", 5000),
                                             f"{name}.frames.pro"))
simulation.reporters.append(ProtonationReporter(f"{name}.pro", 5000))

remd.runForClockTime(23.5*hours, checkpointFile=restart, checkpointInterval=1*hours)
```

You can submit the same job script again and again, or in a chain. The example script works in this way. Its
first job also writes the solvated structure to a file, from which the later jobs build the simulation.

{meth}`~protonica.replica_exchange.PHReplicaExchange.runForClockTime` works like `run`, but it stops when the
time is up. It writes the files that the next job loads. This happens at the end and, if you pass
`checkpointInterval`, also during the run. The clock of replica 0 decides. After every round of swaps, replica 0
tells the others whether to continue. If each replica looked at its own clock, for example in a loop of your
script, they would not all stop after the same round. A replica that made one more round would then wait for the
others forever.

The time starts with the call, so subtract what your job needs before it. The run can take longer than this time
by one block of dynamics and by the writing of the files. Leave a few minutes in reserve.

All replicas have to continue from the same step. If their step counts differ, `run` and `runForClockTime`
refuse to continue on all ranks. `runForClockTime` makes sure that the files fit together. The replicas write
them after the same round of swaps, each to `<file>.new`, and the new files replace the old ones when all of
them are complete. If a disk is full or the job is killed, the previous files are still there. A job that is
killed while it writes leaves an incomplete `<file>.new`, which the next job overwrites.

There is one exception. A job can be killed at the very moment when the new files replace the old ones. The
replicas are then left with files of different steps, and the next job is *refused*. Only in this case are the
files that are still called `<file>.new` complete. Rename them, and the job will run.

If you use `run`, your script has to save the files itself after the call. Do not continue from the files of the
`CheckpointReporter` of OpenMM. It writes before the sweep and the swaps of its step, so a replica may have
moved to another pH after its file was written.

With `resume=True`, every replica gets the pH that the exchange log contains for its current step. You therefore
have to load the file of the replica before you create the `PHReplicaExchange`. If the previous job ended
normally, this step belongs to the last round in the log. If the job was killed, the log also contains rounds
that came after the files were written. The replicas then continue from the round of their files, or from the
start if the files are those of the equilibration. The later rounds are made again, and a warning names the
round from which the run continues.

This is also the reason why every job writes its own output files. The files of a killed job contain steps that
the next job makes again. If you appended to them, these steps would be in the file twice.

If you restore the replicas from coordinates alone, they are at step 0, before every round. They continue at the
pH of the last round in the log, and a warning says that the steps are numbered a second time. To continue the
numbering, set `simulation.currentStep`.

You can analyze the logs of all jobs together, because every record contains its pH. A second, independent
exchange needs its own call. There is one case in which you have to leave out logs. If the first job, or the
first one at a pH, failed and was started again, leave out what the failed job wrote. It looks like another
exchange, and a part of the burn-in would be included in the average. The trajectories are sorted one job at a
time, because the frames are matched by their step:

```bash
protonica analyze "job*_replica_*.pro"
protonica demux "job1_replica_*.xtc" "job1_replica_*.pro" --out-prefix job1_pH_
```

You can also use what a killed job wrote after it had last saved its files. Its sampling is as good as that of
the rest.

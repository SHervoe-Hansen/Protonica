# Protein titration by pH replica exchange

*A Protonica example ([more examples](../README.md)).*

This example titrates hen egg-white lysozyme at eight pH values in one run with pH replica exchange:

- The structure is PDB [3LZT](3LZT.pdb).
- The seven Asp, the two Glu and His 15 titrate.
- The force field is amber10. The solvent is TIP3P water with 0.1 M NaCl, in a truncated octahedron.
- The titration uses the NCMC engine with its default settings. Each move is a switch of 40 ps in explicit
  water.

Eight replicas run at the same time. Each of them has its own pH value and its own MPI rank with one GPU. After
every titration sweep, replicas at neighboring pH values try to swap their pH. A conformation that was reached
at one pH therefore also contributes to the sampling at the others.

This keeps the titration curves of coupled sites smooth, for example those of the catalytic pair Glu 35 and
Asp 52. With an independent run at each pH, every run would stay in the conformation in which it started.

## Running it

[`run_ph_remd.py`](run_ph_remd.py) needs `mpi4py`, built against the MPI of your cluster (see the installation
notes in the README of the repository). Start one rank for each pH value. Run the script through `mpi4py`, so
that an error on one rank ends all of them:

```bash
mpirun -n 8 python -m mpi4py run_ph_remd.py
```

For example, in a PBS job on eight nodes with one GPU each:

```bash
#PBS -l select=8:mpiprocs=1
#PBS -l walltime=13:00:00
cd $PBS_O_WORKDIR
mpirun -n 8 python -m mpi4py run_ph_remd.py
```

If the nodes have several GPUs, the ranks on a node take its GPUs in turn (`replicaPlatform()`). If the launcher
already gives each rank its own GPU through `CUDA_VISIBLE_DEVICES`, the rank uses that one. The run stops if a
node with several GPUs has more ranks than GPUs. If you set `gpusPerNode` to the number of GPUs of a node, it
also stops if there are fewer ranks than GPUs. The *Supercomputers* pages of the documentation
(`docs/supercomputers/`) contain job scripts that were tested on specific machines.

The settings that you may want to change are at the top of the script. They are the pH ladder, the residues that
titrate, the duration of a job, and the length of the equilibration in the first job. A job stops by itself
after `jobTime`, which is 12 hours. On GH200 GPUs, this is enough for 10 ns of equilibration and about 620
titration sweeps of every replica. One sweep takes about 67 seconds. The equilibration has to fit into the
first job. For a first test, use a tenth of both times.

In explicit water, a protein titrates as if the pH were lower than the value that you set. In this box, the
difference is about 1.15 pH units. The page on the net charge in the user guide (`docs/guide/net-charge.md`)
explains the reason. The ladder from 1 to 8 therefore covers the range from about −0.15 to 6.85. The
analysis takes the difference into account, so the pKa values that it prints are corrected.

**To continue a run**, submit the same script again in the same folder. It recognizes the run by its
`exchange.log`, loads the restart files, and continues where the last job stopped. If that job was killed, the
script continues from the files that were saved last, at most one hour before. The rounds after that point are
run again. To start a new run, use another folder.

The run writes the following files. `<rank>` goes from 0 to 7, and `<job>` is the number of the job, starting
at 1.

| file | contents |
|------|---------------|
| `job<job>_replica_<rank>.pro` | The protonation states at every titration sweep. |
| `job<job>_replica_<rank>.xtc` | A frame every `frameInterval` steps, which is one for each sweep. |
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

To look at the structures at one pH, sort the frames of the eight trajectories of a job by pH:

```bash
protonica demux "job1_replica_*.xtc" --out-prefix job1_pH_
```

This writes one trajectory for each pH, from `job1_pH_1.0.xtc` to `job1_pH_8.0.xtc`. Each trajectory has a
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

The table shows the pKa values from one job on eight GH200 GPUs, with 622 sweeps of every replica. The column
for ff19SB comes from the same script with another force field (see below), in one job of 16 hours with 889
sweeps.

| site    | amber10 in TIP3P | ff19SB in OPC | experiment |
|---------|------------------|---------------|------------|
| Glu 7   | 2.9 ± 0.2        | 3.3 ± 0.2     | 2.6        |
| His 15  | 3.9 ± 0.3        | 4.2 ± 0.1     | 5.5        |
| Asp 18  | 2.3 ± 0.1        | 2.4 ± 0.2     | 2.8        |
| Glu 35  | 6.6 ± 0.4        | 4.8 ± 0.6     | 6.1        |
| Asp 48  | 1.7 ± 0.4        | 1.5 ± 0.3     | 1.4        |
| Asp 52  | 4.8 ± 0.4        | 5.3 ± 0.3     | 3.6        |
| Asp 66  | 1.5 ± 0.3        | −0.2 ± 0.4    | 1.2        |
| Asp 87  | 2.0 ± 0.1        | 2.3 ± 0.5     | 2.2        |
| Asp 101 | 3.7 ± 0.1        | 4.9 ± 0.6     | 4.5        |
| Asp 119 | 3.5 ± 0.2        | 3.4 ± 0.2     | 3.5        |

The experimental values were measured by NMR (Webb et al., *Proteins* 2011, **79**, 685). Compared with them,
the RMSE is 0.7 pKa units with amber10 and 1.0 with ff19SB. In both force fields, His 15 is too acidic and Asp
52 is too basic. For His 15 in amber10 we also calculated the free energy without any switches, with the protein
held in its crystal structure. This gives a pKa of about 4 as well, so the switches are not the reason. It can
be the force field, or the run may be too short for this residue.

Both runs are too short for converged values. With amber10, most of the acids titrate in the replicas between pH
3 and 5 of the ladder, and only 8 to 9 % of the swaps are accepted there. Only one of the replicas therefore
went over the whole ladder and back. With ff19SB, none of them did.

In both runs, some sites rarely changed their state. With amber10, Glu 35, Asp 48 and Asp 66 changed it 12 to 25
times in all replicas together. With ff19SB, Glu 35, Asp 48, Asp 52, Asp 66 and Asp 101 changed it 8 to 24
times. The pKa values of these sites are uncertain by more than the errors in the table.

The table also contains the error of the correction for the box. With 1 nm of padding, the values are still too
high by 0.35 to 0.45 units in TIP3P and too low by 0.18 units in OPC (see `docs/guide/net-charge.md`). With the
measured offsets, the RMSE is 0.8 to 0.9 with amber10 and 1.0 with ff19SB. The runs therefore do not show which
force field is better for lysozyme.

For your own protein, continue the run with more jobs, and add pH values in the range in which most of its sites
titrate.

## With ff19SB

To run the example with ff19SB, change two lines of the script. The first one names the files of the force
field, and the second one the water:

```python
forcefield = CpHForceField("ff19SB-constph.xml", "amber19/opc.xml")
...
    modeller.addSolvent(forcefield, model="opc", padding=1.0*nanometers, boxShape="octahedron",
                        ionicStrength=0.1*molar)
```

Fewer switches are accepted in OPC water than in TIP3P (3.7 % instead of 6.5 % in these runs), so give the run
more time. For the run in the table, `jobTime` was 16 hours. The time limit in the queue has to be longer as
well. The offset of the box is 1.54 pH units with ff19SB. The ladder from 1 to 8 therefore covers the range from
about −0.5 to 6.5.

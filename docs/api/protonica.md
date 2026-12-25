# The `protonica` package

```{eval-rst}
.. automodule:: protonica
   :no-members:
```

| Name | What it is |
| --- | --- |
| {class}`~protonica.cphforcefield.CpHForceField` | the force field, with the protonation states of its titratable residues |
| {class}`~protonica.modeller.CpHModeller` | prepares a structure (hydrogens, chain ends, solvent) and hands out its titration sites |
| {class}`~protonica.cphsimulation.CpHSimulation` | the simulation |
| {class}`~protonica.ncmc.NCMCEngine` | how a titration move is carried out: the length of the switch, what is held fixed |
| {class}`~protonica.moves.MoveSet` | the moves that a titration sweep is made of |
| {class}`~protonica.prescreen.InherentPKaPrescreen` | stops hopeless moves before their switch is run |
| {class}`~protonica.referenceenergies.ReferenceEnergies` | a table of reference energies |
| {class}`~protonica.reporters.ProtonationReporter` | writes the protonation states to a log |
| {class}`~protonica.reporters.FrameLogReporter` | writes them beside a trajectory, frame by frame |
| {class}`~protonica.replica_exchange.PHReplicaExchange` | replica exchange in pH |
| {func}`~protonica.replica_exchange.replicaPlatform` | a GPU for each of its replicas |
| {class}`~protonica.analysis.TitrationCurves` | titration curves and p*K*ₐ values from the logs |
| {data}`~protonica.DATA_DIR` | the bundled data: the force fields, the model compounds, the experimental p*K*ₐ values, the reference energies |

Everything else is imported from its module, which the page that describes it names.

(the-protonica-command)=
## The `protonica` command

```{eval-rst}
.. automodule:: protonica.__main__
   :no-members:
```

## Constants

```{eval-rst}
.. autodata:: protonica.DATA_DIR
   :no-value:

.. autodata:: protonica.__version__
```

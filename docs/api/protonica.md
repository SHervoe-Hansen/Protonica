# The `protonica` package

```{eval-rst}
.. automodule:: protonica
   :no-members:
```

| Name | What it is |
| --- | --- |
| {class}`~protonica.cphforcefield.CpHForceField` | The force field, with the protonation states of its titratable residues. |
| {class}`~protonica.modeller.CpHModeller` | Prepares a structure (hydrogens, chain ends, solvent) and returns its titration sites. |
| {class}`~protonica.cphsimulation.CpHSimulation` | The simulation. |
| {class}`~protonica.ncmc.NCMCEngine` | Defines how a titration move is carried out, for example the length of the switch and the atoms that are held fixed. |
| {class}`~protonica.moves.MoveSet` | Defines the moves of a titration sweep. |
| {class}`~protonica.prescreen.InherentPKaPrescreen` | Stops moves that have little chance of being accepted before their switch is run. |
| {class}`~protonica.referenceenergies.ReferenceEnergies` | A table of reference energies. |
| {class}`~protonica.reporters.ProtonationReporter` | Writes the protonation states to a log. |
| {class}`~protonica.reporters.FrameLogReporter` | Writes the protonation states of every frame of a trajectory to a separate log. |
| {class}`~protonica.replica_exchange.PHReplicaExchange` | Runs a replica exchange in pH. |
| {func}`~protonica.replica_exchange.replicaPlatform` | Selects a GPU for each replica. |
| {class}`~protonica.analysis.TitrationCurves` | Calculates titration curves and p*K*ₐ values from the logs. |
| {data}`~protonica.DATA_DIR` | The folder with the bundled data. It contains the force fields, the model compounds, the experimental p*K*ₐ values and the reference energies. |

Everything else has to be imported from its module. The page that describes it also names the module.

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

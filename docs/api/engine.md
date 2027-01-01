# The engine and the moves

The engine defines how a titration move is carried out, and the move set defines which moves a sweep contains.
You pass them to {class}`~protonica.cphsimulation.CpHSimulation` as `engine=` and `moveSet=`.
{doc}`../guide/titration-settings` explains how to choose their settings.

```{eval-rst}
.. autoclass:: protonica.ncmc.NCMCEngine
   :members:

.. autoclass:: protonica.moves.MoveSet
   :members:
```

# API reference

What a script is written with, by task, from the docstrings of the package. The classes come with
`from protonica import *`; a function is imported from its module, which its page names. What these are built
from is described under {doc}`../internals/index`.

```{toctree}
:maxdepth: 1

The names at the top level, and the command <protonica>
```

## Preparing a system

```{toctree}
:maxdepth: 1

CpHForceField: the force field <cphforcefield>
CpHModeller: hydrogens, water and titration sites <modeller>
TitrationSite: a site and its protonation states <sites>
ReferenceEnergies: the table a titration rests on <referenceenergies>
```

## Running it

```{toctree}
:maxdepth: 1

CpHSimulation: the simulation <cphsimulation>
NCMCEngine and MoveSet: how a protonation state changes <engine>
InherentPKaPrescreen: leaving out hopeless moves <prescreen>
PHReplicaExchange: runs that swap their pH <replica_exchange>
```

## Recording it

```{toctree}
:maxdepth: 1

ProtonationReporter and FrameLogReporter <reporters>
Reading a protonation log <logs>
```

## Reading the results

```{toctree}
:maxdepth: 1

TitrationCurves: fractions, titration curves and pKa <analysis>
Sorting trajectories by pH <demux>
```

## Calibrating a force field

```{toctree}
:maxdepth: 1

calibrateReferenceEnergies, CalibrationCampaign and their parts <calibration>
```

## The hybrid engine

```{toctree}
:maxdepth: 1

HybridGBEngine, a legacy engine <hybrid>
```

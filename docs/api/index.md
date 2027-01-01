# API reference

These pages describe the classes and functions that you use in a script. They are sorted by task, and their text
comes from the docstrings of the package. The {doc}`most important names <protonica>` are available after
`from protonica import *`. Everything else has to be imported from its module, which is named on its page. The
modules from which all of this is built are described under {doc}`../internals/index`.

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

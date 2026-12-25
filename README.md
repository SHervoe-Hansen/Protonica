<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/_static/protonica-banner-gradient-2x.png">
  <source media="(prefers-color-scheme: light)" srcset="docs/_static/protonica-banner-gradient-light-2x.png">
  <img alt="Protonica: constant-pH molecular dynamics for OpenMM" src="docs/_static/protonica-banner-gradient-2x.png" width="760">
</picture>

[![Tests](https://github.com/SHervoe-Hansen/Protonica/actions/workflows/tests.yml/badge.svg)](https://github.com/SHervoe-Hansen/Protonica/actions/workflows/tests.yml)
[![Python 3.12](https://img.shields.io/badge/python-3.12-5C79D6.svg)](https://www.python.org)
[![OpenMM 8.2+](https://img.shields.io/badge/OpenMM-8.2%2B-12A594.svg)](https://openmm.org)
[![constant-pH MD](https://img.shields.io/badge/constant--pH-MD-E86A44.svg)](#what-it-does)
[![License: MIT](https://img.shields.io/badge/license-MIT-14161A.svg)](LICENSE)

</div>

**Protonica** performs constant-pH molecular dynamics on top of [OpenMM](https://openmm.org). Rather
than assigning fixed protonation states, it treats protonation as a fluctuating thermodynamic degree
of freedom within a semi-grand canonical ensemble: blocks of ordinary structural dynamics are
interleaved with titration sweeps that add or remove protons at the titratable sites while the solution
pH is held fixed. The sampling is carried out in explicit solvent, so that the protonation state of
each ionizable group evolves in response to the pH, to its intrinsic p*K*ₐ, and to the electrostatic
environment imposed by the surrounding structure and water. Runs at many pH values can be coupled by
pH replica exchange, and the sampled protonation states turned into titration curves and p*K*ₐ.

## What it does

Titratable sites are identified automatically from the input structure. Aspartate and glutamate are
represented as carboxylates carrying syn/anti dummy-proton microstates, histidine as its two neutral
tautomers together with the doubly protonated form, and lysine, cysteine, and tyrosine as their
respective acid-base pairs; cysteines engaged in disulfide bonds and the side chains of residues at
chain ends are recognized and excluded from the titration. Each titration attempt is accepted or
rejected under a semi-grand canonical criterion constructed from the experimental model-compound
p*K*ₐ, a reference free energy $\Delta G_\mathrm{ref}$ calibrated for the chosen force field and
water model, and the nonequilibrium work expended during the NCMC switch.

Two titration engines decide whether a change is accepted:

- **NCMC** (the default): each change is carried out as a nonequilibrium candidate Monte Carlo switch,
  the charges moving gradually while the surroundings relax, and is accepted on the work done. It
  samples the explicit-solvent ensemble exactly.
- **Hybrid explicit/implicit solvent**: Amber's scheme (Swails, York and Roitberg, 2014). Each change is
  decided instantly on its Generalized Born energy, with the water stripped, and an accepted change is
  followed by a short relaxation of the solvent. Much cheaper per attempt, and a model rather than an
  exact sampler.

Either engine can pre-screen each attempt on an inherent p*K*ₐ before the switch is run (the two-step scheme
of Chen and Roux, as in NAMD), which skips most of the switches that stand little chance without changing what is
sampled; see `protonica.prescreen`.

The protonation states are declared in the force field's XML. With Amber ff19SB (`ff19SB-constph.xml`, OpenMM's
own `protein.ff19SB.xml` with the protonation states added) every term that differs between the protonation forms of a
residue switches with the state: Lennard-Jones parameters, bonds, angles, torsions and the CMAP map, with the types of
ff19SB's templates, and the charges, from a joint fit to the quantum electrostatic potentials of all forms that holds
a titratable side chain's main chain and CB at one charge set per residue type, so that no scaled 1-4 term across a
residue boundary changes with its state.
This covers histidine, lysine, cysteine, tyrosine (whose deprotonated state ff19SB lacks), the four-placement
carboxylates aspartate and glutamate, and the chain termini, in st-AMBER 14SB's families (one generic N- and C-terminal
charge set, and glycine's and proline's, each with one reference free energy); residues that are not titrated keep
ff19SB's own charges.

Both engines come with reference energies calibrated for amber10/TIP3P (none are calibrated for ff19SB yet). Two kinds of move are available: a
single-site protonation change, and a proton-transfer move that relocates a proton between two sites. Both are constructed to obey detailed balance without
introducing a bias from the number of representational microstates. Electrostatics are treated with
particle-mesh Ewald in explicit solvent, and the atoms allowed to relax during a switch may be
restricted to the solvent alone or extended to the entire non-titrating system. A simulation is
driven as in OpenMM: `step()` runs the molecular dynamics, `titrate()` makes one sweep of titration
attempts, and `run()` interleaves the two; the sampled protonation states are recorded in a
crash-safe log by a reporter. pH replica exchange runs one simulation per pH
(one MPI rank each) and lets neighbouring pH values swap, so that a protein samples its conformations
across the whole titration; `protonica.analysis` turns the logs of either kind of run into titration
curves and fitted p*K*ₐ, and `protonica.demux` sorts the trajectories of a replica-exchange run into one
per pH.

## Installation

Protonica is built on OpenMM (8.2+) and NumPy. OpenMM is distributed through `conda-forge` rather
than PyPI, so the recommended route is a conda/mamba environment that provides OpenMM, with Protonica
installed into it:

```bash
git clone https://github.com/SHervoe-Hansen/Protonica.git
cd Protonica
mamba env create -f environment.yml   # OpenMM, NumPy, pytest, ...
mamba activate protonica              # use the name env create prints
pip install -e .                      # install Protonica into the environment (editable)
pytest -q                             # verify (add -m 'not slow' to skip the slow MD tests)
```

The editable flag (`-e`) links the install to the source tree; omit it for an ordinary installation.
pH replica exchange also needs `mpi4py`, built against the MPI you launch jobs with (see
`environment.yml`).
The bundled data (force field, model-compound structures, reference p*K*ₐ, and calibrated reference
energies) lives inside the package and is exposed as `protonica.DATA_DIR`.

## Quickstart

A minimal constant-pH run on a capped aspartate model compound:

```python
from openmm import app, unit as u
from protonica import DATA_DIR, CpHForceField, ProtonationReporter
from protonica.calibration import buildSolvatedModelCompound

ff = CpHForceField(str(DATA_DIR / "amber10-constph.xml"))
sim = buildSolvatedModelCompound(
    app.PDBFile(str(DATA_DIR / "pdbs" / "ACE-ASP-NME.pdb")), ff,
    extraForcefieldFiles=["tip3p.xml"],
    padding=1.2 * u.nanometer, temperature=298.15 * u.kelvin,
    pressure=1.0 * u.bar, equilibrationSteps=50_000,   # the 1 bar the reference energies assume
)
sim.pH = 4.0
sim.titrationInterval = 1000                             # a titration sweep every 2 ps of MD
sim.reporters.append(ProtonationReporter("asp_states.pro", 1000, systemName="ACE-ASP-NME"))
sim.run(500_000)                                         # 1 ns of MD, 500 sweeps
print(sim.getTitrationStatistics())                      # how many of the moves were accepted

from protonica import TitrationCurves
point = TitrationCurves.fromLogs("asp_states.pro").sites[0].points[0]
print(f"protonated at pH 4.0: {point.fraction:.2f}")     # ~0.5: pH 4.0 is aspartate's pKa
```

On a GPU, also pass `platform=Platform.getPlatformByName("CUDA"), platformProperties={"Precision": "mixed"}`
(`from openmm import Platform`): single precision, OpenMM's default there, biases the titration moves, and the
simulation warns of it.

Pass `engine=HybridGBEngine()` (from `protonica.hybrid`) to `buildSolvatedModelCompound`, or to
`CpHSimulation`, to titrate with the legacy hybrid engine instead.

The reference free energies $\Delta G_\mathrm{ref}$ that enter the acceptance criterion are distributed with the
package, calibrated for the AMBER10/TIP3P combination used above, so the example titrates
quantitatively as written. Applying Protonica with a different force field or water model requires
ΔG_ref to be calibrated for that combination beforehand; the procedure is described in the
documentation.

## Where to start

1. Run the quickstart above, then [`examples/model_compound_titration/`](examples/model_compound_titration/):
   one residue, either engine, a protonated fraction of about one half at its p*K*ₐ.
2. Read the user guide's *Running constant-pH MD* page: building a protein, running, and reading
   titration curves back with `protonica.analysis`.
3. For a protein, start from [`examples/protein_ph_remd/`](examples/protein_ph_remd/) (lysozyme, hybrid
   engine, pH replica exchange, about 1.1 p*K*ₐ RMSE against experiment), or
   [`examples/anniversary_hewl/`](examples/anniversary_hewl/) for one run per pH with the NCMC engine.
4. The theory pages explain what the acceptance criterion, the switches and the reference energies are.

The calibration and validation drivers that produced the shipped reference energies, and the research
campaigns behind the method, are maintainer tools in [`dev/`](dev/README.md), outside the installed
package.

## Documentation

The docs are built with [Sphinx](https://www.sphinx-doc.org) (Furo theme). Build them locally:

```bash
pip install -r docs/requirements.txt
cd docs && make html          # → docs/_build/html/index.html
```

They cover installation, a quickstart, a user guide (running CpHMD and reading the results, the
titration settings, the hybrid engine, pH replica exchange, calibrating ΔG_ref, the anniversary
systems), the theory (the semi-grand ensemble, the acceptance criterion, NCMC switching,
move selection, and $\Delta G_\mathrm{ref}$ calibration), and a full API reference generated from the source. Read the Docs hosting is configured (`.readthedocs.yaml`).

## Examples

The [`examples/`](examples/) directory collects runnable scripts written in an instructive style,
ranging from a single capped model compound to a complete protein titrated by pH replica exchange.
Among them are the *anniversary systems*: each year, on the anniversary of the project, a new system is put through the current
version of the code. The first of these (2026) is a constant-pH titration of hen egg-white lysozyme
(HEWL) across the range pH 0–10, from which the per-residue p*K*ₐ are recovered.

## Citing

If you use Protonica, please cite it (see [`CITATION`](CITATION)).

## License

Released under the **MIT License** (see [`LICENSE`](LICENSE)).

## Acknowledgements

Developed by Stefan Hervø-Hansen with Nobuyuki Matubayasi at The University of Osaka. See
[`CONTRIBUTORS`](CONTRIBUTORS).

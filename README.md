<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/_static/protonica-banner-gradient-2x.png">
  <source media="(prefers-color-scheme: light)" srcset="docs/_static/protonica-banner-gradient-light-2x.png">
  <img alt="Protonica: constant-pH molecular dynamics for OpenMM" src="docs/_static/protonica-banner-gradient-2x.png" width="760">
</picture>

[![Tests](https://github.com/SHervoe-Hansen/Protonica/actions/workflows/tests.yml/badge.svg)](https://github.com/SHervoe-Hansen/Protonica/actions/workflows/tests.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-5C79D6.svg)](https://www.python.org)
[![OpenMM 8.4+](https://img.shields.io/badge/OpenMM-8.4%2B-12A594.svg)](https://openmm.org)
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
- **Hybrid explicit/implicit solvent** (legacy): Amber's scheme (Swails, York and Roitberg, 2014). Each change is
  decided instantly on its Generalized Born energy, with the water stripped, and an accepted change is
  followed by a short relaxation of the solvent. Much cheaper per attempt, and a model rather than an
  exact sampler; it is kept for comparison with Amber.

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

Both engines come with reference energies calibrated for amber10/TIP3P, and the NCMC engine with a set for
ff19SB in OPC water. Two kinds of move are available: a single-site protonation change, and a proton-transfer
move that relocates a proton between two sites. Both are constructed to obey detailed balance without
introducing a bias from the number of representational microstates. Electrostatics are treated with
particle-mesh Ewald in explicit solvent. During a switch every atom relaxes with the charges, unless
the titrating residues or the whole solute are held fixed. A simulation is
driven as in OpenMM: `step()` runs the molecular dynamics, `titrate()` makes one sweep of titration
attempts, and `run()` interleaves the two; the sampled protonation states are recorded in a
crash-safe log by a reporter. pH replica exchange runs one simulation per pH
(one MPI rank each) and lets neighboring pH values swap, so that a protein samples its conformations
across the whole titration; `protonica.analysis` turns the logs of either kind of run into titration
curves and fitted p*K*ₐ, and `protonica.demux` sorts the trajectories of a replica-exchange run into one
per pH.

## Installation

Protonica needs Python 3.11 or newer, OpenMM 8.4 or newer, and NumPy. The environment file installs them from
`conda-forge`, and Protonica goes into that environment:

```bash
git clone https://github.com/SHervoe-Hansen/Protonica.git
cd Protonica
mamba env create -f environment.yml  # OpenMM, NumPy, pytest, ...
mamba activate protonica             # use the name env create prints
pip install -e .                     # install Protonica into the environment (editable)
pytest -q                            # verify (add -m 'not slow' to skip the slow MD tests)
```

The editable flag (`-e`) links the install to the source tree; omit it for an ordinary installation.
Other versions than those can be chosen freely: the page on installation (`docs/installation.md`) has a table of what goes together.
Without conda, install OpenMM first: `pip install "openmm[cuda12]"` for an NVIDIA GPU, or `pip install openmm` for the
CPU alone. `pip install .` does not do that by itself, because `pip` cannot tell which GPU a machine has.
pH replica exchange also needs `mpi4py`, built against the MPI you launch jobs with (see
`environment.yml`), and the figure of the titration curves needs `matplotlib`.
The bundled data (force field, model-compound structures, reference p*K*ₐ, and calibrated reference
energies) lives inside the package and is exposed as `protonica.DATA_DIR`.

## Quickstart

A Protonica script is an OpenMM script in which the force field, the modeller and the simulation are Protonica's.
This one titrates an aspartate between two caps at its p*K*ₐ, where it holds its proton half of the time. It is
[`examples/model_compound_titration/titrate_model_compound.py`](examples/model_compound_titration/titrate_model_compound.py),
and it runs from any folder:

```python
from openmm import *
from openmm.app import *
from openmm.unit import *
from protonica import *

# ============================ EDIT ME ============================
residue = "ASP"                         # ASP  CYS  GLU  HIS  LYS  TYR
pH = 4.0                                # their pKa: 4.0  8.5  4.4  6.4  10.4  9.6
# =================================================================
temperature = 298.15*kelvin

# The structure, with the hydrogens of every protonation state, in a box of water.
pdb = PDBFile(str(DATA_DIR / "pdbs" / f"ACE-{residue}-NME.pdb"))
forcefield = CpHForceField("amber10-constph.xml", "tip3p.xml")
modeller = CpHModeller(pdb.topology, pdb.positions)
modeller.addTitratableHydrogens(forcefield)
modeller.addSolvent(forcefield, model="tip3p", padding=1.2*nanometers, neutralize=False)
sites = modeller.getTitrationSites()

# The system, under the conditions the reference energies were calibrated for: PME with a
# cutoff of 1 nm, 298.15 K and 1 bar.
system = forcefield.createSystem(modeller.topology, nonbondedMethod=PME,
                                 nonbondedCutoff=1.0*nanometers, constraints=HBonds)
system.addForce(MonteCarloBarostat(1.0*bar, temperature))
integrator = LangevinMiddleIntegrator(temperature, 1.0/picosecond, 2.0*femtoseconds)

# The simulation. Every 1000 steps (2 ps) of run(), the sites try to change their state.
simulation = CpHSimulation(modeller.topology, system, integrator, sites, pH=pH,
                           titrationInterval=1000)
simulation.context.setPositions(modeller.positions)

simulation.minimizeEnergy()
simulation.context.setVelocitiesToTemperature(temperature)
simulation.step(50_000)                 # 100 ps of dynamics alone, for the density
simulation.run(20_000)                  # dynamics and titration, not recorded

simulation.reporters.append(ProtonationReporter("states.pro", 1000))
simulation.run(500_000)                 # 1 ns of dynamics, 500 titration sweeps
print(simulation.getTitrationStatistics())

# The protonated fraction, from the record.
point = TitrationCurves.fromLogs("states.pro").sites[0].points[0]
print(f"{residue} at pH {pH:g}: {point.fraction:.2f} +/- {point.sem:.2f} protonated")
```

`step(n)` runs `n` steps of dynamics and never changes a protonation state. `run(n)` runs `n` steps as well, and
makes a titration sweep every `titrationInterval` of them; `titrate()` makes one sweep.

The reference free energies $\Delta G_\mathrm{ref}$ that enter the acceptance criterion are distributed with the
package, calibrated for the AMBER10/TIP3P combination used above, so the example titrates
quantitatively as written, and for ff19SB in OPC water. A simulation finds the set of its force field and its
water by itself. Another force field, another water model or a residue of your own needs a
calibration first. `protonica calibrate` does that, in one job or in many that can be stopped, and
titrates the model compounds with the result; the user guide's page on calibration says how.

## Where to start

1. Run the quickstart above.
2. Read the user guide's *Coming from OpenMM* page for what is different, and *Running constant-pH MD* for
   the choices behind a run: building a protein, running, and reading titration curves back.
3. For a protein, start from [`examples/anniversary_hewl/`](examples/anniversary_hewl/) (one run per pH with the
   NCMC engine), or from [`examples/protein_ph_remd/`](examples/protein_ph_remd/) (lysozyme by pH replica
   exchange, with the legacy hybrid engine; the user guide's page on replica exchange has the settings for NCMC).
4. The theory pages explain what the acceptance criterion, the switches and the reference energies are.

The scripts that keep the repository in order, and the one that makes the constant-pH ff19SB from OpenMM's, are in
[`tools/`](tools/README.md), outside the installed package.

## Documentation

The docs are built with [Sphinx](https://www.sphinx-doc.org) (Furo theme). Build them locally:

```bash
pip install -r docs/requirements.txt
cd docs && make html          # → docs/_build/html/index.html
```

They cover installation, a quickstart, a user guide (what is different from OpenMM, running CpHMD and reading
the results, the titration settings, pH replica exchange, calibrating ΔG_ref, the hybrid engine, the anniversary
systems), the theory (the semi-grand ensemble, the acceptance criterion, NCMC switching,
move selection, and $\Delta G_\mathrm{ref}$ calibration), and an API reference generated from the source and
ordered by task. Read the Docs hosting is configured (`.readthedocs.yaml`).

## Examples

The [`examples/`](examples/) directory collects runnable scripts, ranging from a single capped model compound to
a complete protein titrated by pH replica exchange. The test suite runs each of them briefly.
Among them are the *anniversary systems*: each year, on the anniversary of the project, a new system is put through the current
version of the code. The first of these (2026) is a constant-pH titration of hen egg-white lysozyme
(HEWL) across the range pH 0–10, from which the per-residue p*K*ₐ are recovered.

## Questions and problems

Please open an [issue](https://github.com/SHervoe-Hansen/Protonica/issues). [`CONTRIBUTING.md`](CONTRIBUTING.md) says what to
put into it, and how to work on the code. [`CHANGELOG.md`](CHANGELOG.md) lists what is new in each version, and what is
not there yet.

## Citing

Protonica has no paper of its own yet. Until it has one, please cite the software, and OpenMM with it:
[`CITATION`](CITATION) has the text for both, and a BibTeX entry.

## License

Released under the **MIT License** (see [`LICENSE`](LICENSE)). The bundled force fields are adapted from the Chodera
laboratory's [protons](https://github.com/choderalab/protons) and from OpenMM, both under the MIT License as well (see
[`protonica/data/NOTICE.txt`](protonica/data/NOTICE.txt)).

## Acknowledgements

Developed by Stefan Hervø-Hansen with Nobuyuki Matubayasi at The University of Osaka. See
[`CONTRIBUTORS`](CONTRIBUTORS).

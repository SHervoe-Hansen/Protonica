<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/_static/protonica-banner-gradient-2x.png">
  <source media="(prefers-color-scheme: light)" srcset="docs/_static/protonica-banner-gradient-light-2x.png">
  <img alt="Protonica: constant-pH molecular dynamics for OpenMM" src="docs/_static/protonica-banner-gradient-2x.png" width="760">
</picture>

[![Tests](https://github.com/SHervoe-Hansen/Protonica/actions/workflows/tests.yml/badge.svg)](https://github.com/SHervoe-Hansen/Protonica/actions/workflows/tests.yml)
[![Documentation](https://readthedocs.org/projects/protonica/badge/?version=latest)](https://protonica.readthedocs.io)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25865862.svg)](https://doi.org/10.5281/zenodo.25865862)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-5C79D6.svg)](https://www.python.org)
[![OpenMM 8.4+](https://img.shields.io/badge/OpenMM-8.4%2B-12A594.svg)](https://openmm.org)
[![constant-pH MD](https://img.shields.io/badge/constant--pH-MD-E86A44.svg)](#what-it-does)
[![License: MIT](https://img.shields.io/badge/license-MIT-14161A.svg)](LICENSE)

</div>

**Protonica** runs constant-pH molecular dynamics with [OpenMM](https://openmm.org). In an ordinary simulation,
every acid and base keeps the protonation state that it was given at the start. With Protonica you set the pH of
the solution, and the residues bind and release protons during the run, in explicit solvent. From simulations at
several pH values you get titration curves and p*K*ₐ values.

The method samples a semi-grand canonical ensemble, in which the protonation state is a variable like the
positions of the atoms. Blocks of ordinary dynamics alternate with titration sweeps. In a sweep, the titratable
sites can gain or lose protons while the pH stays fixed. How often a group is protonated depends on the pH, on
its intrinsic p*K*ₐ, and on the electrostatic environment that the protein and the water create. Runs at many pH
values can be coupled by pH replica exchange.

## What it does

Protonica finds the titratable sites in your structure automatically. Aspartate and glutamate have four possible
places for the proton, syn and anti on each oxygen. Histidine has the doubly protonated form and its two neutral
tautomers. Lysine, cysteine and tyrosine have one protonated and one deprotonated form. Cysteines in disulfide
bonds and the side chains of residues at the chain ends are recognized and left out of the titration.

Each titration attempt is accepted or rejected with a semi-grand canonical criterion. It contains the
experimental p*K*ₐ of a model compound, a reference free energy $\Delta G_\mathrm{ref}$ that was calibrated for
the force field and the water model, and the nonequilibrium work of the NCMC switch.

There are two engines for the titration:

- **NCMC** (the default). Each change is a nonequilibrium candidate Monte Carlo switch. The charges change
  gradually while the surroundings relax, and the work that this takes decides whether the change is accepted.
  This engine samples the explicit-solvent ensemble exactly.
- **Hybrid explicit/implicit solvent** (legacy). This is the scheme of Amber (Swails, York and Roitberg, 2014).
  Each change is decided at once from its Generalized Born energy, without the water. After an accepted change,
  the solvent relaxes for a short time. An attempt is much cheaper than with NCMC, but the scheme is a model and
  not an exact sampler. It is kept for comparison with Amber.

Both engines can pre-screen each attempt with an inherent p*K*ₐ before the switch is run. This is the two-step
scheme of Chen and Roux, which is also used in NAMD. It skips most of the switches that have little chance of
being accepted, and it does not change what is sampled. See `protonica.prescreen`.

The protonation states are declared in the XML file of the force field. For Amber ff19SB this is
`ff19SB-constph.xml`, which is OpenMM's `protein.ff19SB.xml` with the protonation states added. Every term that
differs between the protonation forms of a residue changes with its state. This includes the charges,
the Lennard-Jones parameters, the bonds, angles and torsions, and the CMAP map. The atom types are those of the
ff19SB templates.

The charges in this file come from a joint fit to the quantum-mechanical electrostatic potentials of all forms
of a residue. If a residue titrates on its side chain, its main chain and CB have the same charges in every
state, with one set for each residue type. This way, no scaled 1-4 term across a residue boundary changes with
the state. Residues that are not titrated keep the original charges of ff19SB.

With ff19SB you can titrate histidine, lysine, cysteine, tyrosine, aspartate, glutamate and the chain ends. The
deprotonated state of tyrosine was added, because ff19SB does not have one. The chain ends follow the families
of st-AMBER 14SB. Each end has a generic set of charges, one set for glycine and one for proline, and there is
one reference free energy for each set.

Reference energies for amber10 in TIP3P water are included for both engines. For the NCMC engine there is also a
set for ff19SB in OPC water.

There are two kinds of move. One changes the protonation state of a single site, and the other transfers a
proton between two sites. Both obey detailed balance, and the number of microstates that represent a protonated
form does not bias the result. The electrostatics are calculated with particle-mesh Ewald in explicit solvent.
During a switch all atoms relax with the charges, unless you hold the titrating residues or the whole solute
fixed.

You run a simulation as in OpenMM. `step()` runs molecular dynamics, `titrate()` makes one sweep of titration
attempts, and `run()` alternates between the two. A reporter writes the protonation states to a crash-safe log.

pH replica exchange runs one simulation per pH, each on its own MPI rank, and swaps neighboring pH values. A
protein can then sample its conformations across the whole titration. `protonica.analysis` turns the logs of
both kinds of run into titration curves and fitted p*K*ₐ values. `protonica.demux` sorts the trajectories of a
replica-exchange run into one for each pH.

## Installation

Protonica needs Python 3.11 or newer, OpenMM 8.4 or newer, and NumPy. The environment file installs them from
`conda-forge`, and you then install Protonica into this environment:

```bash
git clone https://github.com/SHervoe-Hansen/Protonica.git
cd Protonica
mamba env create -f environment.yml  # OpenMM, NumPy, pytest, ...
mamba activate protonica             # the name printed by env create
pip install -e .                     # install Protonica into the environment (editable)
pytest -q                            # all tests (add -m 'not slow' to skip the long ones)
```

The editable flag (`-e`) links the installation to the source tree. Leave it out for an ordinary installation.
You can also use versions other than those that the environment file installs. The page on installation
(`docs/installation.md`) has a table of the versions that work together.

Without conda, you have to install OpenMM first. Use `pip install "openmm[cuda12]"` for an NVIDIA GPU, or
`pip install openmm` for the CPU only. `pip install .` does not install OpenMM for you, because `pip` cannot
tell which GPU your machine has.

pH replica exchange also needs `mpi4py`, built against the MPI that launches your jobs (see `environment.yml`).
The figure of the titration curves needs `matplotlib`. The force field, the structures of the model compounds,
the reference p*K*ₐ values and the calibrated reference energies are part of the package. They are in the folder
`protonica.DATA_DIR`.

## Quickstart

A Protonica script is an OpenMM script in which the force field, the modeller and the simulation come from
Protonica. The script below titrates an aspartate between two caps at its p*K*ₐ, where it has its proton half of
the time. It is the file
[`examples/model_compound_titration/titrate_model_compound.py`](examples/model_compound_titration/titrate_model_compound.py),
and you can run it from any folder:

```python
from openmm import *
from openmm.app import *
from openmm.unit import *
from protonica import *

# ============================ EDIT ME ============================
residue = "ASP"                         # ASP  CYS  GLU  HIS  LYS  TYR
pH = 4.0                                # pKa: 4.0  8.5  4.4  6.4  10.4  9.6
# =================================================================
temperature = 298.15*kelvin

# Build the structure with the hydrogens of all protonation states, and add a box of water.
pdb = PDBFile(str(DATA_DIR / "pdbs" / f"ACE-{residue}-NME.pdb"))
forcefield = CpHForceField("amber10-constph.xml", "tip3p.xml")
modeller = CpHModeller(pdb.topology, pdb.positions)
modeller.addTitratableHydrogens(forcefield)
modeller.addSolvent(forcefield, model="tip3p", padding=1.2*nanometers, neutralize=False)
sites = modeller.getTitrationSites()

# Create the System. The reference energies were calibrated under these conditions:
# PME with a cutoff of 1 nm, 298.15 K and 1 bar.
system = forcefield.createSystem(modeller.topology, nonbondedMethod=PME,
                                 nonbondedCutoff=1.0*nanometers, constraints=HBonds)
system.addForce(MonteCarloBarostat(1.0*bar, temperature))
integrator = LangevinMiddleIntegrator(temperature, 1.0/picosecond, 2.0*femtoseconds)

# Create the simulation. During run(), the sites try to change their state every
# 1000 steps (2 ps).
simulation = CpHSimulation(modeller.topology, system, integrator, sites, pH=pH,
                           titrationInterval=1000)
simulation.context.setPositions(modeller.positions)

simulation.minimizeEnergy()
simulation.context.setVelocitiesToTemperature(temperature)
simulation.step(50_000)                 # 100 ps of dynamics only, to relax the density
simulation.run(20_000)                  # dynamics and titration, without a record

simulation.reporters.append(ProtonationReporter("states.pro", 1000))
simulation.run(500_000)                 # 1 ns of dynamics with 500 titration sweeps
print(simulation.getTitrationStatistics())

# Calculate the protonated fraction from the recorded states.
point = TitrationCurves.fromLogs("states.pro").sites[0].points[0]
print(f"{residue} at pH {pH:g}: {point.fraction:.2f} +/- {point.sem:.2f} protonated")
```

`step(n)` runs `n` steps of dynamics and never changes a protonation state. `run(n)` also runs `n` steps, but
makes a titration sweep every `titrationInterval` steps. `titrate()` makes one sweep.

The reference free energies $\Delta G_\mathrm{ref}$ in the acceptance criterion come with the package. They are
calibrated for amber10 in TIP3P water, as used above, so the example gives quantitative results as it is. There
is also a set for ff19SB in OPC water. A simulation finds the set that belongs to its force field and its water
by itself.

For another force field, another water model or a residue of your own, you need a calibration first.
`protonica calibrate` does this in one job, or in many jobs that can be stopped and continued. It also titrates
the model compounds with the result. The page on calibration in the user guide explains the steps.

## Where to start

1. Run the quickstart above.
2. Read *Coming from OpenMM* in the user guide to see what is different. *Running constant-pH MD* then explains
   the choices behind a run, from building a protein to reading the titration curves.
3. For a protein, start from one of the examples. [`examples/anniversary_hewl/`](examples/anniversary_hewl/)
   makes one run per pH. [`examples/protein_ph_remd/`](examples/protein_ph_remd/) titrates lysozyme by pH replica
   exchange on eight GPUs.
4. The theory pages explain the acceptance criterion, the switches and the reference energies.

The folder [`tools/`](tools/README.md) contains the scripts for maintaining the repository, and the script that
makes the constant-pH ff19SB from OpenMM's ff19SB file. It is not part of the installed package.

## Documentation

The documentation is at [protonica.readthedocs.io](https://protonica.readthedocs.io). You can also build it on
your own computer, with [Sphinx](https://www.sphinx-doc.org) and the Furo theme:

```bash
pip install -r docs/requirements.txt
cd docs && make html          # creates docs/_build/html/index.html
```

It contains:

- a page on installation and a quickstart
- a user guide on the differences from OpenMM, running CpHMD and reading the results, the titration settings, pH
  replica exchange, the calibration of $\Delta G_\mathrm{ref}$, the hybrid engine and the anniversary systems
- the theory of the semi-grand ensemble, the acceptance criterion, NCMC switching, move selection and the
  calibration of $\Delta G_\mathrm{ref}$
- an API reference, which is generated from the source and ordered by task

## Examples

The [`examples/`](examples/) folder contains scripts that are ready to run. They range from a single capped
model compound to a complete protein that is titrated by pH replica exchange. The test suite runs each of them
briefly.

Some of the examples are *anniversary systems*. Each year, on the anniversary of the project, a new system is
simulated with the current version of the code. The first one (2026) is a constant-pH titration of hen egg-white
lysozyme (HEWL) from pH 0 to 10, which gives the p*K*ₐ of each residue.

## Questions and problems

Please open an [issue](https://github.com/SHervoe-Hansen/Protonica/issues). [`CONTRIBUTING.md`](CONTRIBUTING.md)
explains what to write in it and how to work on the code. [`CHANGELOG.md`](CHANGELOG.md) lists what is new in
each version and what is still missing.

## Citing

There is no paper about Protonica yet. Until there is one, please cite the software and OpenMM.
[`CITATION`](CITATION) has the text for both and a BibTeX entry. The DOI of Protonica is
[10.5281/zenodo.25865862](https://doi.org/10.5281/zenodo.25865862). It covers all versions and always
leads to the newest one.

## License

Protonica is released under the **MIT License** (see [`LICENSE`](LICENSE)). The bundled force fields are adapted
from the package [protons](https://github.com/choderalab/protons) of the Chodera laboratory and from OpenMM.
Both are also under the MIT License (see [`protonica/data/NOTICE.txt`](protonica/data/NOTICE.txt)).

## Acknowledgements

Protonica is developed by Stefan Hervø-Hansen with Nobuyuki Matubayasi at The University of Osaka. See
[`CONTRIBUTORS`](CONTRIBUTORS).

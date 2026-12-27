# Installation

Protonica needs Python 3.11 or newer, [OpenMM](https://openmm.org) 8.4 or newer, and NumPy. The recommended
procedure is to create a conda/mamba environment that has them, and then to install Protonica into it with `pip`.

## From a source checkout

Clone the repository, create the environment, and install the package:

```bash
git clone https://github.com/SHervoe-Hansen/Protonica.git
cd Protonica
mamba env create -f environment.yml   # OpenMM, NumPy, pytest, ...
mamba activate protonica              # use the name printed by env create
pip install -e .                      # install Protonica into the environment (editable)
```

The editable flag (`-e`) links the installed package to the source tree, so changes take effect
without reinstalling; omit it for an ordinary installation. The bundled data (the constant-pH
force field, the capped model-compound structures, the reference pKa, and the calibrated reference
energies) is packaged inside `protonica`, and so resolves identically whether Protonica is run
from the checkout or from an installed copy. Its location is exposed as `protonica.DATA_DIR`.

## Without conda

OpenMM is on PyPI as well, and has to be installed before Protonica is used. `pip install .` does not do it, because
`pip` cannot tell which GPU a machine has:

```bash
pip install "openmm[cuda12]"          # NVIDIA GPU with CUDA 12 ("openmm" alone: the CPU)
pip install .                         # in the source checkout
```

The other choices are listed on [OpenMM's page at PyPI](https://pypi.org/project/openmm/).

(which-versions-go-together)=
## Which versions go together

Every OpenMM from 8.4 on goes with every Python from 3.11 on that it is built for. The test suite passed with each of these
in December 2026, on Linux:

| | Python 3.11 | 3.12 | 3.13 | 3.14 | 3.15 |
|---|---|---|---|---|---|
| **OpenMM 8.4** | ✓ | ✓ | ✓ | ✓ | not built |
| **OpenMM 8.5** | ✓ | ✓ | ✓ | ✓ | not built |
| **OpenMM 8.6** | ✓ | ✓ | ✓ | ✓ | ✓ |

NumPy may be any version from 1.25 to 2.5. (SciPy, which OpenMM loads, asks for 1.26.4 or newer.)

So an environment can be made around whatever else has to be in it. Name the other packages, leave the versions open, and mamba
finds what fits:

```bash
mamba create -n protonica -c conda-forge "python>=3.11" "openmm>=8.4" numpy \
      matplotlib "pytest>=7" ambertools
mamba activate protonica
pip install -e .
```

| Together with | conda-forge gives, in December 2026 |
|---|---|
| AmberTools, `openmmforcefields`, MDTraj, MDAnalysis | OpenMM 8.6.1 and Python 3.14 |
| `openmm-torch` | OpenMM 8.5.2 |
| `openmm-plumed` | OpenMM 8.4.0, and only on x86 processors |

**The CUDA libraries must not be newer than the driver of the GPU.** mamba takes the newest ones, and the driver of a cluster is often older. The
first line of `nvidia-smi` names the highest CUDA version that the driver knows. If it is 13.4, say, add `"cuda-version<=13.4"` to the
packages. Whether the GPU is found, OpenMM's own test says: `python -m openmm.testInstallation`.

## Is it right?

Import the package and run the test suite:

```bash
python -c "import protonica, openmm; print('OpenMM', openmm.version.version)"
protonica --help                 # the files of a run: analyze, demux, exchanges
pytest -q                        # full suite; add -m 'not slow' to skip the long MD tests
```

## What two features need besides

- **The figure of the titration curves**, drawn by `protonica analyze` and
  {meth}`TitrationCurves.plot() <protonica.analysis.TitrationCurves.plot>`, needs `matplotlib`
  (`mamba install matplotlib`). The table of the pKa values and the files are written without it.
- **pH replica exchange** needs `mpi4py`, built against the MPI that launches the job:

  ```bash
  MPICC=$(which mpicc) pip install --no-binary=mpi4py mpi4py
  ```

  The {doc}`supercomputers/index` pages say which MPI that is on two machines, and what the launch line looks like.

```{seealso}
The {doc}`quickstart` builds and runs a first constant-pH simulation.
```

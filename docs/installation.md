# Installation

Protonica needs Python 3.12 or newer, [OpenMM](https://openmm.org) 8.4 or newer, and NumPy. The recommended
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
pip install "openmm[cuda12]"          # for an NVIDIA GPU with CUDA 12; "openmm" alone computes on the CPU
pip install .                         # in the source checkout
```

The other choices are listed on [OpenMM's page at PyPI](https://pypi.org/project/openmm/).

## Is it right?

Import the package and run the test suite:

```bash
python -c "import protonica, openmm; print('OpenMM', openmm.version.version)"
protonica --help                      # the command for the files of a run: analyze, demux, exchanges
pytest -q                             # full suite; add -m 'not slow' to skip the long MD tests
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

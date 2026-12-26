# Installation

Protonica depends on [OpenMM](https://openmm.org) (version 8.2 or newer) and NumPy. OpenMM is
distributed through `conda-forge` rather than PyPI, so the recommended procedure is to create a
conda/mamba environment that provides OpenMM and then install Protonica into it with `pip`.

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

Verify the installation by importing the package and running the test suite:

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

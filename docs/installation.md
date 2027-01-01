# Installation

Protonica needs Python 3.11 or newer, [OpenMM](https://openmm.org) 8.4 or newer, and NumPy. We recommend that
you create a conda or mamba environment with these packages and then install Protonica into it with `pip`.

## From a source checkout

Clone the repository, create the environment, and install the package:

```bash
git clone https://github.com/SHervoe-Hansen/Protonica.git
cd Protonica
mamba env create -f environment.yml   # OpenMM, NumPy, pytest, ...
mamba activate protonica              # the name printed by env create
pip install -e .                      # install Protonica into the environment (editable)
```

The editable flag (`-e`) links the installed package to the source tree, so your changes take effect without a
new installation. Leave it out for an ordinary installation.

The data files are part of the package `protonica`. They are the constant-pH force field, the structures of the
capped model compounds, the reference pKa values, and the calibrated reference energies. Protonica finds them in
the same way whether you run it from the checkout or from an installed copy. The folder is available as
`protonica.DATA_DIR`.

## Without conda

OpenMM is also available on PyPI, and you have to install it before you use Protonica. `pip install .` does not
do this for you, because `pip` cannot tell which GPU your machine has:

```bash
pip install "openmm[cuda12]"          # NVIDIA GPU with CUDA 12 (CPU: "openmm")
pip install .                         # in the source checkout
```

The [OpenMM page on PyPI](https://pypi.org/project/openmm/) lists the other options.

(which-versions-go-together)=
## Which versions go together

Every version of OpenMM from 8.4 on works with every version of Python from 3.11 on for which it is built. The
test suite passed with each of these combinations in December 2026, on Linux with x86 and with ARM processors:

| | Python 3.11 | 3.12 | 3.13 | 3.14 | 3.15 |
|---|---|---|---|---|---|
| **OpenMM 8.4** | ✓ | ✓ | ✓ | ✓ | not built |
| **OpenMM 8.5** | ✓ | ✓ | ✓ | ✓ | not built |
| **OpenMM 8.6** | ✓ | ✓ | ✓ | ✓ | ✓ |

The tests for a GPU also passed with OpenMM 8.4, 8.5 and 8.6, on a GH200 with the libraries of CUDA 12.9 and
13.4. NumPy can be any version from 1.25 to 2.5. However, OpenMM loads SciPy, which needs NumPy 1.26.4 or newer.

You can therefore build the environment around the other packages that you need. Name these packages, leave the
versions open, and mamba finds versions that fit together:

```bash
mamba create -n protonica -c conda-forge "python>=3.11" "openmm>=8.4" numpy \
      matplotlib "pytest>=7" ambertools
mamba activate protonica
pip install -e .
```

| Together with | conda-forge installs (December 2026) |
|---|---|
| AmberTools, `openmmforcefields`, MDTraj, MDAnalysis | OpenMM 8.6.1 and Python 3.14 |
| `openmm-torch` | OpenMM 8.5.2 |
| `openmm-plumed` | OpenMM 8.4.0, and only on x86 processors |

**The CUDA libraries must not be newer than the driver of your GPU.** mamba installs the newest ones, and the
driver of a cluster is often older. The first line of `nvidia-smi` shows the highest CUDA version that the
driver supports. If this is 13.4, for example, add `"cuda-version<=13.4"` to the list of packages.

If the libraries are too new, OpenMM finds the GPU, but it stops with the error
`CUDA_ERROR_UNSUPPORTED_PTX_VERSION`. A script that does not name a platform can then run with OpenCL or on the
CPU, without an error. To test the installation, run `python -m openmm.testInstallation` on a machine with the
GPU. If CUDA is missing from its list, conda may have installed a build of OpenMM without CUDA.
`conda list cuda-nvrtc` then shows no package, and another version of Python or OpenMM usually helps.

## Checking the installation

Import the package and run the test suite:

```bash
python -c "import protonica, openmm; print('OpenMM', openmm.version.version)"
protonica --help                 # lists analyze, demux, exchanges and calibrate
pytest -q                        # all tests (add -m 'not slow' to skip the long ones)
```

## Optional packages

- **Figures of the titration curves**, from `protonica analyze` or
  {meth}`TitrationCurves.plot() <protonica.analysis.TitrationCurves.plot>`, need `matplotlib`
  (`mamba install matplotlib`). The table of the pKa values and the output files do not need it.
- **pH replica exchange** needs `mpi4py`, built against the MPI that launches the job:

  ```bash
  MPICC=$(which mpicc) pip install --no-binary=mpi4py mpi4py
  ```

  The {doc}`supercomputers/index` pages say which MPI this is on two machines, and how to launch the job there.

```{seealso}
The {doc}`quickstart` builds and runs a first constant-pH simulation.
```

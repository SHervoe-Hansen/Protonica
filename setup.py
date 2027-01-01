"""Build and install the Protonica package.

OpenMM is not listed in ``install_requires``, because ``pip`` cannot tell which GPU a machine has
and would install the build for the CPU. The recommended setup is a conda or mamba environment (see
``environment.yml``). Install Protonica into it with ``pip install .``, or with ``pip install -e .``
for development (editable). On PyPI, the build of OpenMM for a GPU is an extra, which you install
with ``pip install "openmm[cuda12]"``.

The folder ``protonica/data`` is installed as package data. It contains the constant-pH force
fields, the structures of the model compounds, the reference pKa values and the calibrated reference
energies. Protonica finds them in the same way in a source checkout and in an installed copy.
"""
import re
from pathlib import Path

from setuptools import find_packages, setup

_here = Path(__file__).parent
_version = re.search(
    r'^__version__\s*=\s*["\']([^"\']+)["\']',
    (_here / "protonica" / "__init__.py").read_text(encoding="utf-8"),
    re.M,
).group(1)

_description = "Constant-pH molecular dynamics for OpenMM"
# The README is also the long description on PyPI. If a source tree has no README.md, for example a
# minimal export, the short description is used and the build does not fail.
_readme = _here / "README.md"
_url = "https://github.com/SHervoe-Hansen/Protonica"


def _asPage(readme):
    """Return the README in a form that PyPI can show.

    PyPI does not resolve relative links and does not typeset formulas. Relative links and pictures
    therefore get their address in the repository, and the only formula is written as text."""
    raw = _url.replace("github.com", "raw.githubusercontent.com")
    readme = re.sub(r'\b(src|srcset)="(?!https?:)', rf'\1="{raw}/main/', readme)
    readme = re.sub(r"\]\((?!https?:|#)", f"]({_url}/blob/main/", readme)
    return readme.replace(r"$\Delta G_\mathrm{ref}$", "ΔG_ref")


_long_description = _asPage(_readme.read_text(encoding="utf-8")) if _readme.exists() else _description

setup(
    name="protonica",
    version=_version,
    description=_description,
    long_description=_long_description,
    long_description_content_type="text/markdown",
    author="Stefan Hervø-Hansen",
    author_email="stefan@cheng.es.osaka-u.ac.jp",
    url=_url,
    project_urls={"Documentation": "https://protonica.readthedocs.io", "Issues": f"{_url}/issues", "Changelog": f"{_url}/blob/main/CHANGELOG.md"},
    license="MIT",
    packages=find_packages(include=["protonica", "protonica.*"],
                           exclude=["protonica.tests", "protonica.tests.*"]),
    package_data={"protonica": [
        "data/*.json",
        "data/*.txt",
        "data/*.xml",
        "data/pdbs/*.pdb",
        "data/reference_energies/*/*.json",
    ]},
    include_package_data=True,
    # The command `protonica` is the same as `python -m protonica`. Its subcommands are analyze,
    # demux, exchanges and calibrate.
    entry_points={"console_scripts": ["protonica = protonica.__main__:main"]},
    python_requires=">=3.11",
    install_requires=["numpy"],
    # pH replica exchange (protonica.replica_exchange) needs mpi4py. On a cluster, build it against
    # the MPI that launches the job (MPICC=$(which mpicc) pip install --no-binary=mpi4py mpi4py).
    # TitrationCurves.plot() needs matplotlib.
    extras_require={"remd": ["mpi4py"], "plot": ["matplotlib"]},
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Programming Language :: Python :: 3.13",
        "Programming Language :: Python :: 3.14",
        "Programming Language :: Python :: 3.15",
        "Topic :: Scientific/Engineering :: Chemistry",
        "Topic :: Scientific/Engineering :: Physics",
    ],
)

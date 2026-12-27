"""Packaging for Protonica.

OpenMM is deliberately omitted from ``install_requires``: ``pip`` cannot tell which GPU a machine has, and
would bring the build for the CPU. The recommended setup is a conda/mamba environment (see
``environment.yml``) into which Protonica is installed with ``pip install -e .`` (editable, for development)
or ``pip install .``. On PyPI, the build for a GPU is an extra: ``pip install "openmm[cuda12]"``.

The bundled data (the constant-pH force field, model-compound PDBs, reference pKa, and calibrated
reference energies) lives in ``protonica/data`` and is shipped as package data so it resolves
identically from a source checkout and an installed distribution.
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
# Use the README as the long (PyPI) description when present, read defensively so a build from a
# tree without README.md (before it is committed, or a minimal export) still succeeds with the short
# description instead of failing on the missing file.
_readme = _here / "README.md"
_url = "https://github.com/SHervoe-Hansen/Protonica"


def _asPage(readme):
    """The README as PyPI can show it: relative links and pictures by their address in the repository, and the one
    formula written out, since PyPI resolves no relative link and typesets no formula."""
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
    project_urls={"Issues": f"{_url}/issues", "Changelog": f"{_url}/blob/main/CHANGELOG.md"},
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
    # What `python -m protonica` runs: protonica analyze, demux, exchanges and calibrate.
    entry_points={"console_scripts": ["protonica = protonica.__main__:main"]},
    python_requires=">=3.11",
    install_requires=["numpy"],
    # pH replica exchange (protonica.replica_exchange) talks over MPI. On a cluster, build mpi4py
    # against the MPI that launches the job (MPICC=$(which mpicc) pip install --no-binary=mpi4py mpi4py).
    # TitrationCurves.plot() draws with matplotlib.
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

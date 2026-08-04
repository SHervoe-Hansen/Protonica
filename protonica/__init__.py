# protonica/__init__.py
"""Protonica: constant-pH molecular dynamics for OpenMM."""

from pathlib import Path

#: Protonica version.
__version__ = "0.1.0"

#: Absolute path to the bundled data directory, holding the constant-pH force field, the
#: model-compound PDBs, the experimental reference pKa, and the calibrated reference energies.
#: It is packaged inside ``protonica`` so it resolves identically from a source checkout and an
#: installed distribution.
DATA_DIR = Path(__file__).resolve().parent / "data"

__all__ = ["DATA_DIR", "__version__"]

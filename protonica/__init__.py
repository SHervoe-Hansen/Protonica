# protonica/__init__.py
"""
Protonica: constant-pH molecular dynamics for OpenMM.

The names that a script usually needs can be imported from this package. Import them one by one
(``from protonica import CpHSimulation``), or all at once (``from protonica import *``) in the same
way as with ``from openmm.app import *``. These names are listed in ``__all__``. Everything else is
imported from its own module.

A name is only loaded when it is used for the first time. ``import protonica`` alone therefore does
not need OpenMM.
"""

from importlib import import_module
from pathlib import Path
from typing import TYPE_CHECKING

#: The version of Protonica.
__version__ = "0.10.0.dev0"

#: Absolute path of the data directory. It contains the constant-pH force fields, the PDB files of
#: the model compounds, the experimental reference pKa values and the calibrated reference energies.
#: The directory is part of the ``protonica`` package, so the path is found in the same way in a
#: source checkout and in an installed version.
DATA_DIR = Path(__file__).resolve().parent / "data"

# The names that ``from protonica import *`` imports. ``__version__`` is not among them, because it
# would replace the ``__version__`` of a script.
__all__ = [
    "DATA_DIR",
    "CpHForceField",
    "CpHModeller",
    "CpHSimulation",
    "NCMCEngine",
    "MoveSet",
    "InherentPKaPrescreen",
    "ReferenceEnergies",
    "ProtonationReporter",
    "FrameLogReporter",
    "PHReplicaExchange",
    "replicaPlatform",
    "TitrationCurves",
]

# The module of each name.
_MODULES = {
    "CpHForceField": "cphforcefield",
    "CpHModeller": "modeller",
    "CpHSimulation": "cphsimulation",
    "NCMCEngine": "ncmc",
    "MoveSet": "moves",
    "InherentPKaPrescreen": "prescreen",
    "ReferenceEnergies": "referenceenergies",
    "ProtonationReporter": "reporters",
    "FrameLogReporter": "reporters",
    "PHReplicaExchange": "replica_exchange",
    "replicaPlatform": "replica_exchange",
    "TitrationCurves": "analysis",
}

if TYPE_CHECKING:                            # the same imports for editors, which do not run the code below
    from .analysis import TitrationCurves
    from .cphforcefield import CpHForceField
    from .cphsimulation import CpHSimulation
    from .modeller import CpHModeller
    from .moves import MoveSet
    from .ncmc import NCMCEngine
    from .prescreen import InherentPKaPrescreen
    from .referenceenergies import ReferenceEnergies
    from .replica_exchange import PHReplicaExchange, replicaPlatform
    from .reporters import FrameLogReporter, ProtonationReporter


def __getattr__(name):
    if name not in _MODULES:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    try:
        value = getattr(import_module(f".{_MODULES[name]}", __name__), name)
    except ModuleNotFoundError as error:
        if error.name != "openmm":
            raise
        raise ModuleNotFoundError(
            "Protonica needs OpenMM, which is not installed automatically because pip cannot know which GPU a "
            "machine has. Install it with 'mamba install -c conda-forge openmm'. With pip, use 'pip install "
            "\"openmm[cuda12]\"' for an NVIDIA GPU or 'pip install openmm' for the CPU only.", name="openmm") from None
    globals()[name] = value                  # so that this function is called only once per name
    return value


def __dir__():
    return sorted({*globals(), *__all__})

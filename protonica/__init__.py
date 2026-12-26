# protonica/__init__.py
"""
Protonica: constant-pH molecular dynamics for OpenMM.

What a script needs is imported from here, by name (``from protonica import CpHSimulation``) or all at
once (``from protonica import *``, as ``from openmm.app import *``). The names are those of ``__all__``;
everything else is imported from its module. A name is loaded when it is first asked for, so that
``import protonica`` alone needs no OpenMM.
"""

from importlib import import_module
from pathlib import Path
from typing import TYPE_CHECKING

#: Protonica version.
__version__ = "0.9.0.dev0"

#: Absolute path to the bundled data directory, holding the constant-pH force field, the
#: model-compound PDBs, the experimental reference pKa, and the calibrated reference energies.
#: It is packaged inside ``protonica`` so it resolves identically from a source checkout and an
#: installed distribution.
DATA_DIR = Path(__file__).resolve().parent / "data"

# What ``from protonica import *`` gives. (Not __version__, which would replace a script's own.)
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

# The module each of them is in.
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

if TYPE_CHECKING:                            # the same, for an editor, which does not run what follows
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
            "Protonica needs OpenMM, which is not installed with it because pip cannot tell which GPU a machine has. "
            "Install it with 'mamba install -c conda-forge openmm', or with 'pip install \"openmm[cuda12]\"' for an "
            "NVIDIA GPU ('pip install openmm' for the CPU alone).", name="openmm") from None
    globals()[name] = value                  # asked for once
    return value


def __dir__():
    return sorted({*globals(), *__all__})

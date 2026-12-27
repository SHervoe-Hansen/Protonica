# protonica/_warnings.py
"""Warnings that point to a line of the user's script, and not to this package or OpenMM."""

import os
import sys
import warnings
from typing import Type

_HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "")

#: Whether ``warnings.warn`` can skip the files of a package. This is possible from Python 3.12 on.
_PASSES_OVER = sys.version_info >= (3, 12)


def warnTheScript(message: str, category: Type[Warning] = UserWarning) -> None:
    """
    Give a warning that points to the line of the user's script that caused it.

    This is the innermost line that is neither in this package nor in OpenMM. The files of OpenMM
    must be skipped as well, because OpenMM calls the reporters from its own files.
    """
    openmm = sys.modules.get("openmm")                          # OpenMM may be missing, because a log can be read without it
    skipped = tuple(os.path.join(os.path.dirname(os.path.abspath(file)), "")
                    for file in (_HERE, getattr(openmm, "__file__", None)) if file)
    if _PASSES_OVER:
        warnings.warn(message, category, skip_file_prefixes=skipped)
        return
    level, frame = 1, sys._getframe()
    while frame is not None and frame.f_code.co_filename.startswith(skipped):
        level, frame = level + 1, frame.f_back
    warnings.warn(message, category, stacklevel=level)

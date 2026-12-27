# protonica/_warnings.py
"""Warnings that point at the line of the script, and not at one of this package or of OpenMM."""

import os
import sys
import warnings
from typing import Type

_HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "")

#: Whether ``warnings.warn`` can pass over the files of a package by itself, as it can from Python 3.12 on.
_PASSES_OVER = sys.version_info >= (3, 12)


def warnTheScript(message: str, category: Type[Warning] = UserWarning) -> None:
    """
    Give a warning at the line of the script that has brought it about.

    That is the innermost line that is neither in this package nor in OpenMM, which calls a reporter from files of its own.
    """
    openmm = sys.modules.get("openmm")                          # (a log can be read without it)
    skipped = tuple(os.path.join(os.path.dirname(os.path.abspath(file)), "")
                    for file in (_HERE, getattr(openmm, "__file__", None)) if file)
    if _PASSES_OVER:
        warnings.warn(message, category, skip_file_prefixes=skipped)
        return
    level, frame = 1, sys._getframe()
    while frame is not None and frame.f_code.co_filename.startswith(skipped):
        level, frame = level + 1, frame.f_back
    warnings.warn(message, category, stacklevel=level)

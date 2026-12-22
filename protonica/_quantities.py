"""
Dimensional arguments: an ``openmm.unit`` quantity, or a bare number in OpenMM's unit.

The arguments that go through here take either, as OpenMM's own arguments do, and their names say
nothing about the unit: ``padding=1.2*nanometer`` and ``padding=1.2`` are the same request.
Inside, the package works with plain numbers, and what it hands back (the fields of a result, an
attribute) is a plain number as well, in the unit its description gives. :func:`inUnit` is the one
place where an argument is turned into that number.

The module itself does not import OpenMM, so that the modules which have to stay importable without
it can use it; OpenMM is looked at only when a quantity is actually passed.
"""
import math
from typing import Any, Optional

import numpy as np

__all__ = ["inUnit"]


def inUnit(value: Any, unit: str, name: str, optional: bool = False) -> Optional[float]:
    """
    Return a dimensional argument as a plain number in ``unit``.

    Parameters
    ----------
    value : openmm.unit.Quantity or number
        A quantity of a compatible unit, or a bare number, which is taken to be in ``unit``
        already. Anything ``float()`` turns into one number counts as a number (an int, a numpy
        scalar, a zero-dimensional array), except a bool and a string.
    unit : str
        The name of the unit in :mod:`openmm.unit` that the package works in for this argument
        (``"nanometer"``, ``"bar"``, ``"kelvin"``, ``"molar"``), which is also what a bare number
        means.
    name : str
        The argument's name, for the error.
    optional : bool, default=False
        Whether the argument may be left out: ``None`` then stays ``None``.

    Returns
    -------
    float or None

    Raises
    ------
    TypeError
        If ``value`` is a quantity of another dimension, is neither a quantity nor a number, or is
        ``None`` for an argument that has to be given.
    """
    if value is None:
        if optional:
            return None
        raise TypeError(f"{name} has to be given: an openmm.unit quantity, or a number in {unit}.")
    if hasattr(value, "value_in_unit"):
        from openmm import unit as openmm_unit
        target = getattr(openmm_unit, unit)
        if not value.unit.is_compatible(target):
            raise TypeError(f"{name} must be a quantity compatible with {unit}, or a bare number "
                            f"(taken to be in {unit}); got a quantity in {value.unit.get_name()}.")
        return float(value.value_in_unit(target))
    refusal = TypeError(f"{name} must be an openmm.unit quantity or a number (taken to be in "
                        f"{unit}), got {type(value).__name__}.")
    if isinstance(value, (bool, str, bytes)) or getattr(value, "ndim", 0) != 0:
        raise refusal
    try:
        return float(value)
    except (TypeError, ValueError):
        raise refusal from None


def checkedPH(pH: Any) -> Optional[float]:
    """
    Return a pH as a float (``None`` stays ``None``, the pH not being set), or refuse it.

    ``float()`` alone would take ``"7"``, and ``True`` as 1.0, and let through a pH that is not a
    number at all, under which every comparison of the acceptance is false: a run that accepts
    nothing and says nothing.

    Raises
    ------
    TypeError
        If ``pH`` is not a number (a string, bytes or a bool included).
    ValueError
        If it is not finite.
    """
    if pH is None:
        return None
    refusal = TypeError(f"The pH has to be a number, not {pH!r}.")
    if isinstance(pH, (bool, np.bool_, str, bytes, bytearray, memoryview)):
        raise refusal
    try:
        value = float(pH)
    except (TypeError, ValueError, OverflowError):
        raise refusal from None
    if not math.isfinite(value):
        raise ValueError(f"The pH has to be a finite number, not {pH!r}.")
    return value

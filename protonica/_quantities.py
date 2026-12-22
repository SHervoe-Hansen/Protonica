"""
Dimensional arguments: an ``openmm.unit`` quantity, or a bare number in OpenMM's unit.

Every public argument with a dimension takes either, as OpenMM's own arguments do, and its name
says nothing about the unit: ``padding=1.2*nanometer`` and ``padding=1.2`` are the same request.
Inside, the package works with plain numbers, and what it hands back (the fields of a result, an
attribute) is a plain number as well, in the unit its description gives. :func:`inUnit` is the one
place where an argument is turned into that number.

The module itself does not import OpenMM, so that the modules which have to stay importable without
it can use it; OpenMM is looked at only when a quantity is actually passed.
"""
import numbers
from typing import Any, Optional

__all__ = ["inUnit"]


def inUnit(value: Any, unit: str, name: str) -> Optional[float]:
    """
    Return a dimensional argument as a plain number in ``unit``.

    Parameters
    ----------
    value : openmm.unit.Quantity, number or None
        A quantity of a compatible unit, or a bare number, which is taken to be in ``unit``
        already. ``None`` stays ``None``, for an argument that may be left out.
    unit : str
        The name of the unit in :mod:`openmm.unit` that the package works in for this argument
        (``"nanometer"``, ``"bar"``, ``"kelvin"``, ``"molar"``), which is also what a bare number
        means.
    name : str
        The argument's name, for the error.

    Returns
    -------
    float or None

    Raises
    ------
    TypeError
        If ``value`` is a quantity of another dimension, or neither a quantity nor a number.
    """
    if value is None:
        return None
    if hasattr(value, "value_in_unit"):
        from openmm import unit as openmm_unit
        target = getattr(openmm_unit, unit)
        if not value.unit.is_compatible(target):
            raise TypeError(f"{name} must be a quantity compatible with {unit}, or a bare number "
                            f"(taken to be in {unit}); got a quantity in {value.unit.get_name()}.")
        return float(value.value_in_unit(target))
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise TypeError(f"{name} must be an openmm.unit quantity or a number (taken to be in "
                        f"{unit}), got {type(value).__name__}.")
    return float(value)

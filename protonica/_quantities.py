"""
Arguments with a unit, given as an ``openmm.unit`` quantity or as a bare number.

Both forms are accepted, as for the arguments of OpenMM itself, and a bare number is in the unit of
OpenMM. For example, ``padding=1.2*nanometer`` and ``padding=1.2`` mean the same. The names of the
arguments do not mention the unit. Inside the package, all values are plain numbers. The fields of a
result and the attributes are plain numbers as well, in the unit that their description gives. All
arguments with a unit are converted by :func:`inUnit`.

This module does not import OpenMM, because it is also used by modules that must work without it.
OpenMM is only imported when a quantity is passed.
"""
import math
import operator
from typing import Any, Optional

import numpy as np

__all__ = ["inUnit"]


def inUnit(value: Any, unit: str, name: str, optional: bool = False) -> Optional[float]:
    """
    Return a dimensional argument as a plain number in ``unit``.

    Parameters
    ----------
    value : openmm.unit.Quantity or number
        A quantity with a compatible unit, or a bare number that is already in ``unit``. Anything
        that ``float()`` converts to one number counts as a number (an int, a NumPy scalar, a
        zero-dimensional array), except a bool and a string.
    unit : str
        The name of the unit in :mod:`openmm.unit` that the package uses for this argument
        (``"nanometer"``, ``"bar"``, ``"kelvin"``, ``"molar"``, or a power, ``"nanometer**-3"``). A
        bare number is taken to be in this unit.
    name : str
        The name of the argument, for the error message.
    optional : bool, default=False
        Whether the argument can be omitted. ``None`` is then returned as ``None``.

    Returns
    -------
    float or None

    Raises
    ------
    TypeError
        If ``value`` is a quantity with another dimension, if it is neither a quantity nor a number,
        or if it is ``None`` and the argument is not optional.
    """
    if value is None:
        if optional:
            return None
        raise TypeError(f"{name} is missing. Give an openmm.unit quantity or a number in {unit}.")
    if hasattr(value, "value_in_unit"):
        from openmm import unit as openmm_unit
        base, _, power = unit.partition("**")
        target = getattr(openmm_unit, base) ** int(power or 1)
        if not value.unit.is_compatible(target):
            raise TypeError(f"{name} must be a quantity compatible with {unit} or a number in {unit}, got a "
                            f"quantity in {value.unit.get_name()}.")
        return float(value.value_in_unit(target))
    refusal = TypeError(f"{name} must be an openmm.unit quantity or a number in {unit}, got "
                        f"{type(value).__name__}.")
    if isinstance(value, (bool, str, bytes)) or getattr(value, "ndim", 0) != 0:
        raise refusal
    try:
        return float(value)
    except (TypeError, ValueError):
        raise refusal from None


def checkedCount(value: Any, name: str, least: int = 0, of: str = "", hint: str = "") -> int:
    """
    Return a count (of steps, of sweeps) as an ``int`` of at least ``least``, or raise an error.

    ``int()`` alone is not enough, because it turns 2.5 into 2 and ``True`` into 1. A run would then
    have a different length than the user asked for, without any message. These values are accepted:

    * an ``int`` or an equivalent type, such as a NumPy integer
    * a float without a fraction (``1e6``, or a NumPy float of any width), which ``step()`` of
      OpenMM accepts as well
    * a NumPy array without dimensions that contains one such number (``np.array(5)``), which can
      result from arithmetic with NumPy numbers

    An array with a shape (``np.array([5])``) is refused, and so are other kinds of numbers (a
    ``Fraction``, a ``Decimal``).

    Parameters
    ----------
    value
        The value to check.
    name : str
        The name of the argument, for the error message.
    least : int, default=0
        The smallest allowed value.
    of : str, optional
        What is counted. It is added to the error message (``" of MD steps"``).
    hint : str, optional
        What to do instead. It is added to the error message for a number that is too small.

    Raises
    ------
    TypeError
        If ``value`` is not a whole number (a bool, a float with a fraction, a string).
    ValueError
        If ``value`` is smaller than ``least``.
    """
    refusal = TypeError(f"{name} must be a whole number{of}, not {value!r}.")
    if isinstance(value, np.ndarray) and value.ndim == 0:
        value = value[()]                                  # take the number out of the array
    if isinstance(value, (bool, np.bool_)):
        raise refusal
    if isinstance(value, (float, np.floating)):
        # Refuse a fraction, an infinity and NaN. The value is checked in its own type, because
        # float() could round away the fraction of a wider NumPy float.
        if not np.isfinite(value) or value != np.floor(value):
            raise refusal
        value = int(value)
    else:
        try:
            value = operator.index(value)
        except TypeError:
            raise refusal from None
    if value < least:
        raise ValueError(f"{name} must be at least {least}, not {value}{hint}.")
    return value


def checkedNumber(value: Any, what: str) -> float:
    """
    Return a number without a unit as a ``float``, or raise an error.

    ``what`` is the name of the number in the error message. ``float()`` alone is not enough. It
    accepts ``"7"``, it turns ``True`` into 1.0, and it lets ``nan`` pass, for which every
    comparison is false.

    Raises
    ------
    TypeError
        If ``value`` is not a number. This includes a string, bytes, a bool and ``None``.
    ValueError
        If ``value`` is not finite.
    """
    refusal = TypeError(f"{what} must be a number, not {value!r}.")
    if isinstance(value, (bool, np.bool_, str, bytes, bytearray, memoryview)):
        raise refusal
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        raise refusal from None
    if not math.isfinite(number):
        raise ValueError(f"{what} must be a finite number, not {value!r}.")
    return number


def checkedPH(pH: Any, what: str = "The pH") -> Optional[float]:
    """
    Return a pH as a float, or raise the same errors as :func:`checkedNumber`.

    ``None`` means that the pH is not set, and it is returned as ``None``. If the pH were NaN, a run
    would accept no moves and give no message. ``what`` is the name of the number in the error
    message, because the pKa of a model compound is checked here as well.
    """
    return None if pH is None else checkedNumber(pH, what)

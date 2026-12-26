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
        A quantity of a compatible unit, or a bare number, which is taken to be in ``unit``
        already. Anything ``float()`` turns into one number counts as a number (an int, a numpy
        scalar, a zero-dimensional array), except a bool and a string.
    unit : str
        The name of the unit in :mod:`openmm.unit` that the package works in for this argument
        (``"nanometer"``, ``"bar"``, ``"kelvin"``, ``"molar"``, or a power, ``"nanometer**-3"``), which
        is also what a bare number means.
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
        base, _, power = unit.partition("**")
        target = getattr(openmm_unit, base) ** int(power or 1)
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


def checkedCount(value: Any, name: str, least: int = 0, of: str = "", hint: str = "") -> int:
    """
    Return a count (of steps, of sweeps) as an ``int`` no smaller than ``least``, or refuse it.

    ``int()`` alone would cut 2.5 down to 2 and take ``True`` as 1, and a run of another length
    than the one written would say nothing. Taken are an ``int`` and what stands for one (a NumPy
    integer), and a float with no fraction (``1e6``, a NumPy float of any width), which OpenMM's
    ``step()`` takes as well; a NumPy array without dimensions that holds one such number
    (``np.array(5)``, what arithmetic on NumPy numbers can leave) is taken for it, an array with
    a shape (``np.array([5])``) is not. Other kinds of number (a ``Fraction``, a ``Decimal``) are
    not.

    Parameters
    ----------
    value
        What was given.
    name : str
        The name it was given under, for the message.
    least : int, default=0
        The smallest value allowed.
    of : str, optional
        What is counted, appended to the refusal (``" of MD steps"``).
    hint : str, optional
        What to do instead, appended to the refusal of a number that is too small.

    Raises
    ------
    TypeError
        If ``value`` is not a whole number (a bool, a float with a fraction, a string).
    ValueError
        If it is smaller than ``least``.
    """
    refusal = TypeError(f"{name} has to be a whole number{of}, not {value!r}.")
    if isinstance(value, np.ndarray) and value.ndim == 0:
        value = value[()]                                  # an array of one number is that number
    if isinstance(value, (bool, np.bool_)):
        raise refusal
    if isinstance(value, (float, np.floating)):
        # A fraction, an infinity, not a number. Asked of the number as it is: float() of a wider
        # one would round its fraction away first.
        if not np.isfinite(value) or value != np.floor(value):
            raise refusal
        value = int(value)
    else:
        try:
            value = operator.index(value)
        except TypeError:
            raise refusal from None
    if value < least:
        raise ValueError(f"{name} has to be at least {least}, not {value}{hint}.")
    return value


def checkedNumber(value: Any, what: str) -> float:
    """
    Return a number without a unit as a ``float``, or refuse it. ``what`` names it in a refusal.

    ``float()`` alone would take ``"7"``, and ``True`` as 1.0, and let through what is no number at
    all (``nan``), under which every comparison is false.

    Raises
    ------
    TypeError
        If ``value`` is not a number (a string, bytes, a bool or ``None`` included).
    ValueError
        If it is not finite.
    """
    refusal = TypeError(f"{what} has to be a number, not {value!r}.")
    if isinstance(value, (bool, np.bool_, str, bytes, bytearray, memoryview)):
        raise refusal
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        raise refusal from None
    if not math.isfinite(number):
        raise ValueError(f"{what} has to be a finite number, not {value!r}.")
    return number


def checkedPH(pH: Any, what: str = "The pH") -> Optional[float]:
    """
    Return a pH as a float (``None`` stays ``None``, the pH not being set), or refuse it as
    :func:`checkedNumber` does: under a pH that is not a number a run accepts nothing and says
    nothing. ``what`` names the number in a refusal (a model pKa is checked here too).
    """
    return None if pH is None else checkedNumber(pH, what)

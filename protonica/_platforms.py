"""
The platform and the precision of a Context.

On a GPU, OpenMM uses single precision by default. The work of a titration switch is a sum of small
differences between large energies. In single precision, the round-off in this sum biases the
titration moves (docs/theory/finite-precision.md). The Contexts of this package therefore use mixed
precision, unless the caller asks for another one (:func:`inMixedPrecision`).
"""
import os
import warnings
from typing import Any, Dict, Mapping, Optional, Tuple

import openmm as mm

__all__ = ["inMixedPrecision"]


def _refusal(platform: Any, properties: Dict[str, str], system: Optional[mm.System] = None
             ) -> Optional[mm.OpenMMException]:
    """Try to create a Context and return the error from OpenMM, or ``None`` if it works.

    Without a System, the Context is created for a single particle."""
    if system is None:
        system = mm.System()
        system.addParticle(1.0)
    try:
        mm.Context(system, mm.VerletIntegrator(0.001), platform, properties)
    except mm.OpenMMException as error:
        return error
    return None


def inMixedPrecision(platform: Optional[Any], properties: Optional[Mapping[str, str]] = None,
                     system: Optional[mm.System] = None, stacklevel: int = 2) -> Tuple[Any, Dict[str, str]]:
    """
    Return the platform and the properties for a Context in mixed precision.

    The precision is only set if the platform offers a choice and ``properties`` do not contain one.
    It is written into the properties and does not become the default of the platform, because a
    reinitialized Context is created again from the properties that it was given.

    Parameters
    ----------
    platform : openmm.Platform, optional
        If it is ``None``, the platform is the one that OpenMM would use. This is the platform in
        the environment variable ``OPENMM_DEFAULT_PLATFORM``, or else the fastest one that works on
        this machine.
    properties : dict, optional
        The platform properties that the caller wants. A precision in these properties is kept. A
        precision other than ``single`` that was set as the default of the platform
        (``setPropertyDefaultValue``) is kept as well. A default of ``single`` is also what OpenMM
        itself uses, so it is replaced.
    system : openmm.System, optional
        The System of the Context. If no platform is given, each platform is tried with this System,
        because the fastest one may not support one of its forces (for example a force from a
        plugin). The System is not changed.
    stacklevel : int, default=2
        The stack level of the warning, as for a call of :func:`warnings.warn` in this function.

    Returns
    -------
    platform : openmm.Platform
    properties : dict of {str: str}

    Raises
    ------
    ValueError
        If ``properties`` are given without a platform, or if the device of the given platform
        supports only single precision (as Apple GPUs do).
    openmm.OpenMMException
        If the given platform does not work, or if it does not have a property of the given name. If
        no platform is given and none works, the error of the last one is raised.

    Warns
    -----
    UserWarning
        If no platform is given and a GPU is skipped because it supports only single precision.
    """
    chosen = dict(properties or {})
    if platform is None and chosen:
        raise ValueError("platformProperties= belongs to a specific platform. Select this platform with "
                         "platform= as well.")
    default = os.environ.get("OPENMM_DEFAULT_PLATFORM")
    if platform is None and default:
        platform = mm.Platform.getPlatformByName(default)
    named = platform is not None
    candidates = [platform] if named else sorted(
        (mm.Platform.getPlatform(index) for index in range(mm.Platform.getNumPlatforms())),
        key=lambda each: each.getSpeed(), reverse=True)
    passedOver = None
    for platform in candidates:
        chosen = dict(properties or {})
        unasked = (not any(name.endswith("Precision") for name in chosen)       # also finds the older name "CudaPrecision"
                   and "Precision" in platform.getPropertyNames()
                   and platform.getPropertyDefaultValue("Precision") == "single")
        if unasked:
            chosen["Precision"] = "mixed"
        on = None if named else system
        refusal = _refusal(platform, chosen, on)
        if refusal is None:
            break
        singleOnly = unasked and _refusal(platform, {**chosen, "Precision": "single"}, on) is None
        if named and singleOnly:
            raise ValueError(
                f"The device of the {platform.getName()} platform only supports single precision, in which "
                "rounding errors bias the titration moves. Select another platform, for example with "
                'platform=Platform.getPlatformByName("CPU"), or accept the bias with '
                f'platform=Platform.getPlatformByName("{platform.getName()}"), platformProperties={{"Precision": '
                '"single"}.') from refusal
        if named:
            raise refusal
        if singleOnly:
            passedOver = platform.getName()
    else:
        raise refusal
    if passedOver is not None:
        warnings.warn(
            f"The GPU of the {passedOver} platform only supports single precision, in which rounding errors bias "
            f"the titration moves. The {platform.getName()} platform is used instead.",
            UserWarning, stacklevel=stacklevel)
    return platform, chosen

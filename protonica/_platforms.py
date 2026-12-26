"""
Where a Context computes, and in which precision.

On a GPU, OpenMM computes in single precision unless it is told otherwise. The work of a titration
switch is a sum of small differences between large energies, and in single precision its round-off
biases the moves that are decided on it (docs/theory/finite-precision.md). So the Contexts of this
package compute in mixed precision, unless the caller names another one: :func:`inMixedPrecision`.
"""
import os
import warnings
from typing import Any, Dict, Mapping, Optional, Tuple

import openmm as mm

__all__ = ["inMixedPrecision"]


def _refusal(platform: Any, properties: Dict[str, str], system: Optional[mm.System] = None
             ) -> Optional[mm.OpenMMException]:
    """What OpenMM says if no Context of the System can be made so, or None: it is tried. (Without a System, on one
    particle.)"""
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
    The platform and the properties for a Context that computes in mixed precision, if the platform has
    the choice and ``properties`` do not make it.

    The precision is written into the properties, and not made the default of the platform: a Context that
    is reinitialized is made anew from the properties that it was given.

    Parameters
    ----------
    platform : openmm.Platform, optional
        ``None`` takes the one that OpenMM would take: the one that the environment variable
        ``OPENMM_DEFAULT_PLATFORM`` names, or else the fastest one that works here.
    properties : dict, optional
        What the caller asks of the platform. A precision named here is kept, and so is one that was made
        the platform's default (``setPropertyDefaultValue``).
    system : openmm.System, optional
        What the Context will be of. Where no platform is named, each is tried on it: the fastest one may lack a
        force that it has (one of a plugin). It is not changed.
    stacklevel : int, default=2
        Of the warning, as for :func:`warnings.warn` called here.

    Returns
    -------
    platform : openmm.Platform
    properties : dict of {str: str}

    Raises
    ------
    ValueError
        If ``properties`` come without a platform, or if the device of the platform that was named
        computes in single precision only (the GPUs of Apple do).
    openmm.OpenMMException
        What OpenMM says of a platform that was named and does not work, or that has no property of that name; or,
        where none was named and none works, of the last one.

    Warns
    -----
    UserWarning
        If no platform was named and a GPU is passed over because it computes in single precision only.
    """
    chosen = dict(properties or {})
    if platform is None and chosen:
        raise ValueError("platformProperties= are those of one platform: name it with platform=.")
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
        unasked = (not any(name.endswith("Precision") for name in chosen)       # ("CudaPrecision", as it once was)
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
                f"The device of the {platform.getName()} platform computes in single precision only, in which "
                f"round-off biases the titration moves. Name another platform, such as "
                f"platform=Platform.getPlatformByName(\"CPU\"), or accept the bias with "
                f"platform=Platform.getPlatformByName(\"{platform.getName()}\"), "
                f"platformProperties={{\"Precision\": \"single\"}}.") from refusal
        if named:
            raise refusal
        if singleOnly:
            passedOver = platform.getName()
    else:
        raise refusal
    if passedOver is not None:
        warnings.warn(
            f"The GPU of the {passedOver} platform computes in single precision only, in which round-off biases the "
            f"titration moves. It is passed over, and the {platform.getName()} platform is taken.",
            UserWarning, stacklevel=stacklevel)
    return platform, chosen

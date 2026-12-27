"""
Validate reference energies by titrating a model compound at its pKa, where half of it should be
protonated.
"""
import dataclasses
import math
import re
import sys
import warnings
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
from openmm import unit as u

from .._quantities import inUnit
from ..cphforcefield import CpHForceField
from ..moves import _macrostate_groups
from ..referenceenergies import ReferenceEnergies
from ._box import _boxOf
from ._channels import Transformation, _channelKeys, identifyTransformations
from ._charging import CalibrationProtocol, _protocolOf
from ._compounds import _checkedPKas, _setPKas, _structureIn, _tellStrangePKas, buildSolvatedModelCompound
from ._windows import KeptPieces, fingerprintOf, fixedVolumeOf

if TYPE_CHECKING:  # only for type hints, because a runtime import would be circular
    from ..cphsimulation import CpHSimulation
    from ..titration_data import TitrationSite

#: The number of titration sweeps that are saved together (:class:`~._windows.KeptPieces`). They
#: take a few minutes on a GPU.
_PIECE = 100


def _formsOf(site: "TitrationSite", transform: Transformation) -> Tuple[Sequence[int], Sequence[int]]:
    """Return the states of the two forms of a channel. The forms are defined in the same way as for
    the moves, so a reference energy that is right for the moves is also right here."""
    forms = list(_macrostate_groups(site).values())
    protonated, = (form for form in forms if transform.protonatedState in form)
    deprotonated, = (form for form in forms if transform.deprotonatedState in form)
    return protonated, deprotonated


def titrationFraction(simulation: "CpHSimulation", transform: Transformation,
                       referenceEnergy: float, *, pH: float,
                       protocol: CalibrationProtocol, siteIndex: int = 0) -> float:
    """
    Return the fraction of the samples in which the model compound has the proton of a channel.

    Only samples in one of the two forms of the channel are counted. The function sets
    ``referenceEnergy`` for this channel of the simulation
    (:meth:`~protonica.cphsimulation.CpHSimulation.setReferenceEnergy`) and sets the pH. It then
    runs constant-pH MD and samples the protonation state of the site once per titration sweep. With
    the right reference energy, the fraction at ``pH = pKa`` is one half.

    The two forms are those of the two states of the transformation, and each form includes all of
    its microstates. For a carboxylic acid, they are the acid with its four placements of the proton
    and the carboxylate. For ``"HD1"`` of a histidine, they are the doubly protonated form and HIE.
    A sample in which the site is in neither form (HID for ``"HD1"``) says nothing about this
    channel and is not counted. The fraction therefore does not depend on the reference energies of
    the other channels of the site. Only the number of samples depends on them.

    Parameters
    ----------
    simulation : CpHSimulation
        The simulation of the solvated model compound, with its positions and velocities.
    transform : Transformation
        The channel to validate. It contains the key of the channel and the two states that define
        the two forms.
    referenceEnergy : float
        The ``Delta G_ref`` to test for this channel, in kJ/mol.
    pH : float
        The solution pH. Use the experimental pKa to check the half-point.
    protocol : CalibrationProtocol
        The schedule, which provides ``validationIterations`` and ``validationMDSteps``.
    siteIndex : int, default=0
        The index of the titratable site.

    Returns
    -------
    float
        The fraction in ``[0, 1]``, or ``nan`` if there was no sample in one of the two forms.
    """
    held = _heldAt(simulation, transform, referenceEnergy, pH, protocol, siteIndex)
    return sum(held) / len(held) if held else math.nan


def _heldAt(simulation: "CpHSimulation", transform: Transformation, referenceEnergy: float, pH: float, protocol: CalibrationProtocol, siteIndex: int) -> List[bool]:
    """Return whether the compound had the proton, for each sample that :func:`titrationFraction`
    counts."""
    site = simulation.titrationSites[siteIndex]
    simulation.setReferenceEnergy(site.referenceKey, float(referenceEnergy), proton=transform.key)

    simulation.pH = pH
    protonated, deprotonated = _formsOf(site, transform)

    held = []
    # States that were assigned since the last sweep are written to the Context here, as at the
    # start of every run. Without this call, step() below would run the first dynamics without them.
    simulation.run(0)
    for _ in range(protocol.validationIterations):
        # The interval between the sweeps comes from the protocol, and the titrationInterval of the
        # simulation is not used.
        simulation.step(protocol.validationMDSteps)
        simulation.titrate()
        if site.currentState in protonated or site.currentState in deprotonated:
            held.append(site.currentState in protonated)
    return held


def refineReferenceEnergy(referenceEnergy: float, fractionProtonated: float,
                            temperature: u.Quantity, *, target: float = 0.5) -> float:
    """
    Correct ``Delta G_ref`` once, so that the protonated fraction moves to its target value.

    At ``pH = pKa`` the ratio of the macrostates is ``ln(P/D) = -(Delta G_ref - Delta G_ref_true) /
    RT``. A single Newton step therefore removes the remaining bias:

        Delta G_ref' = Delta G_ref + RT * ln( f / (1 - f) )    (target = 0.5)

    This increases the reference energy if the compound is protonated too often. The relation is
    monotonic, so :func:`titrationFraction` and this correction converge if they are repeated.

    Parameters
    ----------
    referenceEnergy : float
        The current ``Delta G_ref`` in kJ/mol.
    fractionProtonated : float
        The protonated fraction at ``pH = pKa``, as returned by :func:`titrationFraction`. It is the
        fraction of the samples in the two forms of the channel, and it must be strictly between 0
        and 1.
    temperature : openmm.unit.Quantity or float
        The temperature of the simulation, which is needed for ``RT``. A bare number is in K.
    target : float, default=0.5
        The desired protonated fraction.

    Returns
    -------
    float
        The updated ``Delta G_ref`` in kJ/mol.

    Raises
    ------
    ValueError
        If ``fractionProtonated`` or ``target`` is not strictly in ``(0, 1)``.
    """
    for value, label in ((fractionProtonated, "fractionProtonated"), (target, "target")):
        if not 0.0 < value < 1.0:
            raise ValueError(f"{label} must be strictly between 0 and 1, got {value}.")
    rt = (u.MOLAR_GAS_CONSTANT_R.value_in_unit(u.kilojoule_per_mole / u.kelvin)
          * inUnit(temperature, "kelvin", "temperature"))
    observed = math.log(fractionProtonated / (1.0 - fractionProtonated))
    wanted = math.log(target / (1.0 - target))
    return referenceEnergy + rt * (observed - wanted)


@dataclass
class ChannelCalibration:
    """
    The calibration of one titratable channel. It contains the estimate and, if the channel was
    titrated, the result of the titration.

    Attributes
    ----------
    deltaG : float
        The estimate of ``G(A-) - G(AH)`` in kJ/mol. In a table, it is given for the water density
        of the table, and not for the density in the box of the compound.
    std : float
        The propagated bootstrap standard error of ``deltaG`` in kJ/mol (``nan`` if there was no
        bootstrap). It belongs to the estimate, and not to ``deltaGRefined``.
    fractionProtonated : float, optional
        The protonated fraction of the two forms of the channel at ``pH = pKa``, from the last round
        of titration (:func:`titrationFraction`). It should be 0.5. It is ``nan`` if the run was in
        neither form, and ``None`` if the channel was not titrated.
    deltaGRefined : float, optional
        The value of ``deltaG`` after the self-consistent refinement toward 50/50, in kJ/mol. It is
        ``None`` if there was no refinement, or if a refinement was not possible because the
        titration found only one form. The value contains the noise of the titration from which it
        comes.
    pKa : float, optional
        The experimental pKa at which the channel was validated.
    numTransitions : int, optional
        The number of changes between the two forms in the last round of titration. If it is below
        30, the fraction says little.
    """

    deltaG: float
    std: float
    fractionProtonated: Optional[float] = None
    deltaGRefined: Optional[float] = None
    pKa: Optional[float] = None
    numTransitions: Optional[int] = None

    @property
    def value(self) -> float:
        """
        The value for the table. This is the refined value if there is one, and otherwise the
        estimate.

        Returns
        -------
        float
            ``deltaGRefined`` if it is available, otherwise ``deltaG`` (kJ/mol).
        """
        return self.deltaGRefined if self.deltaGRefined is not None else self.deltaG


def _validate_and_refine(simulation: "CpHSimulation", transform: Transformation,
                         deltaG: float, std: float, pKa: float, temperature: u.Quantity,
                         protocol: CalibrationProtocol, siteIndex: int,
                         refineRounds: int) -> ChannelCalibration:
    """
    Validate one channel by titration at ``pH = pKa``, and refine ``deltaG`` self-consistently.

    The function runs :func:`titrationFraction` at the experimental pKa. In each of ``refineRounds``
    rounds, it moves the reference energy toward a 50/50 ratio of the macrostates with
    :func:`refineReferenceEnergy`. With ``refineRounds == 0``, the estimate is validated but not
    refined. A round cannot be used for a refinement if its fraction is ``nan`` or exactly 0 or 1,
    because the sampling is not converged or the estimate is far off. The value then stays as it is,
    and a warning is given. At the end, the returned value is set in the simulation, so that the
    other channels of the site are titrated together with it.

    Parameters
    ----------
    simulation : CpHSimulation
        The simulation of the solvated model compound.
    transform : Transformation
        The channel to validate.
    deltaG, std : float
        The estimated free energy and its standard error, in kJ/mol.
    pKa : float
        The experimental pKa at which the compound is titrated.
    temperature : openmm.unit.Quantity or float
        The temperature of the simulation, which is needed for ``RT`` in the refinement. A bare
        number is in K.
    protocol : CalibrationProtocol
        The schedule, which provides the number of sweeps for the validation.
    siteIndex : int
        The index of the titratable site.
    refineRounds : int
        The number of rounds of validation and refinement. With ``0``, the value is only validated.

    Returns
    -------
    ChannelCalibration
        The estimate and the fraction from the last validation. It also contains the refined
        reference energy if ``deltaG`` was refined.
    """
    residue = simulation.titrationSites[siteIndex].referenceKey
    refined: Optional[float] = None
    fraction, held = 0.0, []  # always overwritten below, because the loop runs at least once
    for _ in range(refineRounds if refineRounds > 0 else 1):
        inForce = deltaG if refined is None else refined
        held = _heldAt(simulation, transform, inForce, pKa, protocol, siteIndex)
        fraction = sum(held) / len(held) if held else math.nan
        if refineRounds > 0 and 0.0 < fraction < 1.0:
            refined = refineReferenceEnergy(inForce, fraction, temperature)
        elif refineRounds > 0:
            found = (("neither form of the channel" if math.isnan(fraction) else
                        f"only the {'protonated' if fraction == 1.0 else 'deprotonated'} form"))
            warnings.warn(
                f"{residue}:{transform.key} was not refined{'' if refined is None else ' any further'}. The "
                f"titration at pH = pKa found {found} in {protocol.validationIterations} samples. This does not show how "
                f"wrong the reference energy of {inForce:.2f} kJ/mol is. Use more samples "
                "(CalibrationProtocol.validationIterations) or a better estimate.",
                RuntimeWarning, stacklevel=3)
    simulation.setReferenceEnergy(residue, deltaG if refined is None else refined, proton=transform.key)
    return ChannelCalibration(deltaG, std, fraction, refined, pKa, sum(one != other for one, other in zip(held, held[1:])))


@dataclass(frozen=True)
class ChannelValidation:
    """
    The result of the titration of a model compound for one reference energy
    (:func:`validateReferenceEnergies`).

    Attributes
    ----------
    compound : str
        The name of the titrated compound in ``structures``.
    residue, channel : str
        The entry of the table, as in ``table.getReferenceEnergy(residue, proton=channel)``.
    referencePKa : float
        The model pKa. The titration should give this value if the reference energy is right.
    pKa, pKaSD : float
        The pKa from the titration, corrected for the box, and its standard error. Both are ``nan``
        if the compound was found in only one form.
    pH : float
        The pH of the run.
    fraction, sem : float
        The fraction of the samples in which the proton was present, and its standard error. Only
        samples in one of the two forms of the channel are counted.
    numSamples, numTransitions : int
        The number of these samples, and the number of changes from one form to the other.
    verdict : str
        The judgment of :func:`protonica.analysis.blockAverage` on the sampling.
    boxOffset : float
        The number of pH units by which the pKa of the run was too high, because its box contains
        less water than that of the table (:func:`boxOffset`). It is ``nan`` if the offset is not
        known, and then nothing is corrected.
    referenceEnergy : float
        The reference energy that was used in the run, in kJ/mol.
    temperature : float
        The temperature of the run in K.
    note : str
        The reason why the result was not corrected for the box, if this is the case.
    """

    compound: str
    residue: str
    channel: str
    referencePKa: float
    pKa: float
    pKaSD: float
    pH: float
    fraction: float
    sem: float
    numSamples: int
    numTransitions: int
    verdict: str
    boxOffset: float
    referenceEnergy: float
    temperature: float
    note: str = ""

    @property
    def deviation(self) -> float:
        """The difference between the pKa from the titration and the model pKa, in pH units."""
        return self.pKa - self.referencePKa

    @property
    def impliedReferenceEnergy(self) -> float:
        """The reference energy with which the titration would have given the model pKa, in kJ/mol.
        Its standard error is :attr:`impliedReferenceEnergySD`."""
        return self.referenceEnergy + self._perPH * self.deviation

    @property
    def impliedReferenceEnergySD(self) -> float:
        """The standard error of :attr:`impliedReferenceEnergy`, in kJ/mol."""
        return self._perPH * self.pKaSD

    @property
    def _perPH(self) -> float:
        return u.MOLAR_GAS_CONSTANT_R.value_in_unit(u.kilojoule_per_mole / u.kelvin) * self.temperature * math.log(10.0)


def _halfPoint(pKas: Mapping[str, float]) -> float:
    """
    Return the pH at which half of a compound has all its protons.

    This is the pKa of the compound. If it can lose a proton in several ways, the value is below the
    lowest pKa. For histidine, whose two protons leave at 6.5 and 7.1, it is 6.40.
    """
    return -math.log10(sum(10.0 ** -pKa for pKa in pKas.values()))


def _titrate(simulation: "CpHSimulation", pH: float, protocol: CalibrationProtocol, kept: Optional[KeptPieces] = None,
             progress: Optional[Callable[[int, int], None]] = None) -> Tuple[np.ndarray, np.ndarray]:
    """
    Titrate a compound. Return the states of all sites after each sweep and the volumes of the box
    (nm^3).

    With ``kept``, the titration continues after the last finished stretch. ``progress`` is called
    with the number of finished sweeps and the total number.
    """
    simulation.pH = pH
    sweeps = protocol.validationIterations
    pieces: List[Dict[str, np.ndarray]] = []
    if kept is not None:
        pieces = kept.read({
            "system": fingerprintOf(simulation), "volume": fixedVolumeOf(simulation), "pH": pH, "sweeps": sweeps, "stepsPerSweep": protocol.validationMDSteps,
            "referenceEnergies": simulation.getReferenceEnergies().asDict()["residues"], "pKas": simulation.getReferencePKas()})
        if pieces:
            simulation.setProtonationStates([int(state) for state in pieces[-1]["states"][-1]])
            kept.goOn(simulation.context)
    done = sum(len(piece["states"]) for piece in pieces)
    # States that were assigned since the last sweep are written to the Context here, as at the
    # start of every run.
    simulation.run(0)
    while done < sweeps:
        states, volumes = [], []
        for _ in range(min(_PIECE, sweeps - done)):
            # The interval between the sweeps comes from the protocol, and the titrationInterval of
            # the simulation is not used.
            simulation.step(protocol.validationMDSteps)
            simulation.titrate()
            states.append([site.currentState for site in simulation.titrationSites])
            volumes.append(simulation.context.getState().getPeriodicBoxVolume().value_in_unit(u.nanometer**3))
            done += 1
            if progress is not None:
                progress(done, sweeps)
        pieces.append({"states": np.array(states, dtype=np.int16), "volumes": np.array(volumes)})
        if kept is not None:
            kept.write(len(pieces) - 1, simulation.context, **pieces[-1])
    return np.concatenate([piece["states"] for piece in pieces]), np.concatenate([piece["volumes"] for piece in pieces])


def _judged(simulation: "CpHSimulation", compound: str, siteIndex: int, states: np.ndarray, volumes: np.ndarray,
            burnin: float) -> List[ChannelValidation]:
    """Return the result of a titration at the pH of the simulation for each channel of a site. The
    fraction ``burnin`` at its start is left out."""
    from ..analysis import blockAverage                          # imported here, because the analysis imports packages that a run does not need

    site, residue = simulation.titrationSites[siteIndex], simulation.titrationSites[siteIndex].referenceKey
    first = int(burnin * len(states))
    volume = float(np.mean(volumes[first:]))
    box, reason = _boxOf(simulation, volume, compound=True)
    offset = math.nan if box is None else box.offset(volume, simulation.temperature)
    found = []
    for transform in identifyTransformations(site, _channelKeys(simulation, site)):
        protonated, deprotonated = _formsOf(site, transform)
        held = [int(state in protonated) for state in states[first:, siteIndex] if state in protonated or state in deprotonated]
        stats = blockAverage(held, burnin=0.0)
        f, sem = stats["f"], stats["sem"]
        pKa = pKaSD = math.nan
        if 0.0 < f < 1.0:
            pKa = simulation.pH - (0.0 if math.isnan(offset) else offset) + math.log10(f / (1.0 - f))
            pKaSD = sem / (math.log(10.0) * f * (1.0 - f))
        found.append(ChannelValidation(
            compound, residue, transform.key, simulation.getReferencePKa(residue, proton=transform.key), pKa, pKaSD, simulation.pH, f, sem,
            stats["n_kept"], stats["n_transitions"], stats["verdict"], offset,
            simulation.getReferenceEnergies().getReferenceEnergy(residue, proton=transform.key), simulation.temperature, reason))
    return found


def _printValidation(found: Sequence[ChannelValidation], file: Any = None) -> None:
    """Print the result of a validation as a table for a terminal with 90 columns."""
    file = file or sys.stdout
    names = [one.residue + ("" if one.channel == "default" else f":{one.channel}") for one in found]
    width = max(8, *map(len, names)) + 2
    print(f"  {'':<{width}}{'pKa (model)':>11}{'pKa (titrated)':>16}{'off by':>8}{'in kJ/mol':>15}{'transitions':>13}  sampling", file=file)
    for name, one in zip(names, found):
        pKa = f"{one.pKa:.2f} ± {one.pKaSD:.2f}" if math.isfinite(one.pKa) else "--"
        off = f"{one.deviation:+.2f}" if math.isfinite(one.pKa) else "--"
        energy = f"{one.impliedReferenceEnergy - one.referenceEnergy:+.2f} ± {one.impliedReferenceEnergySD:.2f}" if math.isfinite(one.pKa) else "--"
        # Only the first words of the verdict are printed. The number of transitions and the errors
        # are in the other columns.
        sampling = re.split(r" \(| within", one.verdict)[0]
        print(f"  {name:<{width}}{one.referencePKa:>11.2f}{pKa:>16}{off:>8}{energy:>15}{one.numTransitions:>13}  {sampling}", file=file)
    for reason in dict.fromkeys(one.note for one in found if one.note):
        print(f"  {', '.join(dict.fromkeys(one.compound for one in found if one.note == reason))}: not corrected for the box, because {reason}.", file=file)
    offsets = [one.boxOffset for one in found if not one.note]
    if any(abs(offset) >= 0.005 for offset in offsets):
        print(f"  Corrected for the box, by {-max(offsets):+.2f}" + ("" if max(offsets) - min(offsets) < 0.005 else f" to {-min(offsets):+.2f}")
              + " pH units.", file=file)


def validateReferenceEnergies(
    structures: Mapping[str, str],
    forcefieldFiles: Sequence[str],
    referenceEnergies: Union[None, str, ReferenceEnergies] = None,
    protocol: Union[None, str, CalibrationProtocol] = None,
    *,
    burnin: float = 0.1,
    neutralize: bool = False,
    temperature: Any = None,
    pressure: Any = 1.0 * u.bar,
    ionicStrength: Any = None,
    platform: Any = None,
    platformProperties: Optional[Mapping[str, str]] = None,
    solvation: Optional[Mapping[str, Any]] = None,
    pKas: Optional[Mapping[str, Any]] = None,
    verbose: bool = True,
) -> List[ChannelValidation]:
    """
    Titrate model compounds with a table of reference energies, and compare the resulting pKa values
    with the model values.

    A reference energy is right if the compound titrates at its model pKa. Each compound is built in
    the same way as in :func:`calibrateReferenceEnergies`, with the same keywords. It is titrated
    once, at the pH at which half of it should have its proton. The run gives a separate pKa for
    every channel of a site. For histidine it therefore shows whether the two reference energies are
    right together, and also which of the two is wrong. The pKa values are corrected for the box
    (:func:`boxOffset`) in the same way as those of a protein.

    The titration uses the engine and the moves of a production run, so it also shows whether they
    agree with the estimator. Its accuracy is limited by the number of sweeps. The error is at best
    ``0.87 / sqrt(sweeps)`` pH units. This is 0.04 for the 500 sweeps of the ``"standard"`` schedule
    and 0.01 for the 10,000 sweeps of ``"production"``. If only one move in four is accepted, the
    error is two to three times as large.

    Including the switches, the titration of a compound takes 15 ns of dynamics with ``"standard"``
    and 300 ns with ``"production"``. A run that is stopped gives no results. The method
    :meth:`CalibrationCampaign.validate` does the same for a campaign, with many jobs that can be
    stopped.

    Parameters
    ----------
    structures : dict of {str: str}
        The compounds, as ``{name: structure_path}``. This is the same argument as for
        :func:`calibrateReferenceEnergies`.
    forcefieldFiles : sequence of str
        The constant-pH force field and the files of the water and the ions.
    referenceEnergies : ReferenceEnergies or str, optional
        The table or the path of its file. ``None`` selects the bundled table for the force field
        and the water.
    protocol : CalibrationProtocol or str, optional
        The schedule, or the name of a :meth:`~CalibrationProtocol.preset`. The titration has
        ``validationIterations`` sweeps, with ``validationMDSteps`` steps of dynamics before each of
        them.
    burnin : float, default=0.1
        The fraction of the run that is left out at its start.
    neutralize, pressure, platform, platformProperties, solvation, pKas, verbose
        As for :func:`calibrateReferenceEnergies`. The engine and the moves are set in
        ``solvation``, for example with ``{"engine": NCMCEngine(perturbationSteps=800)}``.
    temperature, ionicStrength : openmm.unit.Quantity or float, optional
        The conditions. By default, they are those for which the table was made. If the table does
        not contain them, the defaults are 298.15 K and no salt.

    Returns
    -------
    list of ChannelValidation
        One entry for each channel, in the order of the compounds.

    Raises
    ------
    ValueError
        If the table has no value for a compound, or if a channel has no model pKa. Each compound is
        checked before it is sampled, so the compounds before it may already have been titrated.
    TypeError
        If ``solvation`` contains an argument of this function.
    """
    from ..analysis import _checkBurnin
    _checkBurnin(burnin)
    protocol, solvation, pKas = _protocolOf(protocol), dict(solvation or {}), _checkedPKas(pKas, forcefieldFiles)
    twice = [name for name in ("referenceEnergies", "neutralize", "temperature", "pressure", "ionicStrength", "platform",
                               "platformProperties") if name in solvation]
    if twice:
        raise TypeError(f"{', '.join(twice)} must not be in solvation=. It is an argument of "
                        "validateReferenceEnergies.")
    table = referenceEnergies if referenceEnergies is None or isinstance(referenceEnergies, ReferenceEnergies) else ReferenceEnergies.load(referenceEnergies)
    if temperature is None:
        temperature = 298.15 if table is None or table.temperature is None else table.temperature
    if ionicStrength is None:
        gb = {} if table is None else table.asDict()["metadata"].get("gb")        # a table of the hybrid engine records the salt of its GB energies
        ionicStrength = (gb.get("box_salt_M", 0.0) if gb else 0.0 if table is None or table.ionicStrength is None else table.ionicStrength)
    say = print if verbose else (lambda *_arguments, **_settings: None)
    results: List[ChannelValidation] = []
    for name, path in structures.items():
        say(f"[validate] {name}: building and solvating {path} ...", flush=True)
        simulation = buildSolvatedModelCompound(
            _structureIn(path), CpHForceField(forcefieldFiles[0]), extraForcefieldFiles=list(forcefieldFiles[1:]),
            neutralize=neutralize, temperature=temperature, pressure=pressure, ionicStrength=ionicStrength, platform=platform,
            platformProperties=platformProperties, referenceEnergies=table, **solvation)
        _setPKas(simulation, pKas)
        for siteIndex, pH in enumerate(_halfPoints(simulation, name)):
            states, volumes = _titrate(simulation, pH, protocol)
            found = _judged(simulation, name, siteIndex, states, volumes, burnin)
            results += found
            for one in found:
                say(f"[validate]   {one.residue}:{one.channel}: pKa {one.pKa:.2f} +/- {one.pKaSD:.2f} (reference {one.referencePKa:.2f}, "
                    f"{one.numTransitions} transitions at pH {pH:.2f})", flush=True)
    _tellStrangePKas(pKas, dict.fromkeys(one.residue for one in results))
    if verbose:
        print()
        _printValidation(results)
    return results


def _halfPoints(simulation: "CpHSimulation", compound: str) -> List[float]:
    """Return the pH at which each site of a compound is titrated. A missing value is reported here,
    because it would otherwise stop the run after hours."""
    table, points = simulation.getReferenceEnergies(), []
    for site in simulation.titrationSites:
        residue = site.referenceKey
        identifyTransformations(site, _channelKeys(simulation, site))
        for key in _channelKeys(simulation, site):
            for what, get in (("reference energy", table.getReferenceEnergy), ("pKa", simulation.getReferencePKa)):
                try:
                    get(residue, proton=key)
                except (KeyError, ValueError):
                    raise ValueError(f"{compound}: there is no {what} for {residue}:{key}, so it cannot be titrated.") from None
        points.append(_halfPoint(simulation.getReferencePKas()[residue]))
    return points

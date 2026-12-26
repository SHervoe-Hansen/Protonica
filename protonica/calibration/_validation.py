"""
The validator: a model compound titrated at its pKa, where half of it should be protonated.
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

if TYPE_CHECKING:  # avoid a runtime import cycle; only for type hints
    from ..cphsimulation import CpHSimulation
    from ..titration_data import TitrationSite

#: The sweeps of a titration that are kept together (:class:`~._windows.KeptPieces`): a few minutes on a GPU.
_PIECE = 100


def _formsOf(site: "TitrationSite", transform: Transformation) -> Tuple[Sequence[int], Sequence[int]]:
    """The states of a channel's two forms, as the moves tell the forms apart, so that a reference energy that is right for them is right here too."""
    forms = list(_macrostate_groups(site).values())
    protonated, = (form for form in forms if transform.protonatedState in form)
    deprotonated, = (form for form in forms if transform.deprotonatedState in form)
    return protonated, deprotonated


def titrationFraction(simulation: "CpHSimulation", transform: Transformation,
                       referenceEnergy: float, *, pH: float,
                       protocol: CalibrationProtocol, siteIndex: int = 0) -> float:
    """
    How often the model compound holds the transformation's proton, among the samples in which it is
    in one of the channel's two forms.

    Sets ``referenceEnergy`` for this channel on the simulation
    (:meth:`~protonica.cphsimulation.CpHSimulation.setReferenceEnergy`), sets the pH, and runs
    constant-pH MD, sampling the site's protonation state once per titration sweep. A right
    reference energy gives one half at ``pH = pKa``.

    The two forms are those of the transformation's two states, each with every microstate of it (a
    carboxylic acid with its four placements against the carboxylate; for ``"HD1"`` of a histidine
    the doubly protonated form against HIE). A sample in which the site is in neither (HID, for
    ``"HD1"``) says nothing of this channel and is not counted. So the fraction does not depend on
    the reference energies of the site's other channels, only the number of samples does.

    Parameters
    ----------
    simulation : CpHSimulation
        The solvated model-compound simulation (positions/velocities set).
    transform : Transformation
        The channel being validated: its key, and its two states, which name the two forms.
    referenceEnergy : float
        The ``Delta G_ref`` (kJ/mol) to test for this channel.
    pH : float
        Solution pH (use the experimental pKa to check the half-point).
    protocol : CalibrationProtocol
        Supplies ``validationIterations`` and ``validationMDSteps``.
    siteIndex : int, default=0
        Index of the titratable site.

    Returns
    -------
    float
        The fraction, in ``[0, 1]``, or ``nan`` if the site was in neither form at any sample.
    """
    held = _heldAt(simulation, transform, referenceEnergy, pH, protocol, siteIndex)
    return sum(held) / len(held) if held else math.nan


def _heldAt(simulation: "CpHSimulation", transform: Transformation, referenceEnergy: float, pH: float, protocol: CalibrationProtocol, siteIndex: int) -> List[bool]:
    """Whether the compound held the proton, at each sample of :func:`titrationFraction` that counts."""
    site = simulation.titrationSites[siteIndex]
    simulation.setReferenceEnergy(site.referenceKey, float(referenceEnergy), proton=transform.key)

    simulation.pH = pH
    protonated, deprotonated = _formsOf(site, transform)

    held = []
    # States set by hand since the last sweep reach the Context here, as at the start of any
    # run; step() below would run the first dynamics without them.
    simulation.run(0)
    for _ in range(protocol.validationIterations):
        # Its own cadence, whatever the simulation's titrationInterval is: dynamics, then a sweep.
        simulation.step(protocol.validationMDSteps)
        simulation.titrate()
        if site.currentState in protonated or site.currentState in deprotonated:
            held.append(site.currentState in protonated)
    return held


def refineReferenceEnergy(referenceEnergy: float, fractionProtonated: float,
                            temperature: u.Quantity, *, target: float = 0.5) -> float:
    """
    One self-consistent update of ``Delta G_ref`` toward a target protonated fraction.

    The macrostate ratio obeys ``ln(P/D) = -(Delta G_ref - Delta G_ref_true) / RT`` at
    ``pH = pKa``, so a single Newton step removes the residual bias:

        Delta G_ref' = Delta G_ref + RT * ln( f / (1 - f) )    (target = 0.5),

    increasing the reference energy when the compound is over-protonated. The relation is
    monotonic, so repeating :func:`titrationFraction` + this update converges.

    Parameters
    ----------
    referenceEnergy : float
        Current ``Delta G_ref`` in kJ/mol.
    fractionProtonated : float
        Observed protonated fraction at ``pH = pKa`` (strictly between 0 and 1), of the samples in the
        channel's two forms: what :func:`titrationFraction` returns.
    temperature : openmm.unit.Quantity or float
        Simulation temperature (for ``RT``); a bare number is in K.
    target : float, default=0.5
        Desired protonated fraction.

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
    The calibration of one titratable channel: the estimate and, if it was titrated, what came of that.

    Attributes
    ----------
    deltaG : float
        The estimate of ``G(A-) - G(AH)``, in kJ/mol. In a table it is given for the
        water density that the table names, and not for that of the compound's own box.
    std : float
        Propagated bootstrap standard error of ``deltaG`` in kJ/mol (``nan`` if not bootstrapped). It
        is the estimate's, not that of ``deltaGRefined``.
    fractionProtonated : float, optional
        The protonated fraction of the channel's two forms at ``pH = pKa`` in
        the last round of titration (:func:`titrationFraction`; it should be 0.5, and is ``nan`` if the run
        was in neither form). ``None`` if it was not titrated.
    deltaGRefined : float, optional
        ``deltaG`` after the self-consistent refine toward 50/50, in kJ/mol; ``None`` if it was not
        refined, or could not be because the titration found one form only. It has the noise of the
        titration it comes from.
    pKa : float, optional
        The experimental pKa the channel was validated against.
    numTransitions : int, optional
        How often the last round of titration changed between the two forms. With fewer than thirty the fraction says little.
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
        The value that the table takes: the refined one if there is one, else the estimate.

        Returns
        -------
        float
            ``deltaGRefined`` when available, otherwise ``deltaG`` (kJ/mol).
        """
        return self.deltaGRefined if self.deltaGRefined is not None else self.deltaG


def _validate_and_refine(simulation: "CpHSimulation", transform: Transformation,
                         deltaG: float, std: float, pKa: float, temperature: u.Quantity,
                         protocol: CalibrationProtocol, siteIndex: int,
                         refineRounds: int) -> ChannelCalibration:
    """
    Validate one channel by titration at ``pH = pKa`` and self-consistently refine ``deltaG``.

    Runs :func:`titrationFraction` at the experimental pKa and, over ``refineRounds`` rounds,
    nudges the reference energy toward a 50/50 macrostate with :func:`refineReferenceEnergy`.
    ``refineRounds == 0`` validates the estimator without refining. A round whose fraction is
    exactly 0 or 1 (unconverged / far-off sampling), or ``nan``, cannot be refined and is left as
    is, with a warning. The simulation is left with the value that is returned in force, so that the
    site's other channels are titrated beside it.

    Parameters
    ----------
    simulation : CpHSimulation
        The solvated model-compound simulation.
    transform : Transformation
        The channel being validated.
    deltaG, std : float
        The estimated free energy and its standard error (kJ/mol).
    pKa : float
        Experimental pKa to titrate at.
    temperature : openmm.unit.Quantity or float
        Simulation temperature (for the refine ``RT``); a bare number is in K.
    protocol : CalibrationProtocol
        Supplies the validation sweep counts.
    siteIndex : int
        Index of the titratable site.
    refineRounds : int
        Number of validate-then-refine rounds; ``0`` validates only.

    Returns
    -------
    ChannelCalibration
        The estimator value plus the last validation fraction and (when refining) the refined
        reference energy.
    """
    residue = simulation.titrationSites[siteIndex].referenceKey
    refined: Optional[float] = None
    fraction, held = 0.0, []  # always overwritten below: the loop runs at least once (range >= 1)
    for _ in range(refineRounds if refineRounds > 0 else 1):
        inForce = deltaG if refined is None else refined
        held = _heldAt(simulation, transform, inForce, pKa, protocol, siteIndex)
        fraction = sum(held) / len(held) if held else math.nan
        if refineRounds > 0 and 0.0 < fraction < 1.0:
            refined = refineReferenceEnergy(inForce, fraction, temperature)
        elif refineRounds > 0:
            found = ("neither form of the channel" if math.isnan(fraction) else
                     f"the {'protonated' if fraction == 1.0 else 'deprotonated'} form alone")
            warnings.warn(
                f"{residue}:{transform.key} was not refined{'' if refined is None else ' any further'}: its titration "
                f"at pH = pKa found {found} in "
                f"{protocol.validationIterations} samples, which does not tell how far {inForce:.2f} kJ/mol is "
                f"off. Take more of them (CalibrationProtocol.validationIterations), or a better estimate.",
                RuntimeWarning, stacklevel=3)
    simulation.setReferenceEnergy(residue, deltaG if refined is None else refined, proton=transform.key)
    return ChannelCalibration(deltaG, std, fraction, refined, pKa, sum(one != other for one, other in zip(held, held[1:])))


@dataclass(frozen=True)
class ChannelValidation:
    """
    What the titration of a model compound says of one reference energy (:func:`validateReferenceEnergies`).

    Attributes
    ----------
    compound : str
        The compound that was titrated, as ``structures`` names it.
    residue, channel : str
        The entry of the table, as in ``table.getReferenceEnergy(residue, proton=channel)``.
    referencePKa : float
        The model pKa, which the titration gives if the reference energy is right.
    pKa, pKaSD : float
        What it gave, corrected for the box, and its standard error. Not a number if the compound was found in one form only.
    pH : float
        The pH of the run.
    fraction, sem : float
        How often the proton was there, of the samples in one of the channel's two forms, and the standard error of that.
    numSamples, numTransitions : int
        These samples, and the changes from one form to the other.
    verdict : str
        What there is to say of the sampling, as :func:`protonica.analysis.blockAverage` judges it.
    boxOffset : float
        By how many pH units the run came out too high, because its box holds less water than the table's (:func:`boxOffset`). Not a
        number if that is not known, and then nothing is corrected.
    referenceEnergy : float
        The reference energy that was in force, in kJ/mol.
    temperature : float
        The temperature of the run, in K.
    note : str
        Why nothing is corrected for the box, if it is not.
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
        """By how many pH units the titration misses the model pKa."""
        return self.pKa - self.referencePKa

    @property
    def impliedReferenceEnergy(self) -> float:
        """The reference energy with which it would have hit it, in kJ/mol. Its standard error is :attr:`impliedReferenceEnergySD`."""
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
    The pH at which half of a compound holds all its protons: its pKa, or below the lowest where it can lose a proton in several ways.
    (6.40 for histidine, whose two protons leave at 6.5 and 7.1.)
    """
    return -math.log10(sum(10.0 ** -pKa for pKa in pKas.values()))


def _titrate(simulation: "CpHSimulation", pH: float, protocol: CalibrationProtocol, kept: Optional[KeptPieces] = None,
             progress: Optional[Callable[[int, int], None]] = None) -> Tuple[np.ndarray, np.ndarray]:
    """
    The states of all sites after each sweep of a titration, and the volumes of the box (nm^3).

    With ``kept`` it goes on where the last finished stretch ended. ``progress`` gets the sweeps that are done, and their total.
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
    # States set by hand since the last sweep reach the Context here, as at the start of any run.
    simulation.run(0)
    while done < sweeps:
        states, volumes = [], []
        for _ in range(min(_PIECE, sweeps - done)):
            # Its own cadence, whatever the simulation's titrationInterval is: dynamics, then a sweep.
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
    """What a titration at the simulation's pH says of each channel of a site, without its first ``burnin``."""
    from ..analysis import blockAverage                          # local: the analysis imports what a run does not need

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
    """The result of a validation as a table, for a terminal of ninety columns."""
    file = file or sys.stdout
    names = [one.residue + ("" if one.channel == "default" else f":{one.channel}") for one in found]
    width = max(8, *map(len, names)) + 2
    print(f"  {'':<{width}}{'pKa (model)':>11}{'pKa (titrated)':>16}{'off by':>8}{'in kJ/mol':>15}{'transitions':>13}  sampling", file=file)
    for name, one in zip(names, found):
        pKa = f"{one.pKa:.2f} ± {one.pKaSD:.2f}" if math.isfinite(one.pKa) else "--"
        off = f"{one.deviation:+.2f}" if math.isfinite(one.pKa) else "--"
        energy = f"{one.impliedReferenceEnergy - one.referenceEnergy:+.2f} ± {one.impliedReferenceEnergySD:.2f}" if math.isfinite(one.pKa) else "--"
        # (Of the verdict its first words: the number of transitions, and the errors, stand beside it.)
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
    Titrate model compounds with a table of reference energies, and compare the pKa that come out with those that went in.

    A reference energy is right if the compound titrates at its model pKa. Each compound is built as
    :func:`calibrateReferenceEnergies` builds it, with the same keywords, and titrated once, at the pH where half of it
    should hold its proton. Every channel of a site has its pKa from that run, so for histidine the run tells not only whether
    the two reference energies are right together, but also which one is off. The pKa are corrected for the box
    (:func:`boxOffset`), as those of a protein are.

    The titration has the engine and the moves of a production run, so it also tells whether these give what the estimator says.
    What it can tell is limited by the number of sweeps: at best ``0.87 / sqrt(sweeps)`` pH units, 0.04 for the 500
    of the ``"standard"`` schedule and 0.01 for the 10 000 of ``"production"``, and two to three times that where one move in four
    is accepted.

    That is 15 ns of dynamics for a compound with ``"standard"`` and 300 ns with ``"production"``, the switches among them. A run that is stopped has
    nothing to show: :meth:`CalibrationCampaign.validate` does the same for a campaign, as many jobs that can be stopped.

    Parameters
    ----------
    structures : dict of {str: str}
        ``{name: structure_path}`` of the compounds, as for :func:`calibrateReferenceEnergies`.
    forcefieldFiles : sequence of str
        The constant-pH force field and the files of the water and the ions.
    referenceEnergies : ReferenceEnergies or str, optional
        The table, or its file. ``None`` takes the bundled one of the force field and the water.
    protocol : CalibrationProtocol or str, optional
        The schedule, or the name of a :meth:`~CalibrationProtocol.preset`: ``validationIterations`` sweeps with ``validationMDSteps`` steps
        of dynamics before each.
    burnin : float, default=0.1
        The fraction of the run that is left out at its start.
    neutralize, pressure, platform, platformProperties, solvation, pKas, verbose
        As for :func:`calibrateReferenceEnergies`. The engine and the moves go into ``solvation``, as
        ``{"engine": NCMCEngine(perturbationSteps=800)}``.
    temperature, ionicStrength : openmm.unit.Quantity or float, optional
        The conditions. Left out, they are those that the table was made for, or 298.15 K and no salt if it does not say.

    Returns
    -------
    list of ChannelValidation
        One for each channel, in the order of the compounds.

    Raises
    ------
    ValueError
        If the table has no value for a compound, or a channel has no model pKa. It comes before anything is sampled.
    TypeError
        If ``solvation`` holds an argument of this function.
    """
    from ..analysis import _checkBurnin
    _checkBurnin(burnin)
    protocol, solvation, pKas = _protocolOf(protocol), dict(solvation or {}), _checkedPKas(pKas, forcefieldFiles)
    twice = [name for name in ("referenceEnergies", "neutralize", "temperature", "pressure", "ionicStrength", "platform",
                               "platformProperties") if name in solvation]
    if twice:
        raise TypeError(f"{', '.join(twice)}: not in solvation=, but as an argument of validateReferenceEnergies itself.")
    table = referenceEnergies if referenceEnergies is None or isinstance(referenceEnergies, ReferenceEnergies) else ReferenceEnergies.load(referenceEnergies)
    if temperature is None:
        temperature = 298.15 if table is None or table.temperature is None else table.temperature
    if ionicStrength is None:
        gb = {} if table is None else table.asDict()["metadata"].get("gb")        # (a table of the hybrid engine names the salt of its GB energies)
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
                say(f"[validate]   {one.residue}:{one.channel}: pKa {one.pKa:.2f} +/- {one.pKaSD:.2f} for {one.referencePKa:.2f} "
                    f"({one.numTransitions} transitions at pH {pH:.2f})", flush=True)
    _tellStrangePKas(pKas, dict.fromkeys(one.residue for one in results))
    if verbose:
        print()
        _printValidation(results)
    return results


def _halfPoints(simulation: "CpHSimulation", compound: str) -> List[float]:
    """The pH at which each site of a compound is to be titrated. What would stop the run after hours is refused."""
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

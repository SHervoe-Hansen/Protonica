"""
The validator: a model compound titrated at its pKa, where half of it should be protonated.
"""
import math
import warnings
from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional

from openmm import unit as u

from .._quantities import inUnit
from ..moves import _macrostate_groups
from ._channels import Transformation
from ._charging import CalibrationProtocol

if TYPE_CHECKING:  # avoid a runtime import cycle; only for type hints
    from ..cphsimulation import CpHSimulation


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
    site = simulation.titrationSites[siteIndex]
    simulation.setReferenceEnergy(site.referenceKey, float(referenceEnergy), proton=transform.key)

    simulation.pH = pH
    # the forms as the moves tell them apart, so that a right reference energy is right here too
    forms = list(_macrostate_groups(site).values())
    protonated, = (form for form in forms if transform.protonatedState in form)
    deprotonated, = (form for form in forms if transform.deprotonatedState in form)

    held = lost = 0
    # States set by hand since the last sweep reach the Context here, as at the start of any
    # run; step() below would run the first dynamics without them.
    simulation.run(0)
    for _ in range(protocol.validationIterations):
        # Its own cadence, whatever the simulation's titrationInterval is: dynamics, then a sweep.
        simulation.step(protocol.validationMDSteps)
        simulation.titrate()
        held += site.currentState in protonated
        lost += site.currentState in deprotonated
    return held / (held + lost) if held + lost else math.nan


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
    The calibration of one titratable channel: the estimator result and, when run, the
    titration validation and refined value.

    Attributes
    ----------
    deltaG : float
        Estimator (B) macrostate charging free energy ``G(A-) - G(AH)``, in kJ/mol.
    std : float
        Propagated bootstrap standard error of ``deltaG`` in kJ/mol (``nan`` if not bootstrapped). It
        is the estimate's, not that of ``deltaGRefined``.
    fractionProtonated : float, optional
        Validator (A) result: the protonated fraction of the channel's two forms at ``pH = pKa`` in
        the last validation round (:func:`titrationFraction`; target 0.5, ``nan`` if the run was in
        neither form). ``None`` if not validated.
    deltaGRefined : float, optional
        ``deltaG`` after the self-consistent refine toward 50/50, in kJ/mol; ``None`` if it was not
        refined, or could not be because the titration found one form only. It has the noise of the
        titration it comes from.
    pKa : float, optional
        The experimental pKa the channel was validated against.
    """

    deltaG: float
    std: float
    fractionProtonated: Optional[float] = None
    deltaGRefined: Optional[float] = None
    pKa: Optional[float] = None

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
        The estimator (B) charging free energy and its standard error (kJ/mol).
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
    fraction = 0.0  # always overwritten below: the loop runs at least once (range >= 1)
    for _ in range(refineRounds if refineRounds > 0 else 1):
        inForce = deltaG if refined is None else refined
        fraction = titrationFraction(simulation, transform, inForce, pH=pKa,
                                      protocol=protocol, siteIndex=siteIndex)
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
    return ChannelCalibration(deltaG, std, fraction, refined, pKa)

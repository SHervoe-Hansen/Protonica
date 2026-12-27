"""
Select the protonation states that define a reference energy and combine their free energies.

The pair of states for a proton comes from :func:`identifyTransformations`,
:func:`channelMicrostates` or :func:`channelEdges`. If a form has several states,
:func:`combineChannel` combines their free energies into one reference energy.
"""
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from openmm import unit as u

from .._quantities import inUnit
from ..titration_data import ProtonationState, TitrationSite, _toggling_protons
from ._estimators import MbarChargingResult

if TYPE_CHECKING:  # only for type hints, because a runtime import would be circular
    from ..cphsimulation import CpHSimulation


@dataclass
class Transformation:
    """
    The change from a protonated to a deprotonated state that defines the ``Delta G_ref`` of a
    proton.

    Attributes
    ----------
    key : str
        The key of the reference energy that this transformation calibrates. It is the name of a
        titratable proton (e.g. ``"HD1"``), or ``"default"`` for sites with a single pKa (the
        carboxylates, LYS, ...).
    protonatedState : int
        Index of the protonated state (lambda=0). For a named proton this is the fully protonated
        form. For ``"default"`` it is a representative protonated microstate.
    deprotonatedState : int
        Index of the deprotonated state (lambda=1). This is the protonated state with exactly this
        proton removed.
    toggling : tuple of str
        Names of the protons whose charge is switched between the two states.
    """

    key: str
    protonatedState: int
    deprotonatedState: int
    toggling: Tuple[str, ...]


def _proton_on(state: ProtonationState, name: str) -> bool:
    """
    Return whether a named atom has a non-zero charge in a state, which means that the proton is
    present.

    Parameters
    ----------
    state : ProtonationState
        The state to inspect.
    name : str
        Name of the atom.

    Returns
    -------
    bool
        ``True`` if the state contains the atom with a non-zero charge.
    """
    for atom in state.atoms:
        if atom.name == name:
            return atom.nonbondedParams.charge != 0.0
    return False


def _checkKeys(site: TitrationSite, keys: Sequence[str]) -> None:
    """Refuse the key ``"default"`` if it does not stand for one proton of the site.

    This is the case if other keys name single protons, or if the site can lose several protons. The
    value could then be neither estimated nor validated."""
    if "default" not in keys:
        return
    counts = [state.protonCount for state in site.protonationStates]
    named = [key for key in keys if key != "default"]
    if named or max(counts) - min(counts) > 1:
        raise ValueError(
            "A single value for all protons of a residue ('default') can only be calibrated for a residue that "
            f"loses one proton, but {site.residueName} "
            + (f"has separate values for {', '.join(map(repr, named))}" if named else
               f"loses {max(counts) - min(counts)} protons")
            + ". Give each of its protons its own pKa (setReferencePKa(residue, value, proton=...)).")


def identifyTransformations(site: TitrationSite, keys: Sequence[str]) -> List[Transformation]:
    """
    Return the pair of states whose charging free energy defines the reference energy of each key.

    Every channel starts from the fully protonated form, which is the state with the most protons.
    The tables of reference energies use the same convention. The transformation of a named proton
    removes only this proton from the fully protonated state. The key ``"default"`` is for sites
    with a single pKa. It goes from a representative protonated microstate to the fully deprotonated
    state.

    Parameters
    ----------
    site : TitrationSite
        The titratable residue of the model compound.
    keys : sequence of str
        The keys of the reference energies to calibrate, from the pKa values or the reference
        energies of the residue (e.g. ``["default"]`` or ``["HD1", "HE2"]``).

    Returns
    -------
    list of Transformation
        One transformation for each key.

    Raises
    ------
    ValueError
        If a key does not correspond to a pair of states that differ by a single proton.

    Notes
    -----
    The ``"default"`` transformation contains only a single representative protonated microstate. It
    is used for the validation by titration (:func:`titrationFraction`), which counts every
    microstate of the two forms to which the states belong. The estimator does **not** use it for
    channels with several microstates, because a single rotamer would bias the result. For these
    channels, :func:`calibrateSite` combines all microstates with :func:`channelEdges` and
    :func:`channelChargingFreeEnergy`.
    """
    _checkKeys(site, keys)
    states = site.protonationStates
    proton_counts = [s.protonCount for s in states]
    max_pc, min_pc = max(proton_counts), min(proton_counts)
    fully_protonated = proton_counts.index(max_pc)

    transforms: List[Transformation] = []
    for key in keys:
        if key == "default":
            protonated = fully_protonated
            deprotonated = proton_counts.index(min_pc)
            toggling = tuple(name for name, _ in _toggling_protons(states[protonated], states[deprotonated]))
            if not toggling:
                raise ValueError(
                    f"No proton toggles between states {protonated} and {deprotonated} "
                    f"of residue {site.residueName}."
                )
        else:
            protonated = fully_protonated
            deprotonated = _state_with_proton_removed(site, fully_protonated, key)
            toggling = (key,)
        transforms.append(Transformation(key, protonated, deprotonated, toggling))
    return transforms


def _state_with_proton_removed(site: TitrationSite, protonatedState: int,
                               proton: str) -> int:
    """
    Find the state that differs from ``protonatedState`` only by the missing ``proton``.

    Parameters
    ----------
    site : TitrationSite
        The titratable residue.
    protonatedState : int
        Index of the reference state, which is fully protonated.
    proton : str
        Name of the titratable proton to remove.

    Returns
    -------
    int
        Index of the state without ``proton`` in which all other titratable protons are unchanged.

    Raises
    ------
    ValueError
        If there is no such state, or if ``protonatedState`` does not have the proton.
    """
    states = site.protonationStates
    titratable = set(site.getTitratableHydrogens())
    if proton not in titratable:
        raise ValueError(
            f"{proton!r} is not a titratable proton of residue {site.residueName}. Its titratable protons are "
            f"{sorted(titratable)}."
        )
    if not _proton_on(states[protonatedState], proton):
        raise ValueError(
            f"The fully protonated state of residue {site.residueName} (state {protonatedState}) does not contain "
            f"{proton!r}, so this proton cannot be removed. The protons of the residue are different positions of "
            "one proton, as in a carboxylic acid. They form a single channel with the key 'default'."
        )
    others = titratable - {proton}
    reference_on = {name: _proton_on(states[protonatedState], name) for name in others}

    for idx, state in enumerate(states):
        if _proton_on(state, proton):
            continue
        if all(_proton_on(state, name) == reference_on[name] for name in others):
            return idx
    raise ValueError(
        f"Residue {site.residueName} has no state in which {proton!r} is removed and the other titratable protons "
        "are unchanged, so this channel cannot be calibrated."
    )


def channelMicrostates(site: TitrationSite, key: str) -> Tuple[List[int], int]:
    """
    Return the protonated microstates and the common deprotonated state of a channel.

    For the ``"default"`` channel (carboxylates, CYS, LYS, TYR, ...), these are *all* microstates
    with the maximum number of protons and the state with the minimum number of protons. A
    carboxylate, for example, has four syn/anti x OD1/OD2 rotamers. The microstates can then be
    combined with Boltzmann weights into one macrostate reference energy (see
    :func:`macrostateChargingFreeEnergy`).

    A site with several microstates in its deprotonated form is refused here. An example is the
    neutral N-terminal proline with its two invertomers. Use :func:`channelEdges` and
    :func:`combineChannel` for such a channel. A named channel (e.g. ``"HD1"`` / ``"HE2"`` of
    histidine) has a single ``(protonated, deprotonated)`` pair, which comes from
    :func:`identifyTransformations`.

    Parameters
    ----------
    site : TitrationSite
        The titratable residue.
    key : str
        The key of the reference energy, which is ``"default"`` or the name of a titratable proton.

    Returns
    -------
    protonatedStates : list of int
        Indices of the protonated microstates of this channel.
    deprotonatedState : int
        Index of the common deprotonated state (the end point at lambda = 1).
    """
    proton_counts = [s.protonCount for s in site.protonationStates]
    if key == "default":
        protonated = [i for i, pc in enumerate(proton_counts) if pc == max(proton_counts)]
        deprotonated = [i for i, pc in enumerate(proton_counts) if pc == min(proton_counts)]
        if len(deprotonated) > 1:
            raise NotImplementedError(
                f"{site.residueName}: the deprotonated form of the default channel has {len(deprotonated)} "
                f"microstates (states {deprotonated}), for example the two invertomers of the nitrogen in an "
                "N-terminal proline. This function can only return one deprotonated state. Use channelEdges and "
                "combineChannel instead. The channel of a single proton is not a substitute, because it "
                "calibrates one microstate and not the reference energy of the macrostate.")
        return protonated, deprotonated[0]
    transform = identifyTransformations(site, [key])[0]
    return [transform.protonatedState], transform.deprotonatedState


def channelEdges(site: TitrationSite, key: str) -> Tuple[List[Tuple[int, int]], str]:
    """
    Return the edges of a channel and the side on which it has several microstates.

    An edge is a ``(protonated state, deprotonated state)`` pair and stands for one charging free
    energy (:func:`chargingFreeEnergyMBAR`). There are two sides:

    * On the ``"protonated"`` side, the protonated form has several microstates and the deprotonated
      form has one. An example is a carboxylic acid with the four placements of its proton. This is
      the case that :func:`channelMicrostates` describes. A single edge is also on this side.
    * On the ``"deprotonated"`` side, the deprotonated form has several microstates and the
      protonated form has one. An example is the neutral N-terminal proline with the two invertomers
      of its nitrogen.

    The free energies of the edges are combined into the reference energy of the channel with
    :func:`combineChannel`.

    Parameters
    ----------
    site : TitrationSite
        The titratable residue.
    key : str
        The key of the reference energy, which is ``"default"`` or the name of a titratable proton.

    Returns
    -------
    edges : list of (int, int)
        The ``(protonated, deprotonated)`` pairs of states of the channel.
    side : str
        ``"protonated"`` or ``"deprotonated"``. This is the form whose microstates differ between
        the edges.

    Raises
    ------
    NotImplementedError
        If both forms of the default channel have several microstates.
    """
    proton_counts = [s.protonCount for s in site.protonationStates]
    if key != "default":
        transform = identifyTransformations(site, [key])[0]
        return [(transform.protonatedState, transform.deprotonatedState)], "protonated"
    protonated = [i for i, pc in enumerate(proton_counts) if pc == max(proton_counts)]
    deprotonated = [i for i, pc in enumerate(proton_counts) if pc == min(proton_counts)]
    if len(protonated) > 1 and len(deprotonated) > 1:
        raise NotImplementedError(
            f"{site.residueName}: both forms of the default channel have several microstates ({protonated} and "
            f"{deprotonated}). A reference energy for this case is not implemented.")
    if len(deprotonated) > 1:
        return [(protonated[0], d) for d in deprotonated], "deprotonated"
    return [(p, deprotonated[0]) for p in protonated], "protonated"


def combineChannel(deltas: Sequence[float], stds: Sequence[float], temperature: float,
                    side: str = "protonated") -> Tuple[float, float, np.ndarray]:
    r"""
    Combine the charging free energies of the edges of a channel (:func:`channelEdges`) into its
    reference energy.

    On the ``"protonated"`` side this is the same as :func:`boltzmannCombineReferenceEnergies`. The
    ``"deprotonated"`` side follows the same convention without degeneracy. The free energy of the
    deprotonated form is the average over its microstates and not the sum.

    With :math:`\Delta G_j = G(\text{deprotonated microstate } j) - G(\text{protonated})`, the
    reference energy of the macrostate is

    .. math::  \Delta G_{\mathrm{ref}}^{\mathrm{macro}}
               = -k_BT \, \ln \Big( \tfrac{1}{N} \sum_j e^{-\Delta G_j/k_BT} \Big),

    which is dominated by the most stable microstate (the one with the smallest :math:`\Delta G_j`).
    The weights are the Boltzmann weights of these microstates, and the errors are combined in the
    same way as on the other side.

    Parameters
    ----------
    deltas, stds : sequence of float
        The charging free energies of the edges and their standard errors (kJ/mol).
    temperature : openmm.unit.Quantity or float
        The temperature (a bare number is in K).
    side : str, default="protonated"
        The side that :func:`channelEdges` returned.

    Returns
    -------
    (float, float, numpy.ndarray)
        The reference energy, its propagated error and the weights of the edges.
    """
    if side == "protonated":
        return boltzmannCombineReferenceEnergies(deltas, stds, temperature)
    if side != "deprotonated":
        raise ValueError(f"side must be 'protonated' or 'deprotonated', got {side!r}")
    dg, std, weights = boltzmannCombineReferenceEnergies([-float(d) for d in deltas], stds, temperature)
    return -dg, std, weights


def boltzmannCombineReferenceEnergies(
        deltas: Sequence[float], stds: Sequence[float], temperature: float,
) -> Tuple[float, float, np.ndarray]:
    r"""
    Combine the charging free energies of several microstates into one **macrostate** reference
    energy.

    A titratable macrostate can have several microstates that share the same deprotonated state. The
    most important example is a protonated carboxylic acid (Asp/Glu). Its ``-COOH`` group has four
    microstates, because the proton can be on either oxygen, in a syn or an anti orientation. The
    microstates do not have to be degenerate, and syn and anti differ by several kJ/mol. A single
    representative would therefore bias :math:`\Delta G_{\mathrm{ref}}`. The microstates are
    combined as the **Boltzmann average** (log-mean-exp) instead.

    The reference energy does not contain the degeneracy of the macrostate. The average (``mean``)
    is used on purpose, and not the sum, because the reference energy has to match the proposal of
    the titration moves. :class:`~protonica.moves.SingleSiteMove` chooses a macrostate uniformly and
    then a microstate uniformly *within* it, and it reports ``log_q = 0``. The factor ``1/g`` within
    the target macrostate divides the degeneracy of the representation out of the sampled
    populations of the macrostates. The reference energy that belongs to this proposal must
    therefore not contain the degeneracy either. There is one ``dG_ref`` for each experimental pKa.
    In the degenerate limit it is the common value of the microstates.

    If this proposal were combined with the Boltzmann *sum*, which contains the rotamer entropy
    :math:`+k_BT\ln N`, the entropy would be removed twice. Every carboxylate would then titrate
    :math:`k_BT\ln 4 = 3.44` kJ/mol (0.60 pKa) too acidic. The validation at pH = pKa detects
    exactly this shift.

    An offset is needed for comparisons with values from other sources. The *physical* deprotonation
    free energy of the macrostate is this reference **plus** :math:`k_BT\ln N`. It is the value that
    an MBAR or Crooks measurement returns if it resolves only the macrostates. Comparisons of single
    microstates need no offset.

    The free energy of each microstate is ``dG_i = G(deprotonated) - G(microstate i)``. It comes
    from :func:`chargingFreeEnergyMBAR` and always refers to the *same* deprotonated state. The
    reference energy of the macrostate is

    .. math::  \Delta G_{\mathrm{ref}}^{\mathrm{macro}}
               = k_BT \, \ln \Big( \tfrac{1}{N} \sum_i e^{+\Delta G_{\mathrm{ref},i}/k_BT} \Big).

    The exponent and the prefactor are **positive**, unlike in the textbook formula
    :math:`-k_BT\ln\,\mathrm{mean}\, e^{-G/k_BT}`. The reason is that ``dG_i`` is defined in the
    direction of the *deprotonation* (:math:`G_\mathrm{deprot}-G_i`). It enters the macrostate
    quantity with a minus sign, so both signs change. In the degenerate limit (all ``dG_i = d``) the
    result is exactly :math:`d`. It does not contain a spurious :math:`k_BT\ln N` that depends on
    how many microstates represent the macrostate. In general, the result is dominated by the most
    stable microstate, which has the largest ``dG_i``.

    The errors are propagated to first order (delta method). The result is a weighted log-sum-exp,
    and its derivative :math:`\partial \Delta G^{\mathrm{macro}}/\partial \Delta G_i = w_i` is the
    Boltzmann weight :math:`w_i = e^{\Delta G_i/k_BT}/\sum_j e^{\Delta G_j/k_BT}`, with
    :math:`\sum_i w_i = 1`.

    The estimates of the microstates come from independent MD runs, so their bootstrap errors are
    independent and combine as :math:`\sigma_{\mathrm{macro}}^2 = \sum_i (w_i\,\sigma_i)^2`. This is
    accurate as long as :math:`\sigma_i \ll k_BT`. The condition is met here, with ``sigma ~ 0.4``
    and ``kT ~ 2.5`` kJ/mol. The error becomes *smaller* if equivalent rotamers with equal weights
    are combined. Two identical microstates, for example, give :math:`\sigma/\sqrt2`.

    Parameters
    ----------
    deltas : sequence of float
        The charging free energies ``dG_i`` of the microstates (kJ/mol), all relative to the same
        deprotonated state.
    stds : sequence of float
        Their bootstrap standard errors (kJ/mol). If one of them is ``nan``, the error of the
        macrostate is ``nan`` as well.
    temperature : openmm.unit.Quantity or float
        The temperature (a bare number is in K). It is multiplied by the same
        ``MOLAR_GAS_CONSTANT_R`` as in the ``kT`` of the sampling.

    Returns
    -------
    dg_macro : float
        The reference energy of the macrostate (kJ/mol).
    std_macro : float
        The propagated standard error (kJ/mol), or ``nan`` if one of the given errors is ``nan``.
    weights : numpy.ndarray
        The Boltzmann weights ``w_i``, which sum to 1. They are the populations of the microstates
        within the macrostate.
    """
    deltas = np.asarray(deltas, dtype=float)
    stds = np.asarray(stds, dtype=float)
    if deltas.size == 0:
        raise ValueError("boltzmannCombineReferenceEnergies needs at least one microstate.")
    kt = (u.MOLAR_GAS_CONSTANT_R.value_in_unit(u.kilojoule_per_mole / u.kelvin)
          * inUnit(temperature, "kelvin", "temperature"))
    x = deltas / kt
    shift = float(np.max(x))                                   # keeps the log-sum-exp stable
    log_z = shift + math.log(float(np.sum(np.exp(x - shift))))
    # This is the log-mean-exp, the convention without degeneracy (see the docstring). The physical
    # free energy of the macrostate is this value + kT ln N. The term -ln N is needed to match the
    # proposal of SingleSiteMove. It chooses a macrostate and then a microstate uniformly, which
    # divides the degeneracy out (log_q = 0).
    dg_macro = kt * (log_z - math.log(deltas.size))
    weights = np.exp(x - log_z)                                # w_i = e^{x_i}/Z, sums to 1
    if np.any(~np.isfinite(stds)):
        std_macro = float("nan")
    else:
        std_macro = float(np.sqrt(np.sum((weights * stds) ** 2)))
    return dg_macro, std_macro, weights


def titratableProtonName(state: ProtonationState, atomNames: Sequence[str],
                           titratableNames: Set[str]) -> Optional[str]:
    """
    Return the name of the titratable proton that is present in a protonated microstate, or ``None``
    if there is none.

    A proton is present if its charge is not zero. The name shows which oxygen of a carboxylate has
    the proton, and in which rotamer (syn/anti x OD1/OD2). :func:`carboxylateSymmetryReport` uses it
    as the label of the microstate.

    Parameters
    ----------
    state : ProtonationState
        The microstate to inspect.
    atomNames : sequence of str
        The names of the atoms by their index in the topology (``atomNames[atom.index]``).
    titratableNames : set of str
        The names of the titratable protons of the site (e.g.
        ``TitrationSite.getTitratableHydrogens()``).

    Returns
    -------
    str or None
    """
    for atom in state.atoms:
        name = atomNames[atom.index]
        if name in titratableNames:
            charge = atom.nonbondedParams.charge
            q = charge.value_in_unit(charge.unit) if hasattr(charge, "value_in_unit") else float(charge)
            if abs(q) > 1e-6:
                return name
    return None


def carboxylateSymmetryReport(
        namedMicrostates: Sequence[Tuple[int, MbarChargingResult, Optional[str]]],
        *, thresholdSigma: float = 2.5,
) -> Optional[Dict[str, Any]]:
    """
    Check the convergence of a carboxylate with four microstates by comparing its two oxygens.

    Two microstates of the same rotamer (syn or anti) differ *only* in the carboxyl oxygen that has
    the proton. They are related by the local symmetry of the residue, so their charging free
    energies must agree within the error. A difference above the threshold means that the sampling
    has not converged. A C terminus is an exception. The order of the atoms in an improper torsion
    of ff19SB makes its two oxygens differ by 0.1 to 0.3 kJ/mol. The real difference between syn and
    anti is contained in the Boltzmann weights and is not checked here. The function returns
    ``None`` if the input is not a carboxylate with four microstates that can be identified.

    The labels ``syn`` and ``anti`` have their usual chemical meaning and describe the ``H-O-C=O``
    dihedral. In syn (Z) the proton eclipses the carbonyl group (about 0 deg), and in anti (E) it
    points away from it (about 180 deg). The first proton on each oxygen (HD11/HD21, HE11/HE21) is
    the syn one, and the second one is anti. This was measured on the Amber/tleap reference
    structures, and the modeller reproduces it (see ``modeller.CARBOXYL_GEOMETRY`` and
    ``tests/test_hydrogen_placement.py``). The syn rotamer is more stable by about 2 kcal/mol and
    has about 95 % of the weight of the macrostate.

    The words ``cis`` and ``trans`` in the modeller have a different meaning. They describe the
    ``C-C-O-H`` dihedral, which differs from ``H-O-C=O`` by exactly 180 deg in a planar carboxyl
    group. The "trans" proton of the modeller is therefore syn. If the two conventions are mixed,
    the labels are swapped.

    Parameters
    ----------
    namedMicrostates : sequence of (int, MbarChargingResult, str or None)
        ``(stateIndex, charging_result, real_proton_name)`` for each protonated microstate. The
        syn/anti label comes from the name of the proton, for example ``"HD11"``, or ``"HXT1"`` and
        ``"HO1"`` at a C terminus. The last character of the name is ``"1"`` for the syn proton
        (H-O-C=O about 0 deg) and ``"2"`` for the anti proton (about 180 deg).
    thresholdSigma : float, default=2.5
        The threshold in units of the combined standard error. A calibration makes four of these
        tests (2 carboxylates x 2 rotamers), so the Sidak-corrected threshold for a family-wise
        error of 5% is ``2.50``. A threshold of 2.0 would flag one healthy calibration in six.

    Returns
    -------
    dict or None
        ``{"consistent": bool, "threshold_sigma": float, "syn": {...}, "anti": {...}}``. The entry
        of each rotamer contains the free-energy difference between OD1 and OD2, its combined
        standard error, and whether it is within the threshold.
    """
    if len(namedMicrostates) != 4:
        return None
    by_rotamer: Dict[str, List[Tuple[int, MbarChargingResult]]] = {}
    for stateIndex, result, name in namedMicrostates:
        if not name or name[-1] not in ("1", "2"):
            return None
        rotamer = "syn" if name[-1] == "1" else "anti"    # HD11/HD21 and HXT1/HO1 have H-O-C=O near 0 deg (syn, dominant)
        by_rotamer.setdefault(rotamer, []).append((stateIndex, result))
    if sorted(len(v) for v in by_rotamer.values()) != [2, 2]:
        return None

    report: Dict[str, Any] = {"consistent": True, "threshold_sigma": thresholdSigma}
    for rotamer, members in by_rotamer.items():
        (s1, r1), (s2, r2) = members
        diff = r1.deltaG - r2.deltaG
        sem = (math.sqrt(r1.std ** 2 + r2.std ** 2)
               if math.isfinite(r1.std) and math.isfinite(r2.std) else float("nan"))
        ok = bool(math.isfinite(sem) and abs(diff) <= thresholdSigma * sem)
        report[rotamer] = {"states": [s1, s2], "diff_kJ_per_mol": round(diff, 4),
                           "sem_kJ_per_mol": round(sem, 4), "within_tolerance": ok}
        if math.isfinite(sem) and not ok:
            report["consistent"] = False
    return report


def _channelKeys(simulation: "CpHSimulation", site: TitrationSite) -> List[str]:
    """Return the keys of the reference energies that are calibrated for a site.

    They are the entries in the pKa of its residue, or ``"default"`` for a residue without a pKa."""
    return list(simulation.getReferencePKas().get(site.referenceKey, {"default": None}))

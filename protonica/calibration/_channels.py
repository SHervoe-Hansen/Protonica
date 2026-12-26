"""
Which pair of protonation states tells the free energy of a proton (:func:`identifyTransformations`, :func:`channelMicrostates`,
:func:`channelEdges`), and how the free energies of states that are one form make its reference energy (:func:`combineChannel`).
"""
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from openmm import unit as u

from .._quantities import inUnit
from ..titration_data import ProtonationState, TitrationSite, _toggling_protons
from ._estimators import MbarChargingResult

if TYPE_CHECKING:  # avoid a runtime import cycle; only for type hints
    from ..cphsimulation import CpHSimulation


@dataclass
class Transformation:
    """
    One (protonated -> deprotonated) charge transformation defining a proton's ``Delta G_ref``.

    Attributes
    ----------
    key : str
        The reference-energy key this transformation calibrates: a titratable-proton name
        (e.g. ``"HD1"``) or ``"default"`` for single-pKa sites (the carboxylates, LYS, ...).
    protonatedState : int
        Index of the protonated state (lambda=0). For a named proton this is the fully
        protonated form; for ``"default"`` it is a representative protonated microstate.
    deprotonatedState : int
        Index of the deprotonated state (lambda=1) -- the protonated state with exactly this
        proton removed.
    toggling : tuple of str
        Names of the proton(s) whose charge switches between the two states.
    """

    key: str
    protonatedState: int
    deprotonatedState: int
    toggling: Tuple[str, ...]


def _proton_on(state: ProtonationState, name: str) -> bool:
    """
    Whether a named atom carries a non-zero charge (is "on") in a state.

    Parameters
    ----------
    state : ProtonationState
        The state to inspect.
    name : str
        Atom name.

    Returns
    -------
    bool
        ``True`` if the atom is present with non-zero charge.
    """
    for atom in state.atoms:
        if atom.name == name:
            return atom.nonbondedParams.charge != 0.0
    return False


def _checkKeys(site: TitrationSite, keys: Sequence[str]) -> None:
    """Refuse a ``"default"`` that does not stand for one proton of the site, whose value could be
    neither estimated nor validated: beside values by name, or for a site that loses several."""
    if "default" not in keys:
        return
    counts = [state.protonCount for state in site.protonationStates]
    named = [key for key in keys if key != "default"]
    if named or max(counts) - min(counts) > 1:
        raise ValueError(
            f"One value for all the protons of a residue ('default') is calibrated for a residue that loses "
            f"one proton; {site.residueName} "
            + (f"has values by name beside it ({', '.join(map(repr, named))})" if named else
               f"loses {max(counts) - min(counts)}")
            + ". Give each of its protons a pKa of its own (setReferencePKa(residue, value, proton=...)).")


def identifyTransformations(site: TitrationSite, keys: Sequence[str]) -> List[Transformation]:
    """
    Map each reference-energy key to the state pair whose charging free energy defines it.

    Every channel is referenced to the fully protonated form (the maximum proton-count state),
    matching the reference-energy schema. A named proton's transformation removes only that
    proton from the fully protonated state; the ``"default"`` key (single-pKa sites) uses a
    representative protonated microstate down to the fully deprotonated state.

    Parameters
    ----------
    site : TitrationSite
        The titratable residue (of the model compound).
    keys : sequence of str
        Reference-energy keys to calibrate, from the residue's ``pKa`` / reference maps
        (e.g. ``["default"]`` or ``["HD1", "HE2"]``).

    Returns
    -------
    list of Transformation
        One transformation per key.

    Raises
    ------
    ValueError
        If a key cannot be resolved to a single-proton state pair.

    Notes
    -----
    The ``"default"`` transformation keeps only a single representative protonated microstate and
    is used for the titration validator (:func:`titrationFraction`), which counts every microstate
    of the form that each of the two states belongs to. The estimator does **not** use it for
    multi-microstate channels: :func:`calibrateSite` combines the full microstate set via
    :func:`channelEdges` and :func:`channelChargingFreeEnergy` to avoid a single-rotamer bias.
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
    Find the state equal to ``protonatedState`` but with only ``proton`` switched off.

    Parameters
    ----------
    site : TitrationSite
        The titratable residue.
    protonatedState : int
        Index of the (fully protonated) reference state.
    proton : str
        Name of the titratable proton to remove.

    Returns
    -------
    int
        Index of the state with ``proton`` off and every other titratable proton unchanged.

    Raises
    ------
    ValueError
        If no such state exists, or ``protonatedState`` does not hold the proton.
    """
    states = site.protonationStates
    titratable = set(site.getTitratableHydrogens())
    if proton not in titratable:
        raise ValueError(
            f"{proton!r} is not a titratable proton of residue {site.residueName} "
            f"(titratable: {sorted(titratable)}); cannot calibrate this channel."
        )
    if not _proton_on(states[protonatedState], proton):
        raise ValueError(
            f"The fully protonated state of residue {site.residueName} (state {protonatedState}) does not hold "
            f"{proton!r}, so there is nothing to remove: its protons are placements of one, a carboxylic "
            f"acid's say, which are one channel ('default')."
        )
    others = titratable - {proton}
    reference_on = {name: _proton_on(states[protonatedState], name) for name in others}

    for idx, state in enumerate(states):
        if _proton_on(state, proton):
            continue
        if all(_proton_on(state, name) == reference_on[name] for name in others):
            return idx
    raise ValueError(
        f"Residue {site.residueName} has no state with {proton!r} removed and the other "
        f"titratable protons unchanged; cannot reference this channel to the protonated form."
    )


def channelMicrostates(site: TitrationSite, key: str) -> Tuple[List[int], int]:
    """
    Protonated microstate indices and the shared deprotonated index for one reference channel.

    The ``"default"`` channel (carboxylates, CYS, LYS, TYR, ...) spans ALL maximum-proton-count
    microstates -- e.g. a carboxylate's four syn/anti x OD1/OD2 rotamers -- against the
    minimum-proton-count (fully deprotonated) state, so they can be Boltzmann-combined into one
    macrostate reference energy (see :func:`macrostateChargingFreeEnergy`). A site with several
    minimum-proton-count microstates (the neutral N-terminal proline's two invertomers) is refused
    here: :func:`channelEdges` and :func:`combineChannel` describe and combine such a channel. A named channel
    (e.g. histidine ``"HD1"`` / ``"HE2"``) resolves to its single ``(protonated, deprotonated)``
    pair via :func:`identifyTransformations`.

    Parameters
    ----------
    site : TitrationSite
        The titratable residue.
    key : str
        Reference-energy key: ``"default"`` or a titratable-proton name.

    Returns
    -------
    protonatedStates : list of int
        Indices of the protonated microstates for this channel.
    deprotonatedState : int
        The shared deprotonated state index (lambda = 1 endpoint).
    """
    proton_counts = [s.protonCount for s in site.protonationStates]
    if key == "default":
        protonated = [i for i, pc in enumerate(proton_counts) if pc == max(proton_counts)]
        deprotonated = [i for i, pc in enumerate(proton_counts) if pc == min(proton_counts)]
        if len(deprotonated) > 1:
            raise NotImplementedError(
                f"{site.residueName}: the default channel's deprotonated form has {len(deprotonated)} "
                f"microstates (states {deprotonated}; the N-terminal proline's two nitrogen invertomers, "
                f"say), which this function's (protonated states, deprotonated state) form cannot hold; "
                f"use channelEdges and combineChannel. (Naming one proton's channel would calibrate a "
                f"single microstate, which is not the macrostate's reference energy.)")
        return protonated, deprotonated[0]
    transform = identifyTransformations(site, [key])[0]
    return [transform.protonatedState], transform.deprotonatedState


def channelEdges(site: TitrationSite, key: str) -> Tuple[List[Tuple[int, int]], str]:
    """
    The charging edges of one reference channel and the side its microstates sit on.

    Each edge is a ``(protonated state, deprotonated state)`` pair, one charging free energy
    (:func:`chargingFreeEnergyMBAR`). A channel whose protonated form has several microstates
    against one deprotonated state (a carboxylic acid's four placements) sits on the
    ``"protonated"`` side, as :func:`channelMicrostates` describes it; one whose deprotonated form
    has several microstates against one protonated state -- the neutral N-terminal proline's two
    nitrogen invertomers -- on the ``"deprotonated"`` side. A single edge is ``"protonated"``.
    :func:`combineChannel` turns the edges' free energies into the channel's reference energy.

    Parameters
    ----------
    site : TitrationSite
        The titratable residue.
    key : str
        Reference-energy key: ``"default"`` or a titratable-proton name.

    Returns
    -------
    edges : list of (int, int)
        The channel's ``(protonated, deprotonated)`` state pairs.
    side : str
        ``"protonated"`` or ``"deprotonated"``: which form's microstates the edges run over.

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
            f"{site.residueName}: both forms of the default channel have several microstates "
            f"({protonated} and {deprotonated}); a reference energy over both is not implemented.")
    if len(deprotonated) > 1:
        return [(protonated[0], d) for d in deprotonated], "deprotonated"
    return [(p, deprotonated[0]) for p in protonated], "protonated"


def combineChannel(deltas: Sequence[float], stds: Sequence[float], temperature: float,
                    side: str = "protonated") -> Tuple[float, float, np.ndarray]:
    r"""
    A channel's reference energy from the charging free energies of its edges (:func:`channelEdges`).

    On the ``"protonated"`` side this is :func:`boltzmannCombineReferenceEnergies`. On the
    ``"deprotonated"`` side, with :math:`\Delta G_j = G(\text{deprotonated microstate } j) -
    G(\text{protonated})`, the degeneracy-free macrostate reference energy -- the same convention,
    the deprotonated form's free energy the mean over its microstates rather than the sum -- is

    .. math::  \Delta G_{\mathrm{ref}}^{\mathrm{macro}}
               = -k_BT \, \ln \Big( \tfrac{1}{N} \sum_j e^{-\Delta G_j/k_BT} \Big),

    dominated by the most stable microstate (smallest :math:`\Delta G_j`); the weights are those
    microstates' Boltzmann weights and the errors combine as there.

    Parameters
    ----------
    deltas, stds : sequence of float
        The edges' charging free energies and their standard errors (kJ/mol).
    temperature : openmm.unit.Quantity or float
        Temperature; a bare number is in K.
    side : str, default="protonated"
        The side :func:`channelEdges` reported.

    Returns
    -------
    (float, float, numpy.ndarray)
        The reference energy, its propagated error and the edges' weights.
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
    Combine per-microstate charging free energies into one **macrostate** reference energy.

    A titratable macrostate can be represented by several microstates that share the same
    deprotonated endpoint -- most importantly a protonated carboxylic acid (Asp/Glu), whose
    ``-COOH`` has four microstates (proton on either oxygen :math:`\times` syn/anti). The
    microstates need not be degenerate (syn and anti differ by several kJ/mol), so picking one
    representative would bias :math:`\Delta G_{\mathrm{ref}}`; they are combined as the
    **Boltzmann average** (log-mean-exp) instead.

    **Convention -- degeneracy-free reference (2026-09).** The average (``mean``), not the sum,
    is deliberate and is one half of a two-part contract with the titration move base: Protonica's
    :class:`~protonica.moves.SingleSiteMove` proposes a macrostate uniformly and then a microstate
    uniformly *within* it, reporting ``log_q = 0``. That kernel's within-target ``1/g`` factor
    divides the representational degeneracy out of the sampled macrostate populations, so the
    reference paired with it must be degeneracy-free too -- one ``dG_ref`` per experimental pKa,
    reducing to the common microstate value in the degenerate limit. Pairing that kernel with the
    Boltzmann *sum* (which carries the :math:`+k_BT\ln N` rotamer entropy) removes the entropy
    twice: every carboxylate then titrates :math:`k_BT\ln 4 = 3.44` kJ/mol (0.60 pKa) too acidic,
    which is exactly what the pH = pKa validation measured before this convention was fixed.
    The price is a bookkeeping offset for OUTSIDE comparisons: the *physical* macrostate
    deprotonation free energy (what a macrostate-resolved MBAR or Crooks measurement returns)
    equals this reference **plus** :math:`k_BT\ln N`. Per-microstate comparisons need no offset.

    With ``dG_i = G(deprotonated) - G(microstate i)`` (each from
    :func:`chargingFreeEnergyMBAR`, all referenced to the *same* deprotonated state) the
    macrostate reference energy is

    .. math::  \Delta G_{\mathrm{ref}}^{\mathrm{macro}}
               = k_BT \, \ln \Big( \tfrac{1}{N} \sum_i e^{+\Delta G_{\mathrm{ref},i}/k_BT} \Big).

    The **positive** exponent and prefactor are correct (not the textbook
    :math:`-k_BT\ln\,\mathrm{mean}\, e^{-G/k_BT}`): ``dG_i`` is defined in the *deprotonation*
    direction (:math:`G_\mathrm{deprot}-G_i`) and enters the macrostate quantity with a leading
    minus, so both signs flip. In the degenerate limit (all ``dG_i = d``) it gives exactly
    :math:`d` -- no spurious :math:`k_BT\ln N` from how many microstates represent the
    macrostate -- and in general it is dominated by the most stable microstate (largest
    ``dG_i``).

    **Error propagation.** The result is a weighted log-sum-exp with
    :math:`\partial \Delta G^{\mathrm{macro}}/\partial \Delta G_i = w_i`, the Boltzmann weight
    :math:`w_i = e^{\Delta G_i/k_BT}/\sum_j e^{\Delta G_j/k_BT}` (:math:`\sum_i w_i = 1`). The
    microstate estimates are independent MD runs, so their bootstrap errors are independent and
    combine as :math:`\sigma_{\mathrm{macro}}^2 = \sum_i (w_i\,\sigma_i)^2` (first-order/delta
    method -- accurate while :math:`\sigma_i \ll k_BT`, which holds here: ``sigma ~ 0.4`` vs.
    ``kT ~ 2.5`` kJ/mol; note combining equally-weighted equivalent rotamers *reduces* the error,
    e.g. two identical microstates give :math:`\sigma/\sqrt2`).

    Parameters
    ----------
    deltas : sequence of float
        Per-microstate charging free energies ``dG_i`` (kJ/mol), all referenced to the same
        deprotonated state.
    stds : sequence of float
        Their bootstrap standard errors (kJ/mol). ``nan`` in any entry propagates to a ``nan``
        macrostate error.
    temperature : openmm.unit.Quantity or float
        Temperature; a bare number is in K (uses the same ``MOLAR_GAS_CONSTANT_R`` as the sampling
        ``kT``).

    Returns
    -------
    dg_macro : float
        Macrostate reference energy (kJ/mol).
    std_macro : float
        Propagated standard error (kJ/mol), or ``nan`` if any input error is ``nan``.
    weights : numpy.ndarray
        Boltzmann weights ``w_i`` (sum to 1) -- the occupancy each microstate carries in the
        macrostate.
    """
    deltas = np.asarray(deltas, dtype=float)
    stds = np.asarray(stds, dtype=float)
    if deltas.size == 0:
        raise ValueError("boltzmannCombineReferenceEnergies needs at least one microstate.")
    kt = (u.MOLAR_GAS_CONSTANT_R.value_in_unit(u.kilojoule_per_mole / u.kelvin)
          * inUnit(temperature, "kelvin", "temperature"))
    x = deltas / kt
    shift = float(np.max(x))                                   # log-sum-exp stabilization
    log_z = shift + math.log(float(np.sum(np.exp(x - shift))))
    # log-MEAN-exp: the degeneracy-free convention (see the docstring). The physical macrostate
    # free energy is this value + kT ln N; the -ln N here is what pairs the reference with
    # SingleSiteMove's degeneracy-dividing uniform-macro/uniform-micro proposal (log_q = 0).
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
    Name of the single 'real' (non-zero-charge) titratable proton carried by a protonated
    microstate, or ``None`` if it carries none.

    Used to label a carboxylate microstate by which oxygen/rotamer holds the proton (its
    syn/anti x OD1/OD2 identity) for :func:`carboxylateSymmetryReport`.

    Parameters
    ----------
    state : ProtonationState
        The microstate to inspect.
    atomNames : sequence of str
        Atom names indexed by topology atom index (``atomNames[atom.index]``).
    titratableNames : set of str
        The site's titratable-proton names (e.g. ``TitrationSite.getTitratableHydrogens()``).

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
    OD1/OD2 symmetry convergence check for a four-microstate carboxylate macrostate.

    The two microstates that differ ONLY in which carboxyl oxygen carries the proton (same
    syn/anti rotamer) are related by the residue's local symmetry, so their charging free
    energies must agree within error; a difference beyond the threshold flags under-converged
    sampling rather than physics (the real syn-vs-anti split is carried by the Boltzmann
    weights, not this check). Returns ``None`` when the input is not a resolvable
    four-microstate carboxylate.

    **Rotamer naming.** ``syn``/``anti`` here are the chemists' labels, read off the
    ``H-O-C=O`` dihedral: syn (Z) is the proton eclipsing the carbonyl (~0 deg), anti (E)
    points away (~180 deg). Measured on the AMBER/tleap reference structures and reproduced by
    the modeller (see ``modeller.CARBOXYL_GEOMETRY`` and
    ``tests/test_hydrogen_placement.py``), the FIRST-numbered proton on each oxygen
    (HD11/HD21, HE11/HE21) is the syn one -- the rotamer ~2 kcal/mol more stable that carries
    ~95% of the macrostate weight -- and the second-numbered is anti. Beware the modeller's own
    ``cis``/``trans`` vocabulary: it classifies by the ``C-C-O-H`` dihedral, which for a planar
    carboxyl differs from ``H-O-C=O`` by exactly 180 deg, so the modeller's "trans" IS syn.
    Mixing the two conventions is how these labels were once swapped here.

    Parameters
    ----------
    namedMicrostates : sequence of (int, MbarChargingResult, str or None)
        ``(stateIndex, charging_result, real_proton_name)`` per protonated microstate; the
        proton name (e.g. ``"HD11"``; a C terminus's ``"HXT1"``, ``"HO1"``) supplies the syn/anti
        label -- its last character is ``"1"`` for the syn proton (H-O-C=O ~0 deg), ``"2"`` for anti
        (~180 deg).
    thresholdSigma : float, default=2.5
        Flagging threshold in combined-SEM units. A calibration runs four of these tests
        (2 carboxylates x 2 rotamers), so the Sidak-corrected 5% family-wise threshold is
        ``2.50`` -- a bare 2.0 would flag one healthy calibration in six.

    Returns
    -------
    dict or None
        ``{"consistent": bool, "threshold_sigma": float, "syn": {...}, "anti": {...}}`` -- per
        rotamer the OD1-OD2 free energy difference, its combined SEM, and whether it lies
        within the threshold.
    """
    if len(namedMicrostates) != 4:
        return None
    by_rotamer: Dict[str, List[Tuple[int, MbarChargingResult]]] = {}
    for stateIndex, result, name in namedMicrostates:
        if not name or name[-1] not in ("1", "2"):
            return None
        rotamer = "syn" if name[-1] == "1" else "anti"    # HD11/HD21, HXT1/HO1: H-O-C=O ~0 (syn, dominant)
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
    """The keys a site's reference energies are calibrated under: the entries of its residue's pKa,
    and ``"default"`` for a residue without a pKa."""
    return list(simulation.getReferencePKas().get(site.referenceKey, {"default": None}))

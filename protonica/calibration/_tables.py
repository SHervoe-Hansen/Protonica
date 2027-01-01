"""
Calibrate a table of reference energies from model compounds (:func:`calibrateReferenceEnergies`).
"""
import dataclasses
import math
import warnings
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from openmm import unit as u

from .._quantities import inUnit
from ..cphforcefield import CpHForceField
from ..referenceenergies import WATER_POTENTIALS, ReferenceEnergies, _watersOf, forceFieldOf, waterModelOf
from ._channels import _channelKeys, identifyTransformations
from ._charging import CalibrationProtocol, _protocolOf, calibrateSite
from ._compounds import _checkedPKas, _setPKas, _structureIn, _tellStrangePKas, buildSolvatedModelCompound
from ._validation import ChannelCalibration, _validate_and_refine


def _tellLabel(keyword: str, given: Optional[str], earlier: Sequence[Optional[str]], name: str,
               answer: Optional[str], words: str, stacklevel: int = 3) -> None:
    """
    Warn about a problem with a label of the table, after a compound was built and before it is
    sampled.

    There are two problems. The first is a label that was ``given`` but does not agree with the data
    of the compound. The second is that the table will have no label. This happens if the compound
    has none (``answer`` is ``None``, and ``words`` say what was found), or if its label differs
    from that of the ``earlier`` compounds. The second warning is given only once.
    """
    asked = {"forcefield": "the force field of its titration sites",
             "waterModel": "the water model of its box"}[keyword]
    if given is not None:
        if answer is not None and answer != given:
            warnings.warn(f"{name}: the table gets the label {keyword}={given!r} that was given, but {asked} is "
                          f"{answer!r}.", UserWarning, stacklevel=stacklevel)
    elif None in earlier or len(set(earlier)) > 1:
        return                                                # an earlier compound has already caused the warning
    elif answer is None:
        warnings.warn(f"{name}: {asked} has no name ({words}), so the table gets no label for it. A simulation "
                      f"then cannot check whether the table fits. Give a name with {keyword}=.",
                      UserWarning, stacklevel=stacklevel)
    elif earlier and answer != earlier[0]:
        warnings.warn(f"{name}: {asked} is {answer!r}, but it is {earlier[0]!r} for the compounds before it. A "
                      "table can only be for one of them, so this one gets no label for it. Give a name with "
                      f"{keyword}=, or calibrate the compounds separately.", UserWarning, stacklevel=stacklevel)


def _modelLabel(model: Optional[str], neutralized: bool, engine: Any = None, stacklevel: int = 3) -> Optional[str]:
    """
    Return the label for the neutralization scheme of a table.

    This is the label that was given, or otherwise the one of the engine. A warning is given if the
    two differ. The NCMC engine has no name for boxes that were ``neutralized`` with ions. In this
    case, there is a warning if no label was given.
    """
    from ..ncmc import NCMCEngine
    engine = engine or NCMCEngine()
    own = None if neutralized else engine.referenceModel
    if model is None and own is None:
        warnings.warn(
            "The boxes are neutralized with ions (neutralize=True), which differs from "
            f"{engine.referenceModel!r}, the scheme of the engine. The table therefore gets no label for its "
            "model. Give a name for the scheme with model=.", UserWarning, stacklevel=stacklevel)
    elif model is not None and own is not None and model != own:
        warnings.warn(
            f"The table gets the label model={model!r} that was given, but the model of the engine is {own!r} "
            f"({type(engine).__name__}.referenceModel).", UserWarning, stacklevel=stacklevel)
    return own if model is None else model


def _atOneDensity(boxes: Sequence[Tuple[float, Optional[str]]], relaxed: bool = True) -> Tuple[Optional[float], List[float]]:
    """
    Return the water density of a table, and what must be added to the free energy of each channel
    (kJ/mol) to convert it to this density.

    ``boxes`` contains the number of water molecules per nm^3 in the box of each channel, and the
    name of the water model. A larger compound leaves less room for water, and the free energies
    depend on this (:func:`boxOffset`). For the residues, the effect is up to 0.06 pH units. A table
    has one density, which is the mean of the boxes. If the boxes were not ``relaxed``, their water
    has a low density. The formula is not valid for such water, so the table then has no density.
    """
    known = [density for density, _ in boxes if math.isfinite(density)]
    if not relaxed or not known:
        return None, [0.0] * len(boxes)
    mean = float(np.mean(known))
    return mean, [WATER_POTENTIALS[water] * (density - mean) if water in WATER_POTENTIALS and math.isfinite(density) else 0.0
                  for density, water in boxes]


def _gbRecord(engine: Any, boxSalt: float) -> Dict[str, Any]:
    """
    Return the ``"gb"`` record for the metadata of a hybrid table.

    It contains the settings of the engine with which the energies were calibrated, under the same
    names as in the bundled table. It also contains the salt that was added to the explicit box, in
    mol/L.
    """
    return {"model": engine.gbModel, "saltcon_M": engine.saltConcentration,
            "carboxylate_radius_nm": engine.carboxylateRadius,
            "relaxation_steps": engine.relaxationSteps,
            "relaxation_thermostat": engine.relaxationThermostat,
            "solute_dielectric": engine.soluteDielectric,
            "solvent_dielectric": engine.solventDielectric, "box_salt_M": boxSalt}


def calibrateReferenceEnergies(
    structures: Dict[str, str],
    forcefieldFiles: Sequence[str],
    *,
    protocol: Union[None, str, CalibrationProtocol] = None,
    validate: bool = False,
    refineRounds: int = 0,
    neutralize: bool = False,
    temperature: u.Quantity = 298.15 * u.kelvin,
    pressure: Optional[u.Quantity] = 1.0 * u.bar,
    ionicStrength: u.Quantity = 0.0 * u.molar,
    platform=None,
    platformProperties=None,
    solvation: Optional[Dict] = None,
    pKas: Optional[Dict[str, Any]] = None,
    forcefield: Optional[str] = None,
    waterModel: Optional[str] = None,
    model: Optional[str] = None,
    verbose: bool = True,
) -> ReferenceEnergies:
    """
    Calibrate the reference deprotonation free energies of several model compounds.

    For each structure, a new solvated simulation of the model compound is built
    (:func:`buildSolvatedModelCompound`). The free energies of all its titratable sites are then
    estimated (:func:`calibrateSite`).

    If ``validate`` is set, each channel is also titrated at ``pH = pKa``. If ``refineRounds`` is
    set as well, this titration changes the value of the channel.

    The function returns the table of reference energies that
    :class:`~protonica.cphsimulation.CpHSimulation` accepts as ``referenceEnergies=``. The table
    contains the values by the key of each site (``AS4``, ``HIP``, ``NTERM``). The value of a
    channel is the refined one if it exists, and otherwise the estimate. ``table.save("my.json")``
    writes the table to a file, and ``table.getChannelCalibration("AS4")`` returns the results that
    were measured for a channel.

    The labels of the table say what it was calibrated for. A simulation uses them to find a bundled
    table, and to check a table that is passed to it. They are read from the compounds as they were
    built. The label of the force field comes from the titration sites, that of the water from the
    ``System``, and that of the model from the engine. If the data contain no label, it can be given
    with ``forcefield=``, ``waterModel=`` or ``model=``. This is mainly needed for a constant-pH
    force field of the user.

    A new residue is calibrated like the others, as soon as the force field contains its states. Its
    model pKa is given with ``pKas=``.

    Parameters
    ----------
    structures : dict of {str: str}
        ``{name: structure_path}`` of the capped model compounds, as PDB or mmCIF files (e.g. from
        :func:`discoverModelCompounds`). The names are only used in messages. The table uses the key
        of the site that was built.
    forcefieldFiles : sequence of str
        The XML files of the force field. The first one must be the constant-pH file (with
        ``<Protons>`` blocks). The others contain the water and the ions. A new force field is
        created from these files for each structure.
    protocol : CalibrationProtocol or str, optional
        The schedule, or the name of a :meth:`~CalibrationProtocol.preset`. The default is
        ``"standard"``.
    validate : bool, default=False
        Also titrate each channel at ``pH = pKa``. If the reference energy is right,
        ``fractionProtonated`` is 0.5. This adds a full constant-pH run for each channel, or one for
        each round of ``refineRounds``. It is therefore much more expensive than the estimate alone.
    refineRounds : int, default=0
        The number of rounds in which a channel is titrated and its value is corrected by the
        result. This needs ``validate``. With ``0`` each channel is titrated once and the estimate
        is kept, so the titration only shows whether the estimate is right. A refined value replaces
        the estimate and contains the noise of the titration. This noise is a few tenths of a kJ/mol
        for 2000 sweeps, which is more than the standard error of a converged estimate. If a channel
        was found in only one of its forms, the estimate is kept and a warning is given.
    neutralize : bool, default=False
        Whether each box gets ions that compensate the initial charge of its compound (see
        :func:`buildSolvatedModelCompound`).
    temperature : openmm.unit.Quantity, default=298.15 K
        The temperature of the simulations. It is also recorded in the metadata of the table.
    pressure : openmm.unit.Quantity or float, default=1.0 bar
        The pressure at which the compounds are sampled (a bare number is in bar). It should be the
        pressure of the runs for which the table is made. With ``None``, each box keeps the density
        that ``addSolvent`` gives it, which is 6 to 8 % too low. The table is then for runs in boxes
        that keep this density as well (see :func:`buildSolvatedModelCompound`).
    ionicStrength : openmm.unit.Quantity or float, default=0
        The ionic strength of the salt that is added to the box (a bare number is in mol/L). It is
        also recorded in the metadata. For the hybrid engine, the metadata contains the salt
        concentration of the GB energies instead (``engine.saltConcentration``), because the
        energies depend on it. The salt of the box is then in the ``"gb"`` record.
    platform : openmm.Platform, optional
        The compute platform (e.g. CUDA).
    platformProperties : dict, optional
        The properties of the given platform. On a GPU, every simulation computes in mixed
        precision, unless another precision is given here.
    solvation : dict, optional
        Additional keyword arguments for :func:`buildSolvatedModelCompound` (``equilibrationSteps``,
        ``padding``, ``nonbondedCutoff``, ``minimize``, ``engine``, ...). The arguments of this
        function are not allowed here. With ``"engine": HybridGBEngine(...)`` the GB reference
        energies of the hybrid engine are calibrated instead.

        If ``referenceEnergies`` is given here, the simulations start from it and not from a blank
        table. A value that it contains for a channel is used while the other channels are
        validated. It must not contain a value for a single proton of a residue whose protons are
        calibrated as one channel (``"default"``).
    pKas : dict, optional
        The model pKa values of residues for which Protonica has none, by the keys of their sites,
        as in ``{"XYZ": 4.5}``. If each proton leaves at its own pKa, give one value for each of
        them, as in ``{"XYZ": {"HA": 3.0, "HB": 9.1}}``. These values define which channels a
        residue has, and at which pH each channel is validated.
    forcefield : str, optional
        The label of the force field. With ``None`` (the default) it is the label of the bundled
        file from which the states of every compound were read (``"amber10"``, ``"ff19sb"``). The
        states from any other file have no label unless one is given here.
    waterModel : str, optional
        The label of the water model. With ``None`` (the default) it is the model of the water in
        the ``System`` of every compound. The water of the boxes is not set here. It is chosen with
        ``solvation={"waterModel": ...}`` and with the water file in ``forcefieldFiles``.
    model : str, optional
        The label of the neutralization scheme. With ``None`` (the default) it is the
        ``referenceModel`` of the engine. Boxes with the ions of ``neutralize=True`` belong to a
        different scheme than that of the NCMC engine. This scheme has no name unless one is given
        here.
    verbose : bool, default=True
        Print the progress and the results for each structure.

    Returns
    -------
    ReferenceEnergies
        The table. :meth:`~protonica.referenceenergies.ReferenceEnergies.getChannelCalibration`
        returns what was measured for each channel, as a :class:`ChannelCalibration`. This is the
        estimate, its standard error and, if the channel was validated, the titrated fraction and
        the refined value. The compounds leave different shares of their boxes to the water, and the
        free energies depend on this (:func:`boxOffset`). All values are therefore given for one
        water density. It is the mean of all boxes, and it is recorded in the table.

    Raises
    ------
    ValueError
        The error is raised in the following cases:

        * ``refineRounds`` is negative, or it is set without ``validate``.
        * A name in ``pKas`` does not belong to any site that the force field has.
        * A channel that is to be validated has no pKa.
        * The ``referenceEnergies`` in ``solvation`` contain a value for a single proton of a
          residue that is calibrated as a whole.
        * The estimate of a channel is not a finite number.

        The second error stops the calibration before anything is built. The third and the fourth
        stop it after the compound was built and before it is sampled. The last one stops it before
        anything is validated with the estimate.
    TypeError
        If the ``"engine"`` in ``solvation`` is not an engine, or if ``solvation`` contains an
        argument of this function.

    Warns
    -----
    UserWarning
        A warning is given in the following cases:

        * The table will not have a label, because the data contain none or because the compounds
          have different ones.
        * A label that was given does not agree with the data.
        * Two sites have the same key. The table then contains the value of the later one.
        * A name in ``pKas`` does not belong to any site of the structures.

        The last warning is given at the end. The others are given when the compound has been built
        and before it is sampled, so that a long calibration can be stopped.
    RuntimeWarning
        If two neighboring lambda windows hardly overlap (:func:`chargingFreeEnergyMBAR`). The
        estimate then cannot be trusted, whatever its standard error is. The warning is also given
        if a window is too short for a standard error, or if a channel could not be refined.
    """
    from ..cphsimulation import _checkedEngine                 # imported here to avoid a circular import
    from ..hybrid import HybridGBEngine

    protocol, pKas = _protocolOf(protocol), _checkedPKas(pKas, forcefieldFiles)
    solvation = dict(solvation or {})
    twice = [name for name in ("neutralize", "temperature", "pressure", "ionicStrength", "platform",
                               "platformProperties") if name in solvation]
    if twice:
        raise TypeError(f"{', '.join(twice)} must not be in solvation=. It is an argument of "
                        "calibrateReferenceEnergies.")
    if refineRounds < 0 or (refineRounds and not validate):
        raise ValueError(f"refineRounds={refineRounds}: "
                         + ("the number of rounds cannot be negative." if refineRounds < 0 else
                            "the refinement uses the result of the validation, so it needs validate=True."))
    pressure = inUnit(pressure, "bar", "pressure", optional=True)
    engine = _checkedEngine(solvation.get("engine"))
    hybrid = isinstance(engine, HybridGBEngine)
    metadata = ({"gb": _gbRecord(engine, inUnit(ionicStrength, "molar", "ionicStrength"))}
                if hybrid else None)
    # Labels and settings that a table cannot have are refused here, and not after the sampling.
    ReferenceEnergies(forcefield=forcefield, waterModel=waterModel, model=model,
                      temperature=temperature, ionicStrength=ionicStrength, metadata=metadata)
    # The scheme is that of the engine, except for a box that is neutralized with ions. The energies
    # of the NCMC engine depend on these ions. The energies of the hybrid engine come from the
    # solute alone.
    model = _modelLabel(model, neutralize and not hybrid, engine)
    labels = {"forcefield": forcefield, "waterModel": waterModel}
    answers: Dict[str, List[Optional[str]]] = {keyword: [] for keyword in labels}
    # The calibration starts from a blank table with either engine. There may be no bundled table
    # for these settings yet, for example with another force field or water model. The simulation
    # could also refuse the bundled table because of the salt or the radius of the hybrid engine. A
    # blank table has no labels, so the simulation has nothing to compare. Each channel gets its new
    # estimate, and the validation sets the value that it tests.
    solvation.setdefault("referenceEnergies", ReferenceEnergies())
    results: Dict[str, Dict[str, ChannelCalibration]] = {}
    boxes: Dict[Tuple[str, str], Tuple[float, Optional[str]]] = {}      # water molecules per volume and the water model, for each channel
    compounds: Dict[str, str] = {}                            # the compound on which each key was calibrated

    for name, path in structures.items():
        if verbose:
            print(f"[calibrate] {name}: building and solvating {path} ...", flush=True)
        forcefield_obj = CpHForceField(forcefieldFiles[0])
        simulation = buildSolvatedModelCompound(
            _structureIn(path), forcefield_obj,
            extraForcefieldFiles=list(forcefieldFiles[1:]),
            neutralize=neutralize, temperature=temperature,
            pressure=pressure, ionicStrength=ionicStrength,
            platform=platform, platformProperties=platformProperties,
            **solvation,
        )
        _setPKas(simulation, pKas)
        # Compare the labels with the data before the hours of sampling.
        for keyword, (answer, words) in (
                ("forcefield", forceFieldOf(simulation.titrationSites)),
                ("waterModel", waterModelOf(simulation.topology, simulation.system))):
            _tellLabel(keyword, labels[keyword], answers[keyword], name, answer, words)
            answers[keyword].append(answer)
        given = simulation.getReferenceEnergies()              # the table of the caller, if there is one
        supplied = {residue: given.getChannels(residue) for residue in given.getResidues()}
        # Also look for errors that would stop the calibration after the sampling.
        for site in simulation.titrationSites:
            residue, keys = site.referenceKey, _channelKeys(simulation, site)
            single = [channel for channel in supplied.get(residue, []) if channel != "default"]
            if single and "default" in keys:
                raise ValueError(
                    f"{name}: the referenceEnergies in solvation= contain values for single protons of {residue} "
                    f"({', '.join(single)}), but this residue is calibrated as one channel for all its protons. "
                    f"Give one value for {residue}, or none.")
            if validate:
                for key in keys:
                    try:
                        simulation.getReferencePKa(residue, proton=key)
                    except KeyError:
                        raise ValueError(f"{name}: no pKa for {residue}:{key}, so its reference energy "
                                         f"cannot be validated (validate=True).") from None
            if residue in compounds:
                warnings.warn(
                    f"{name}: its site has the key {residue}, which a site of {compounds[residue]} also has. The "
                    f"table contains one value for {residue}, which is that of the site that is calibrated last. "
                    "Calibrate them separately to get both values.", UserWarning, stacklevel=2)
            compounds[residue] = name
        # The estimates of all sites come first. A titration proposes moves on every site of the
        # structure, so each of them must have a value by then. The table is blank at the start, and
        # each channel gets its new estimate. Only the values that the caller has given are kept.
        # The titration then sets the value of the channel that it tests.
        site_estimates = []
        for siteIndex, site in enumerate(simulation.titrationSites):
            estimates = calibrateSite(simulation, protocol, siteIndex=siteIndex)
            waters = len(_watersOf(simulation.topology))
            boxes.update({(site.referenceKey, key): (waters / getattr(estimate, "volumeMean", math.nan), answers["waterModel"][-1])
                          for key, estimate in estimates.items()})
            for key, (deltaG, _std) in estimates.items():
                if not math.isfinite(deltaG):
                    raise ValueError(
                        f"{name}: the estimator returned {deltaG} for {site.referenceKey}:{key}, which is not a "
                        "valid reference energy, so the table gets no value for it.")
                if key not in supplied.get(site.referenceKey, []):
                    simulation.setReferenceEnergy(site.referenceKey, deltaG, proton=key)
            site_estimates.append(estimates)
        for siteIndex, (site, estimates) in enumerate(zip(simulation.titrationSites, site_estimates)):
            transforms = {t.key: t for t in
                          identifyTransformations(site, list(estimates.keys()))}

            channels: Dict[str, ChannelCalibration] = {}
            for key, (deltaG, std) in estimates.items():
                if validate:
                    channels[key] = _validate_and_refine(
                        simulation, transforms[key], deltaG, std,
                        simulation.getReferencePKa(site.referenceKey, proton=key),
                        temperature, protocol, siteIndex, refineRounds,
                    )
                    if key in supplied.get(site.referenceKey, []):
                        simulation.setReferenceEnergy(                       # back to the value of the caller
                            site.referenceKey, given.getReferenceEnergy(site.referenceKey, proton=key),
                            proton=key)
                else:
                    channels[key] = ChannelCalibration(deltaG, std)
                if verbose:
                    from ..analysis import _ENOUGH_TRANSITIONS           # imported here, because the analysis imports modules that a run does not need
                    cal = channels[key]
                    line = (f"[calibrate]   {site.referenceKey}:{key} = "
                            f"{cal.deltaG:.2f} +/- {cal.std:.2f} kJ/mol")
                    if cal.fractionProtonated is not None:
                        line += f", {cal.fractionProtonated:.3f} protonated at pH = pKa"
                        if cal.numTransitions is not None and cal.numTransitions < _ENOUGH_TRANSITIONS:
                            line += f" (UNDER-SAMPLED: {cal.numTransitions} transitions)"
                    if cal.deltaGRefined is not None:
                        line += f" -> refined {cal.deltaGRefined:.2f} kJ/mol"
                    print(line, flush=True)
            results[site.referenceKey] = channels

    _tellStrangePKas(pKas, results)
    # In a box that is not relaxed, the water has a low density. The formula of the offset describes
    # the effect of missing water and is not valid in this case.
    density, shifts = _atOneDensity([boxes[residue, key] for residue, channels in results.items() for key in channels],
                                    relaxed=pressure is not None and not hybrid)
    moved = any(abs(shift) >= 0.005 for shift in shifts)
    for channels in results.values():
        for key, cal in channels.items():
            shift = shifts.pop(0)
            channels[key] = dataclasses.replace(cal, deltaG=cal.deltaG + shift,
                                                deltaGRefined=None if cal.deltaGRefined is None else cal.deltaGRefined + shift)
    for keyword, said in answers.items():
        if labels[keyword] is None and len(set(said)) == 1:
            labels[keyword] = said[0]                         # None if no compound has a label
    table = ReferenceEnergies(
        {residue: {key: cal.value for key, cal in channels.items()}
         for residue, channels in results.items()},
        forcefield=labels["forcefield"], waterModel=labels["waterModel"], model=model,
        temperature=temperature,
        ionicStrength=engine.saltConcentration if hybrid else ionicStrength,
        waterDensity=density, metadata=metadata)
    table._calibrations = results
    if verbose:
        if moved:
            print(f"[calibrate] for {density:.2f} water molecules per nm^3, the mean of all boxes (the values "
                  "above belong to the density of their own box):")
            for residue, channels in results.items():
                for key, cal in channels.items():
                    print(f"[calibrate]   {residue}:{key} = {cal.value:.2f} kJ/mol")
        print(f"[calibrate] {table!r}", flush=True)
    return table

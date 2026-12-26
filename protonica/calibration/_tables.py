"""
From model compounds to a table of reference energies: :func:`calibrateReferenceEnergies`.
"""
import dataclasses
import math
import warnings
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from openmm import unit as u

from .._quantities import inUnit
from ..cphforcefield import CpHForceField
from ..referenceenergies import WATER_POTENTIALS, ReferenceEnergies, _watersOf, forceFieldOf, waterModelOf
from ._channels import _channelKeys, identifyTransformations
from ._charging import CalibrationProtocol, calibrateSite
from ._compounds import _setPKas, buildSolvatedModelCompound
from ._validation import ChannelCalibration, _validate_and_refine


def _tellLabel(keyword: str, given: Optional[str], earlier: Sequence[Optional[str]], name: str,
               answer: Optional[str], words: str, stacklevel: int = 3) -> None:
    """
    Warn of what a compound that has been built, and is about to be sampled, does to a label of the
    table: a label that was ``given`` and its data contradicts, or one the table will lack, because
    the compound has no ``answer`` (``words`` say what was found) or another than the ``earlier``
    compounds. It is said once.
    """
    asked = {"forcefield": "the force field of its titration sites",
             "waterModel": "the water model of its box"}[keyword]
    if given is not None:
        if answer is not None and answer != given:
            warnings.warn(f"{name}: the table is labelled {keyword}={given!r}, as it was given, and "
                          f"{asked} is {answer!r}.", UserWarning, stacklevel=stacklevel)
    elif None in earlier or len(set(earlier)) > 1:
        return                                                # said, of a compound before this one
    elif answer is None:
        warnings.warn(f"{name}: {asked} has no name ({words}), so the table gets no label for it and "
                      f"no simulation can tell whether the table is for it. Name it with {keyword}=.",
                      UserWarning, stacklevel=stacklevel)
    elif earlier and answer != earlier[0]:
        warnings.warn(f"{name}: {asked} is {answer!r}, and that of the compounds before it is "
                      f"{earlier[0]!r}: one table is for one of them, so it gets no label for it. "
                      f"Name it with {keyword}=, or calibrate them apart.", UserWarning, stacklevel=stacklevel)


def _modelLabel(model: Optional[str], neutralized: bool, engine: Any = None, stacklevel: int = 3) -> Optional[str]:
    """
    The label of a table's neutralization scheme: the one that was given, or else the engine's, with a warning if they differ or the
    boxes were ``neutralized`` with ions, for which the NCMC engine has no name.
    """
    from ..ncmc import NCMCEngine
    engine = engine or NCMCEngine()
    own = None if neutralized else engine.referenceModel
    if model is None and own is None:
        warnings.warn(
            f"The boxes are neutralized with ions (neutralize=True), which is another scheme "
            f"than {engine.referenceModel!r}, the engine's own: the table gets no label for its "
            f"model. Name the scheme with model=.", UserWarning, stacklevel=stacklevel)
    elif model is not None and own is not None and model != own:
        warnings.warn(
            f"The table is labelled model={model!r}, as it was given, and the engine's model is "
            f"{own!r} ({type(engine).__name__}.referenceModel).", UserWarning, stacklevel=stacklevel)
    return own if model is None else model


def _atOneDensity(boxes: Sequence[Tuple[float, Optional[str]]], relaxed: bool = True) -> Tuple[Optional[float], List[float]]:
    """
    The water density that a table names, and what to add to the free energy of each channel (kJ/mol) to have it for that density.

    ``boxes`` has the water molecules per nm^3 of each channel's box and the name of the water. A larger compound leaves less room for water, and
    the free energies depend on it (:func:`boxOffset`): by up to 0.06 pH units for the residues. A table names one density, the
    mean. Boxes that were not ``relaxed`` hold thin water, for which the formula is not, so their table names none.
    """
    known = [density for density, _ in boxes if math.isfinite(density)]
    if not relaxed or not known:
        return None, [0.0] * len(boxes)
    mean = float(np.mean(known))
    return mean, [WATER_POTENTIALS[water] * (density - mean) if water in WATER_POTENTIALS and math.isfinite(density) else 0.0
                  for density, water in boxes]


def _gbRecord(engine: Any, boxSalt: float) -> Dict[str, Any]:
    """
    The ``"gb"`` record of a hybrid table's metadata: the settings of the engine that its energies
    were calibrated with, under the names the bundled table has them under, and the salt that was
    added to the explicit box, in mol/L.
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
    protocol: Optional[CalibrationProtocol] = None,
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

    For each structure it builds a fresh solvated model-compound simulation
    (:func:`buildSolvatedModelCompound`), runs the estimator (:func:`calibrateSite`, step
    B) on every titratable site and -- when ``validate`` is set -- the validator (titration at
    ``pH = pKa``, step A, which refines the value too if ``refineRounds`` is set). What comes back is
    the table of reference energies that :class:`~protonica.cphsimulation.CpHSimulation` takes as
    ``referenceEnergies=``, by the key of each site (``AS4``, ``HIP``, ``NTERM``): the refined
    value of a channel if it has one, else the estimate. ``table.save("my.json")`` writes
    it, and ``table.getChannelCalibration("AS4")`` is what was measured for a channel.

    The table is labelled with what it was calibrated for, which is what a simulation finds a
    bundled table by and compares a passed one with. The labels are read from the compounds as
    they were built: their force field from the titration sites, their water from the ``System``,
    and the model from the engine. ``forcefield=``, ``waterModel=`` and ``model=`` give a label
    where the data has none, for a constant-pH force field of your own above all.

    The interface is deliberately a plain ``{name: structure}`` mapping and a per-site loop, so
    it generalizes beyond amino acids: a small molecule / ligand with one or more titratable
    groups slots in as another entry once the modeller can make its site(s). The free-energy
    machinery is already species-agnostic; only the model-compound build is residue-specific
    today.

    Parameters
    ----------
    structures : dict of {str: str}
        ``{name: structure_path}`` of capped model compounds (e.g. from
        :func:`discoverModelCompounds`). Names are for messages only; the table goes by the key
        of the built site.
    forcefieldFiles : sequence of str
        Force-field XML files. The first must be the constant-pH XML (with ``<Protons>``
        blocks); the rest (water, ions) are loaded into a fresh force field per structure.
    protocol : CalibrationProtocol, optional
        Sampling schedule (defaults to :class:`CalibrationProtocol`).
    validate : bool, default=False
        Also run the validator (A): titrate each channel at ``pH = pKa``, where a right reference
        energy gives ``fractionProtonated`` 0.5. Adds a full constant-pH run per channel, or one for
        each round of ``refineRounds``, so it is much more expensive than the estimator alone.
    refineRounds : int, default=0
        With ``validate``, the number of rounds in which a channel is titrated and its value moved by
        what the titration finds. ``0`` titrates it once and keeps the estimate, so the titration only
        says whether it is right. A refined value takes the place of the estimate, and its noise is the
        titration's: a few tenths of a kJ/mol for 2000 sweeps, which is more than the standard error of
        a converged estimate. A channel that was found in one form only keeps its estimate, with a
        warning.
    neutralize : bool, default=False
        Whether each box gets ions for the charge that its compound starts with (see
        :func:`buildSolvatedModelCompound`).
    temperature : openmm.unit.Quantity, default=298.15 K
        Simulation temperature; also recorded in the table's metadata.
    pressure : openmm.unit.Quantity or float, default=1.0 bar
        The pressure at which the compounds are sampled (a bare number is in bar), which should be that
        of the runs the table is for. ``None`` keeps each box at the density that ``addSolvent`` packs,
        6 to 8 % too low, for runs in boxes that are kept so as well (see
        :func:`buildSolvatedModelCompound`).
    ionicStrength : openmm.unit.Quantity or float, default=0
        Ionic strength of the salt added to the box (a bare number is in mol/L); also recorded in
        the metadata. A table of the hybrid engine records the salt of its GB energies there
        instead (``engine.saltConcentration``), which is what its energies depend on, and this
        one in its ``"gb"`` record.
    platform : openmm.Platform, optional
        Compute platform (e.g. the CUDA platform).
    platformProperties : dict, optional
        Properties of the platform that is named. On a GPU every simulation computes in mixed
        precision unless they name another.
    solvation : dict, optional
        Extra keyword arguments for :func:`buildSolvatedModelCompound` (``equilibrationSteps``,
        ``padding``, ``nonbondedCutoff``, ``minimize``, ``engine``, ...), but none of those that are
        arguments of this function. Passing ``"engine": HybridGBEngine(...)`` here calibrates the hybrid
        engine's GB reference energies instead. A ``referenceEnergies`` here is what the
        simulations start from in place of a blank table: a value it holds for a channel is in
        force while the other channels are validated. It may not hold a value for a single proton
        of a residue whose protons are calibrated as one channel (``"default"``).
    pKas : dict, optional
        Model pKa of residues that Protonica has none for, by the keys of their sites: ``{"XYZ": 4.5}``,
        or for each proton that leaves at a pKa of its own ``{"XYZ": {"HA": 3.0, "HB": 9.1}}``. They
        say which channels a residue has, and at which pH each is validated.
    forcefield : str, optional
        The label of the force field. ``None`` (the default) takes the one of the bundled file
        that the states of every compound were read from (``"amber10"``, ``"ff19sb"``). The states
        of another file have no label until they are given one here.
    waterModel : str, optional
        The label of the water model. ``None`` takes the model that the water of every compound's
        ``System`` is. (The water the boxes are built with is ``solvation={"waterModel": ...}``
        and the water file among ``forcefieldFiles``.)
    model : str, optional
        The label of the neutralization scheme. ``None`` takes the engine's, its
        ``referenceModel``. Boxes with the ions of ``neutralize=True`` are another scheme than
        the NCMC engine's, which has no name until it is given one here.
    verbose : bool, default=True
        Print per-structure progress and results.

    Returns
    -------
    ReferenceEnergies
        The table, with what was measured for each channel behind
        :meth:`~protonica.referenceenergies.ReferenceEnergies.getChannelCalibration` (a
        :class:`ChannelCalibration`: the estimate, its standard error and, when validated, the
        titrated fraction and the refined value). Every compound leaves another share of its box to
        the water, which the free energies depend on (:func:`boxOffset`), so each is given for the
        water density that the table names, the mean of all.

    Raises
    ------
    ValueError
        If ``refineRounds`` is negative, or set without ``validate``; if a channel that is to be
        validated has no pKa, or a ``referenceEnergies`` of ``solvation``
        holds a value for a single proton of a residue that is calibrated as a whole (either stops
        the calibration when the compound has been built, before it is sampled); if the estimate of
        a channel is not a finite number (it stops there, before anything is validated with it).
    TypeError
        If the ``"engine"`` of ``solvation`` is not an engine, or ``solvation`` holds an argument of
        this function.

    Warns
    -----
    UserWarning
        If the table will lack a label because the data has none for it, or the compounds give
        different ones; if a label that was given is not what the data says; or if two sites go by
        one key, of which the table holds the later. It comes when the compound has been built and
        before it is sampled, so that a long calibration can be stopped for it. At the end, if
        ``pKas`` names something that no site goes by.
    RuntimeWarning
        If two neighboring lambda windows hardly overlap (:func:`chargingFreeEnergyMBAR`): the
        estimate is then not to be trusted, whatever its standard error. If a window is too short for
        a standard error, or a channel could not be refined.
    """
    from openmm.app import PDBFile
    from ..cphsimulation import _checkedEngine                 # local: no top-level cphsimulation cycle
    from ..hybrid import HybridGBEngine

    protocol = protocol or CalibrationProtocol()
    solvation = dict(solvation or {})
    twice = [name for name in ("neutralize", "temperature", "pressure", "ionicStrength", "platform",
                               "platformProperties") if name in solvation]
    if twice:
        raise TypeError(f"{', '.join(twice)}: not in solvation=, but as an argument of "
                        f"calibrateReferenceEnergies itself.")
    if refineRounds < 0 or (refineRounds and not validate):
        raise ValueError(f"refineRounds={refineRounds}: " + (
            "the number of rounds cannot be negative." if refineRounds < 0 else
            "a value is refined with what its titration finds, so it needs validate=True."))
    pressure = inUnit(pressure, "bar", "pressure", optional=True)
    engine = _checkedEngine(solvation.get("engine"))
    hybrid = isinstance(engine, HybridGBEngine)
    metadata = ({"gb": _gbRecord(engine, inUnit(ionicStrength, "molar", "ionicStrength"))}
                if hybrid else None)
    # What a table cannot be labelled with is refused here, not when the sampling is done.
    ReferenceEnergies(forcefield=forcefield, waterModel=waterModel, model=model,
                      temperature=temperature, ionicStrength=ionicStrength, metadata=metadata)
    # The scheme is the engine's, but for a box that is neutralized with ions, which the energies of
    # the NCMC engine depend on (those of the hybrid engine are the solute's alone).
    model = _modelLabel(model, neutralize and not hybrid, engine)
    labels = {"forcefield": forcefield, "waterModel": waterModel}
    answers: Dict[str, List[Optional[str]]] = {keyword: [] for keyword in labels}
    # Calibrate from a blank table, with either engine: the settings being calibrated may have no
    # bundled table yet (another force field, another water), or one that the simulation would
    # refuse (the hybrid engine's salt and radius). It names nothing, so there is nothing for the
    # simulation to compare. Each channel takes its fresh estimate; the validator injects the
    # value under test.
    solvation.setdefault("referenceEnergies", ReferenceEnergies())
    results: Dict[str, Dict[str, ChannelCalibration]] = {}
    boxes: Dict[Tuple[str, str], Tuple[float, Optional[str]]] = {}      # waters over volume and the water, for each channel
    compounds: Dict[str, str] = {}                            # the compound each key was calibrated on

    for name, path in structures.items():
        if verbose:
            print(f"[calibrate] {name}: building and solvating {path} ...")
        forcefield_obj = CpHForceField(forcefieldFiles[0])
        simulation = buildSolvatedModelCompound(
            PDBFile(path), forcefield_obj,
            extraForcefieldFiles=list(forcefieldFiles[1:]),
            neutralize=neutralize, temperature=temperature,
            pressure=pressure, ionicStrength=ionicStrength,
            platform=platform, platformProperties=platformProperties,
            **solvation,
        )
        _setPKas(simulation, pKas or {})
        # What the data says of the labels, before the hours of sampling.
        for keyword, (answer, words) in (
                ("forcefield", forceFieldOf(simulation.titrationSites)),
                ("waterModel", waterModelOf(simulation.topology, simulation.system))):
            _tellLabel(keyword, labels[keyword], answers[keyword], name, answer, words)
            answers[keyword].append(answer)
        given = simulation.getReferenceEnergies()              # what the caller supplied, if anything
        supplied = {residue: given.getChannels(residue) for residue in given.getResidues()}
        # And what would stop the calibration after them.
        for site in simulation.titrationSites:
            residue, keys = site.referenceKey, _channelKeys(simulation, site)
            single = [channel for channel in supplied.get(residue, []) if channel != "default"]
            if single and "default" in keys:
                raise ValueError(
                    f"{name}: the referenceEnergies in solvation= hold values for single protons of "
                    f"{residue} ({', '.join(single)}), which is calibrated as one channel for all of "
                    f"them. Give {residue} one value there, or none.")
            if validate:
                for key in keys:
                    try:
                        simulation.getReferencePKa(residue, proton=key)
                    except KeyError:
                        raise ValueError(f"{name}: no pKa for {residue}:{key}, so its reference energy "
                                         f"cannot be validated (validate=True).") from None
            if residue in compounds:
                warnings.warn(
                    f"{name}: its site goes by {residue}, as one of {compounds[residue]} does. The table "
                    f"holds one value for {residue}: that of the site which is calibrated last. "
                    f"Calibrate them apart to have both.", UserWarning, stacklevel=2)
            compounds[residue] = name
        # Step B for every site first: a validation run (step A) proposes moves on every site of
        # the structure, so each must have a value by then. The table starts blank; each channel
        # takes its fresh estimate, and only a value the caller supplied is left alone. The
        # validator then injects the channel under test.
        site_estimates = []
        for siteIndex, site in enumerate(simulation.titrationSites):
            estimates = calibrateSite(simulation, protocol, siteIndex=siteIndex)  # step B
            waters = len(_watersOf(simulation.topology))
            boxes.update({(site.referenceKey, key): (waters / getattr(estimate, "volumeMean", math.nan), answers["waterModel"][-1])
                          for key, estimate in estimates.items()})
            for key, (deltaG, _std) in estimates.items():
                if not math.isfinite(deltaG):
                    raise ValueError(
                        f"{name}: the estimator gave {deltaG} for {site.referenceKey}:{key}, which "
                        f"is no reference energy, so the table has nothing to hold for it.")
                if key not in supplied.get(site.referenceKey, []):
                    simulation.setReferenceEnergy(site.referenceKey, deltaG, proton=key)
            site_estimates.append(estimates)
        for siteIndex, (site, estimates) in enumerate(zip(simulation.titrationSites, site_estimates)):
            transforms = {t.key: t for t in
                          identifyTransformations(site, list(estimates.keys()))}

            channels: Dict[str, ChannelCalibration] = {}
            for key, (deltaG, std) in estimates.items():
                if validate:                                                          # step A
                    channels[key] = _validate_and_refine(
                        simulation, transforms[key], deltaG, std,
                        simulation.getReferencePKa(site.referenceKey, proton=key),
                        temperature, protocol, siteIndex, refineRounds,
                    )
                    if key in supplied.get(site.referenceKey, []):
                        simulation.setReferenceEnergy(                       # the caller's value again
                            site.referenceKey, given.getReferenceEnergy(site.referenceKey, proton=key),
                            proton=key)
                else:
                    channels[key] = ChannelCalibration(deltaG, std)
                if verbose:
                    cal = channels[key]
                    line = (f"[calibrate]   {site.referenceKey}:{key} = "
                            f"{cal.deltaG:.2f} +/- {cal.std:.2f} kJ/mol (B)")
                    if cal.fractionProtonated is not None:
                        line += f"; f={cal.fractionProtonated:.3f} @pH=pKa"
                    if cal.deltaGRefined is not None:
                        line += f" -> refined {cal.deltaGRefined:.2f} kJ/mol (A)"
                    print(line)
            results[site.referenceKey] = channels

    strange = [residue for residue in pKas or {} if residue not in results]
    if strange:
        warnings.warn(f"pKas= names {', '.join(strange)}, and the sites of the structures go by {', '.join(results)}.",
                      UserWarning, stacklevel=2)
    # (In a box that is not relaxed the water is thin, and the formula of the offset is for water that is missing.)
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
            labels[keyword] = said[0]                         # (None, where no compound has an answer)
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
            print(f"[calibrate] for {density:.2f} water molecules per nm^3, the mean of the boxes (above, each value is that of its own):")
            for residue, channels in results.items():
                for key, cal in channels.items():
                    print(f"[calibrate]   {residue}:{key} = {cal.value:.2f} kJ/mol")
        print(f"[calibrate] {table!r}")
    return table

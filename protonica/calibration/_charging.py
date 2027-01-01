"""
Estimate the free energy of a deprotonation from equilibrium sampling along the charging path.

The functions do this for one pair of states, for a form with several states, and for all channels
of a site (:func:`calibrateSite`).
"""
import math
import os
import time
import warnings
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import openmm as mm
from openmm import unit as u

from ._channels import (_channelKeys, _checkKeys, boltzmannCombineReferenceEnergies, channelEdges, channelMicrostates,
                        combineChannel)
from ._estimators import (_BLOCKS, _LOW_OVERLAP, MbarChargingResult, _bar_point, _blockResample,
                          _changeToSolution, _integrated_autocorr_time, _window_delta, bar, mbar, mbarOverlaps, mbarWeights)
from ._windows import KeptPieces, fingerprintOf, fixedVolumeOf

if TYPE_CHECKING:  # only for type hints, because a runtime import would be circular
    from ..cphsimulation import CpHSimulation


@dataclass
class CalibrationProtocol:
    """
    The schedule for calculating a charging free energy and for the titration that validates it.

    The defaults are those of ``"standard"``. This schedule has 24 windows of 1 ns and gives a value
    to within about 0.5 kJ/mol. :meth:`preset` returns a longer or a shorter schedule and can change
    single fields.

    Attributes
    ----------
    numWindows : int, default=24
        Number of lambda windows, evenly spaced from the protonated state (lambda=0) to the
        deprotonated state (lambda=1). The path is smooth, so two dozen windows are sufficient. Use
        more if neighboring windows overlap poorly.
    equilibrationSteps : int, default=10000
        MD steps that are discarded in each window before the sampling.
    productionSteps : int, default=500000
        MD steps that are sampled in each window. This gives ``productionSteps // sampleInterval``
        samples, but at least one.
    sampleInterval : int, default=500
        MD steps between two samples, in which the system decorrelates. 500 steps are 1 ps with a
        time step of 2 fs. This is well above the correlation time of 0.2 to 0.4 ps that was
        measured for a capped residue in TIP3P. For this reason, ``mbarStride`` can keep every
        sample.
    numBootstrap : int, default=200
        Number of bootstrap resamples for the BAR uncertainty. With 0 the bootstrap is disabled, and
        the uncertainty is ``nan``.
    seed : int, optional
        Seed of the random number generator for the bootstrap. It makes the uncertainties
        reproducible.
    mbarStride : int, default=1
        Stride between the samples that are passed to MBAR. The default passes every sample. This is
        right if ``sampleInterval`` is longer than the correlation time. The samples are then
        already independent, and leaving some of them out would discard information from the MD.

        The independence is assumed here and not measured. It has to be ensured with
        ``sampleInterval``. For a capped residue in TIP3P, the correlation time of the energy
        difference between neighboring windows is 0.2 to 0.4 ps and increases along the lambda path.
        The default interval of 1 ps is well above it. The result does not rely on this assumption.
        If the samples are correlated, the block bootstrap detects this and gives a larger error, as
        long as a window is several correlation times long. If a window is too short for this, a
        warning is given.
    validationIterations : int, default=500
        Number of titration sweeps in a validation.
    validationMDSteps : int, default=5000
        MD steps between two titration sweeps in a validation.
    """

    numWindows: int = 24
    equilibrationSteps: int = 10_000
    productionSteps: int = 500_000
    sampleInterval: int = 500
    numBootstrap: int = 200
    seed: Optional[int] = None
    mbarStride: int = 1
    validationIterations: int = 500
    validationMDSteps: int = 5_000

    def __post_init__(self) -> None:
        for name, value in vars(self).items():
            if name == "seed" and value is None:
                continue
            whole = int(value) if isinstance(value, float) and value.is_integer() else value         # 5e7 is accepted as an integer
            if isinstance(whole, bool) or not isinstance(whole, (int, np.integer)):
                raise TypeError(f"{name} must be a whole number, not {value!r}.")
            least = 2 if name == "numWindows" else 0
            if whole < least:
                raise ValueError(f"{name} must be at least {least}, not {value}.")
            setattr(self, name, int(whole))

    @classmethod
    def preset(cls, name: str, **changes: Any) -> "CalibrationProtocol":
        """
        Return one of the three schedules by its name, with ``changes`` to single fields.

        * ``"quick"`` has 8 windows of 0.1 ns. It only checks that everything runs.
        * ``"standard"`` has 24 windows of 1 ns and gives a value to within about 0.5 kJ/mol. The
          reported error is smaller, because it does not include slow changes of the compound.
          These are the defaults of the class.
        * ``"production"`` has 24 windows of 100 ns and gives a value to within a few hundredths of
          a kJ/mol. This is the schedule of the amber10 table that comes with Protonica, with 2.4
          microseconds for each protonation state.

        A validation has 100, 500 and 10,000 titration sweeps in these three schedules. The times
        are for steps of 2 fs.

        Parameters
        ----------
        name : str
            ``"quick"``, ``"standard"`` or ``"production"``.
        **changes
            New values for single fields of the class, for example ``numWindows=32``.

        Returns
        -------
        CalibrationProtocol
        """
        if name not in _PRESETS:
            raise ValueError(f"There is no schedule {name!r}. The schedules are {', '.join(map(repr, _PRESETS))}.")
        return cls(**{**_PRESETS[name], **changes})

    @property
    def numSamples(self) -> int:
        """The number of samples in a window. This is ``productionSteps // sampleInterval``, but at
        least one."""
        return max(1, self.productionSteps // max(1, self.sampleInterval))

    def lambdas(self) -> List[float]:
        """
        Return the evenly spaced lambda schedule from 0 (protonated) to 1 (deprotonated).

        Returns
        -------
        list of float
            ``numWindows`` values, including ``0.0`` and ``1.0``.
        """
        return [float(x) for x in np.linspace(0.0, 1.0, self.numWindows)]


_PRESETS: Dict[str, Dict[str, int]] = {
    "quick": {"numWindows": 8, "equilibrationSteps": 2_000, "productionSteps": 50_000, "sampleInterval": 500, "numBootstrap": 50,
              "validationIterations": 100, "validationMDSteps": 2_000},
    "standard": {},                                                  # the defaults of the class
    "production": {"equilibrationSteps": 20_000, "productionSteps": 50_000_000, "validationIterations": 10_000},
}


def _protocolOf(protocol: Union[None, str, CalibrationProtocol]) -> CalibrationProtocol:
    """Return the given schedule, or the preset with the given name. The default is ``"standard"``.

    A schedule whose windows contain no sample is refused."""
    protocol = CalibrationProtocol.preset(protocol or "standard") if protocol is None or isinstance(protocol, str) else protocol
    if protocol.sampleInterval > protocol.productionSteps:
        raise ValueError(f"A window of {protocol.productionSteps} steps (productionSteps) contains no sample, "
                         f"because a sample is taken every {protocol.sampleInterval} steps (sampleInterval).")
    return protocol


def _lambda_driver(simulation, siteIndex: int, fromState: int, toState: int):
    """
    Return a function that moves a site along the path from ``fromState`` to ``toState``, and one
    that restores it.

    With parameter offsets, the Context evaluates ``base + sum(global * offset)``. The site is moved
    by writing its globals with ``Context.setParameter``, and the base parameters are never changed.
    This is cheap, because ``setParameter`` transfers only a few numbers. If the base parameters
    were written instead, every particle of the site would have to be changed.
    ``updateParametersInContext`` would then transfer the whole array of nonbonded parameters, once
    for each window and each retained frame.

    The path is also exact. :meth:`~protonica.offsets.ProtonationLambdas.interpolated` interpolates
    linearly between the globals of the two states, and the parameters are affine in the globals.
    The path is therefore the same linear interpolation of the charges that writing the base
    parameters would give. The two are bit-identical in double precision. On a GPU they differ only
    by the precision of the platform, which affects the base parameters in the same way.

    Every call writes all globals of the site, so the previous state of the site cannot affect the
    windows. This state is saved here, and ``restore`` sets it again.

    Parameters
    ----------
    simulation : CpHSimulation
        The simulation whose Context contains the globals.
    siteIndex : int
        Index of the titration site that is charged.
    fromState, toState : int
        State indices at ``lam = 0`` and ``lam = 1``, respectively.

    Returns
    -------
    tuple of (callable, callable)
        ``set_lambda(lam)``, which moves the site to the point ``lam`` of the path, and
        ``restore()``, which returns it to its previous state.
    """
    lambdas = simulation._lambdas
    context = simulation.context
    saved = {name: context.getParameter(name) for name in lambdas.siteNames(siteIndex)}

    def set_lambda(lam_value: float) -> None:
        for name, value in lambdas.interpolated(siteIndex, fromState, toState, lam_value).items():
            context.setParameter(name, value)

    def restore() -> None:
        for name, value in saved.items():
            context.setParameter(name, value)

    return set_lambda, restore


def chargingFreeEnergy(simulation: "CpHSimulation", protonatedState: int,
                         deprotonatedState: int, protocol: CalibrationProtocol, *,
                         siteIndex: int = 0) -> Tuple[float, float]:
    """
    Calculate the charging free energy ``G(deprotonated) - G(protonated)`` of the model compound.

    The charges change linearly between the two states. This is exactly the path that the NCMC
    switch follows through the globals of the site, including the scaled 1-4 exceptions. Each lambda
    window on this path is sampled with equilibrium MD, and the reduced energy is also evaluated in
    the neighboring windows. The BAR estimates between adjacent windows are then combined. The
    charge state of the Context is saved and restored, so the protonation states of the simulation
    do not change.

    Parameters
    ----------
    simulation : CpHSimulation
        A prepared, solvated simulation of the model compound with positions and velocities. Each
        window is sampled with its integrator for the structural MD (index 0). No atoms are frozen,
        because this is an equilibrium free energy and not an NCMC switch.
    protonatedState, deprotonatedState : int
        Indices of the states of the site at lambda=0 and lambda=1.
    protocol : CalibrationProtocol
        The sampling schedule.
    siteIndex : int, default=0
        Index of the titratable site (a model compound has one).

    Returns
    -------
    deltaG : float
        ``G(deprotonated) - G(protonated)`` in kJ/mol. This is ``Delta G_ref`` before any
        finite-size correction.
    std : float
        Standard error from BAR in kJ/mol (``nan`` if the protocol disables the bootstrap).
    """
    context = simulation.context
    # noinspection PyProtectedMember
    # _RT() returns the thermal energy, and there is no public method for it. This function works
    # closely together with CpHSimulation and TitrationManager, so it uses the private one.
    rt = simulation._RT().value_in_unit(u.kilojoule_per_mole)
    lambdas = protocol.lambdas()
    # The site is moved along the path through its offset globals. The base parameters are never
    # written, so only the globals have to be saved and restored.
    set_lambda, restore_lambdas = _lambda_driver(
        simulation, siteIndex, protonatedState, deprotonatedState)

    def reduced_potential(lam_value: float) -> float:
        set_lambda(lam_value)
        energy = context.getState(getEnergy=True).getPotentialEnergy()
        return energy.value_in_unit(u.kilojoule_per_mole) / rt

    # forward[k] contains the reduced differences U_{k+1} - U_k for the samples of window k, and
    # backward[k] contains U_{k-1} - U_k.
    forward: List[List[float]] = [[] for _ in lambdas]
    backward: List[List[float]] = [[] for _ in lambdas]
    numSamples = protocol.numSamples

    try:
        for k, lam in enumerate(lambdas):
            set_lambda(lam)
            if protocol.equilibrationSteps:
                simulation.step(protocol.equilibrationSteps)
            for _ in range(numSamples):
                if protocol.sampleInterval:
                    simulation.step(protocol.sampleInterval)
                u_here = reduced_potential(lam)
                if k + 1 < len(lambdas):
                    forward[k].append(reduced_potential(lambdas[k + 1]) - u_here)
                if k - 1 >= 0:
                    backward[k].append(reduced_potential(lambdas[k - 1]) - u_here)
                set_lambda(lam)  # back to the charges of this window for the next samples
    finally:
        restore_lambdas()

    rng = np.random.default_rng(protocol.seed)
    delta_f, variance = 0.0, 0.0
    for k in range(len(lambdas) - 1):
        df, std = bar(forward[k], backward[k + 1],
                      numBootstrap=protocol.numBootstrap, rng=rng)
        delta_f += df
        if not math.isnan(std):
            variance += std * std
    total_std = math.sqrt(variance) * rt if variance > 0 else float("nan")
    return delta_f * rt, total_std


def chargingFreeEnergyMBAR(simulation: "CpHSimulation", protonatedState: int,
                              deprotonatedState: int, protocol: CalibrationProtocol, *,
                              siteIndex: int = 0, mbarStride: Optional[int] = None,
                              uknPath: Optional[str] = None,
                              numBootstrap: Optional[int] = None,
                              progress: Optional[Callable[[int, int], None]] = None,
                              directory: Union[None, str, KeptPieces] = None) -> MbarChargingResult:
    """
    Calculate the charging free energy ``G(deprotonated) - G(protonated)`` with MBAR over all lambda
    windows.

    The lambda windows are sampled with equilibrium MD, as in :func:`chargingFreeEnergy`. Here,
    however, the reduced potential of each retained frame is recorded in *every* window and not only
    in the neighboring ones. :func:`mbar` then combines all of them.

    The error comes from a block bootstrap that takes the autocorrelation into account, and the
    overlap of adjacent windows is reported as well. If a window has hysteresis or poor convergence,
    as for a buried change of the net charge, this shows as a low overlap and a large error.
    Pairwise BAR estimates would give a deceptively small error instead. A sequential BAR estimate
    from the same frames is returned as a cross-check.

    Parameters
    ----------
    simulation : CpHSimulation
        A prepared, solvated simulation of the model compound (see :func:`chargingFreeEnergy`).
    protonatedState, deprotonatedState : int
        Indices of the states at lambda=0 and lambda=1.
    protocol : CalibrationProtocol
        The sampling schedule (windows, equilibration and production steps, sample interval, seed).
    siteIndex : int, default=0
        Index of the titratable site.
    mbarStride : int, optional
        Stride between the retained frames. It replaces ``protocol.mbarStride``.
    uknPath : str, optional
        A file for the matrix with the reduced potentials of the retained frames. It is a compressed
        ``.npz`` file that also contains ``N_k``, the lambda schedule and the sampled box volumes.
        With this file, block lengths and error models can be tested again later without repeating
        days of MD.

        Each frame is shifted by its value in the first window. MBAR, BAR, the bootstrap and any
        estimate of the autocorrelation do not depend on a constant for each frame. With the shift,
        the entries can be represented exactly in float32, at half the size.
    numBootstrap : int, optional
        Number of resamples for the block bootstrap of the uncertainty. The default is
        ``protocol.numBootstrap``. With ``0`` the bootstrap is disabled, and the uncertainty is
        ``nan``. It is also ``nan`` if each window has only one frame.
    progress : callable, optional
        A function that is called as ``progress(steps_done, total_steps)`` while the MD advances. It
        is called several times in each lambda window, and also at the end of the window. A
        non-interactive run can therefore show its progress and the remaining time during a long
        window, for example in a status file in the style of ``mdinfo``. ``steps_done`` is the
        number of MD steps that have been integrated so far, and ``total_steps`` is the number for
        the whole run. The function never affects the result.
    directory : str, optional
        A folder in which every finished window is stored. If a calculation was stopped, call the
        function again with the same folder. It then continues from the end of the last stored
        window. The simulation must be one of the same system. A folder that contains the windows of
        another System, other states or another schedule is refused. The caller removes the folder
        when the result has been saved.

    Returns
    -------
    MbarChargingResult
        ``deltaG`` (kJ/mol) and its diagnostics.

    Warns
    -----
    RuntimeWarning
        If two neighboring windows hardly overlap, or if a window is too short for the standard
        error because it has fewer than four blocks of correlated frames.
    """
    context = simulation.context
    # noinspection PyProtectedMember
    rt = simulation._RT().value_in_unit(u.kilojoule_per_mole)
    lambdas = protocol.lambdas()
    n_states = len(lambdas)
    # The site is moved along the path through its offset globals. The base parameters are never
    # written, so only the globals have to be saved and restored.
    set_lambda, restore_lambdas = _lambda_driver(
        simulation, siteIndex, protonatedState, deprotonatedState)

    reweight_seconds = 0.0          # time for evaluating the retained frames in every window
    md_seconds = 0.0                # time for the dynamics

    volumes: List[float] = []               # box volume of each retained frame, to document the NPT sampling

    def reduced_row() -> np.ndarray:
        nonlocal reweight_seconds
        t0 = time.perf_counter()
        row = np.empty(n_states)
        for j, lam_j in enumerate(lambdas):
            set_lambda(lam_j)
            state = context.getState(getEnergy=True)
            if j == 0:                      # every State contains the box vectors, so this costs nothing
                a, b, c = state.getPeriodicBoxVectors().value_in_unit(u.nanometer)
                volumes.append(float(np.linalg.det(np.array([a, b, c], dtype=float))))
            row[j] = state.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole) / rt
        reweight_seconds += time.perf_counter() - t0
        return row

    numSamples = protocol.numSamples
    stride = max(1, protocol.mbarStride if mbarStride is None else mbarStride)
    report_every = max(1, numSamples // 25)               # about 25 progress calls per window
    steps_per_window = protocol.equilibrationSteps + numSamples * protocol.sampleInterval
    total_steps = n_states * steps_per_window
    samples: List[np.ndarray] = []                       # one array per window, (frames, n_states)
    kept = KeptPieces(directory) if isinstance(directory, (str, os.PathLike)) else directory
    if kept is not None:
        windows = kept.read({
            "system": fingerprintOf(simulation), "volume": fixedVolumeOf(simulation), "site": siteIndex, "states": [int(protonatedState), int(deprotonatedState)],
            "otherSites": [int(site.currentState) for k, site in enumerate(simulation.titrationSites) if k != siteIndex],
            "lambdas": lambdas, "equilibrationSteps": protocol.equilibrationSteps, "samples": numSamples,
            "sampleInterval": protocol.sampleInterval, "stride": stride, "RT": rt})
        samples = [own["energies"] for own in windows]
        volumes.extend(float(volume) for own in windows for volume in own["volumes"])
        if samples and len(samples) < n_states:
            kept.goOn(context)
    steps_done = len(samples) * steps_per_window
    try:
        for lam in lambdas[len(samples):]:
            before, said = len(volumes), time.monotonic()
            set_lambda(lam)
            if protocol.equilibrationSteps:
                _t = time.perf_counter()
                simulation.step(protocol.equilibrationSteps)
                md_seconds += time.perf_counter() - _t
                steps_done += protocol.equilibrationSteps
                if progress is not None:
                    progress(steps_done, total_steps)    # after the equilibration of this window
            rows: List[np.ndarray] = []
            for s in range(numSamples):
                if protocol.sampleInterval:
                    _t = time.perf_counter()
                    simulation.step(protocol.sampleInterval)
                    md_seconds += time.perf_counter() - _t
                    steps_done += protocol.sampleInterval
                if s % stride == 0:
                    rows.append(reduced_row())
                    set_lambda(lam)                      # back to the charges of this window
                if progress is not None and ((s + 1) % report_every == 0 or time.monotonic() - said > 60.0):
                    progress(steps_done, total_steps)    # within the window
                    said = time.monotonic()
            samples.append(np.asarray(rows))
            if not np.isfinite(samples[-1]).all():           # checked before the window is stored and the next one starts
                raise mm.OpenMMException(f"Energy is NaN in the window at lambda = {lam:g}")
            if kept is not None:
                kept.write(len(samples) - 1, context, energies=samples[-1], volumes=np.asarray(volumes[before:]))
            if progress is not None:
                progress(steps_done, total_steps)        # after the window
    finally:
        restore_lambdas()

    N_k = [len(r) for r in samples]
    u_kn = np.concatenate(samples, axis=0).T             # (n_states, N)
    f = mbar(u_kn, N_k)
    deltaG = float(f[-1] - f[0]) * rt

    weights = mbarWeights(u_kn, N_k, f)
    overlaps = mbarOverlaps(weights)
    overlapMin = float(np.min(overlaps)) if len(overlaps) else 1.0
    if overlapMin < _LOW_OVERLAP:
        # If the windows do not overlap at all, the equations have the solution zero for every
        # window and for every resample of the bootstrap. The result would be 0.00 +/- 0.00.
        k = int(np.argmin(overlaps))
        warnings.warn(
            f"The windows at lambda = {lambdas[k]:g} and {lambdas[k + 1]:g} hardly overlap (overlapMin is "
            f"{overlapMin:.2g}, on a scale from 0 to 1). The free energy between them is not reliable, and the "
            "standard error does not show this. Use more windows (CalibrationProtocol.numWindows).", RuntimeWarning, stacklevel=2)
    n_eff = 1.0 / np.sum(weights ** 2, axis=1)           # effective sample size of each state (Kish)

    # Sequential BAR on the retained frames, as a cross-check.
    bar_df = 0.0
    for k in range(n_states - 1):
        fwd = samples[k][:, k + 1] - samples[k][:, k]
        rev = samples[k + 1][:, k] - samples[k + 1][:, k + 1]
        bar_df += _bar_point(np.asarray(fwd), np.asarray(rev))
    barDeltaG = bar_df * rt

    # This block bootstrap takes the autocorrelation into account. The block length is about twice
    # the longest integrated autocorrelation time that is found in the perturbation energies of the
    # windows.
    #
    # The difference to the adjacent window is not sufficient to find this time. It does not show a
    # slow orthogonal mode of the anti microstates of the carboxylates (those with the
    # second-numbered proton). In two production calibrations, their exactly degenerate OD1/OD2
    # pairs scattered about twice as much as the bootstrap error, while the error of the syn pairs
    # was right (a factor of 0.87). The difference between the two ends of the path is therefore
    # examined as well. It is the full charging perturbation and the cheapest series that has a
    # chance of showing such a mode. In each window, the longer of the two times is used.
    n_boot = protocol.numBootstrap if numBootstrap is None else numBootstrap
    taus = [max(_integrated_autocorr_time(_window_delta(samples, k, n_states)),
                _integrated_autocorr_time(samples[k][:, -1] - samples[k][:, 0]))
            for k in range(n_states) if len(samples[k])]
    per_window = [max(1, int(math.ceil(2.0 * t))) for t in taus]
    blockLength = max(per_window) if per_window else 1     # conservative, because the worst window sets it

    if uknPath:
        # This file is for a later analysis (see the parameter uknPath). Subtracting the first row
        # of u_kn changes each frame only by a constant, so it is the same input for the estimators.
        # The entries are then of the order of 10^2 and exact in float32.
        np.savez_compressed(
            uknPath,
            u_kn=(u_kn - u_kn[0]).astype(np.float32),
            N_k=np.asarray(N_k, dtype=np.int64),
            lambdas=np.asarray(lambdas, dtype=np.float64),
            volumes_nm3=np.asarray(volumes, dtype=np.float32),
            rt_kJ_per_mol=np.float64(rt),
            stride=np.int64(stride), block_len=np.int64(blockLength))    # the keywords are the names of the arrays in the file
    std = float("nan")
    if n_boot and n_boot > 0 and _BLOCKS * blockLength > min(N_k):
        warnings.warn(
            f"The windows are too short for a standard error. Each has {min(N_k)} frames, in blocks of "
            f"{blockLength} that may be correlated. "
            + ("The reported error is too small. " if max(N_k) > 1 else "")
            + "Take more samples (CalibrationProtocol.productionSteps).", RuntimeWarning, stacklevel=2)
    if n_boot and n_boot > 0 and max(N_k) > 1:
        rng = np.random.default_rng(protocol.seed)
        boot = np.empty(n_boot)
        for b in range(n_boot):
            # The free energies of a resample differ little from those of all samples, so the
            # existing weights can be used for each resample.
            times = np.concatenate([_blockResample(count, blockLength, rng) for count in N_k])
            change, _ = _changeToSolution(weights, np.asarray(N_k, dtype=float), times)
            boot[b] = float(change[-1] - change[0]) * rt
        std = float(np.std(boot))

    return MbarChargingResult(
        deltaG=deltaG, std=std, overlapMin=overlapMin,
        nEffMin=float(np.min(n_eff)), framesPerWindow=int(min(N_k)) if N_k else 0,
        blockLength=blockLength, barDeltaG=barDeltaG,
        stride=int(stride),
        reweightFraction=(reweight_seconds / (reweight_seconds + md_seconds)
                           if reweight_seconds + md_seconds > 0 else float("nan")),
        volumeMean=float(np.mean(volumes)) if volumes else float("nan"),
        volumeSD=float(np.std(volumes)) if volumes else float("nan"))


@dataclass
class MacrostateReference:
    """
    The reference energy of a macrostate and the results of the microstates from which it was
    combined.

    Attributes
    ----------
    deltaG : float
        ``Delta G_ref`` of the macrostate (kJ/mol), from :func:`boltzmannCombineReferenceEnergies`.
    std : float
        Propagated standard error of the bootstrap (kJ/mol).
    weights : list of float
        Boltzmann weight of each combined microstate, in the order of ``microstates``.
    microstates : list of (int, MbarChargingResult)
        ``(stateIndex, result)`` for every combined microstate, with the result of
        :func:`chargingFreeEnergyMBAR`.
    """
    deltaG: float
    std: float
    weights: List[float]
    microstates: List[Tuple[int, "MbarChargingResult"]]
    #: The side of the channel that has several microstates (:func:`channelEdges`). It is
    #: ``"protonated"`` for several protonated microstates against one deprotonated state, and
    #: ``"deprotonated"`` for the opposite case.
    side: str = "protonated"

    @property
    def overlapMin(self) -> float:
        """The smallest overlap of adjacent windows among all combined microstates."""
        return min((r.overlapMin for _s, r in self.microstates), default=float("nan"))

    @property
    def volumeMean(self) -> float:
        """The mean volume of the box (nm^3) over the sampling of all combined microstates."""
        return float(np.mean([r.volumeMean for _s, r in self.microstates])) if self.microstates else float("nan")

    @property
    def reweightFraction(self) -> float:
        """The largest fraction of the run time that a combined microstate spent on evaluating its
        frames in all windows.

        A high value means that these evaluations compete with the dynamics for the run time. In
        this case, use a larger ``sampleInterval``, or an ``mbarStride`` above 1. Both reduce the
        number of frames that are evaluated, and with it the cost."""
        vals = [r.reweightFraction for _s, r in self.microstates
                if isinstance(r.reweightFraction, float) and math.isfinite(r.reweightFraction)]
        return max(vals) if vals else float("nan")

    @property
    def stride(self) -> int:
        """The largest stride among all combined microstates. It is the value of ``mbarStride`` with
        which the microstates were calculated."""
        return max((r.stride for _s, r in self.microstates), default=1)


def macrostateChargingFreeEnergy(
        simulation: "CpHSimulation", protonatedStates: Sequence[int], deprotonatedState: int,
        protocol: CalibrationProtocol, *, siteIndex: int = 0,
        commonEquilibrationSteps: int = 0) -> MacrostateReference:
    """
    Calculate the charging free energy of a macrostate with several protonated microstates and one
    deprotonated state.

    An example is a carboxylic acid with its four syn/anti rotamers. :func:`chargingFreeEnergyMBAR`
    is run for each state in ``protonatedStates`` against the common ``deprotonatedState``. The
    results are combined with :func:`boltzmannCombineReferenceEnergies`, which also propagates the
    errors. With a single protonated state, the function is the same as one call of
    :func:`chargingFreeEnergyMBAR`, so callers do not have to treat such a channel separately.

    To keep the comparison fair, all microstates start from the same configuration. The Context is
    saved once, after the optional ``commonEquilibrationSteps`` of MD, and the sampling of every
    microstate starts from this snapshot. Otherwise, the first microstate would start cold from the
    built or minimized configuration, and the later ones from a warm and relaxed one. The value of
    the first one would then be too low.

    Parameters
    ----------
    simulation : CpHSimulation
        A prepared, solvated simulation of the model compound.
    protonatedStates : sequence of int
        Indices of the protonated microstates to combine. All of them share ``deprotonatedState``.
    deprotonatedState : int
        Index of the common deprotonated state (the end point at lambda = 1).
    protocol : CalibrationProtocol
        The sampling schedule for :func:`chargingFreeEnergyMBAR`, which is used for each microstate.
    siteIndex : int, default=0
        Index of the titratable site.
    commonEquilibrationSteps : int, default=0
        MD steps that are run once before the common start is saved. With 0, the configuration is
        saved as it was built. In addition, each microstate has ``protocol.equilibrationSteps`` in
        every window.

    Returns
    -------
    MacrostateReference
        The combined ``deltaG`` and ``std``, with the results and the weights of the microstates.
    """
    context = simulation.context
    if commonEquilibrationSteps:
        simulation.step(commonEquilibrationSteps)
    start = context.getState(getPositions=True, getVelocities=True)
    temperature = simulation.temperature

    micro: List[Tuple[int, MbarChargingResult]] = []
    for state in protonatedStates:
        context.setPeriodicBoxVectors(*start.getPeriodicBoxVectors())   # the barostat has changed it
        context.setPositions(start.getPositions())
        context.setVelocities(start.getVelocities())
        result = chargingFreeEnergyMBAR(
            simulation, state, deprotonatedState, protocol, siteIndex=siteIndex)
        micro.append((state, result))

    dg, std, weights = boltzmannCombineReferenceEnergies(
        [r.deltaG for _s, r in micro], [r.std for _s, r in micro], temperature)
    return MacrostateReference(dg, std, [float(w) for w in weights], micro)


def channelChargingFreeEnergy(
        simulation: "CpHSimulation", edges: Sequence[Tuple[int, int]], side: str,
        protocol: CalibrationProtocol, *, siteIndex: int = 0,
        commonEquilibrationSteps: int = 0) -> MacrostateReference:
    """
    Calculate the reference energy of a channel from the charging free energies of its edges.

    The edges and the side come from :func:`channelEdges`. The charging free energy of each edge is
    calculated from one common start, as :func:`macrostateChargingFreeEnergy` does it for the
    protonated microstates. :func:`combineChannel` then combines the values on the side of the
    channel. On the protonated side, the function is the same as
    :func:`macrostateChargingFreeEnergy`. In the result, ``microstates`` lists each edge by its
    state on the side of the channel, which is the protonated or the deprotonated microstate.
    """
    if side == "protonated":
        deprotonated = {d for _p, d in edges}
        if len(deprotonated) != 1:
            raise ValueError(f"protonated-side edges must share one deprotonated state: {edges}")
        return macrostateChargingFreeEnergy(
            simulation, [p for p, _d in edges], deprotonated.pop(), protocol, siteIndex=siteIndex,
            commonEquilibrationSteps=commonEquilibrationSteps)
    protonated = {p for p, _d in edges}
    if side != "deprotonated" or len(protonated) != 1:
        raise ValueError(f"deprotonated-side edges must share one protonated state: {edges}")
    context = simulation.context
    if commonEquilibrationSteps:
        simulation.step(commonEquilibrationSteps)
    start = context.getState(getPositions=True, getVelocities=True)
    temperature = simulation.temperature
    micro: List[Tuple[int, MbarChargingResult]] = []
    for prot, deprot in edges:
        context.setPeriodicBoxVectors(*start.getPeriodicBoxVectors())   # the barostat has changed it
        context.setPositions(start.getPositions())
        context.setVelocities(start.getVelocities())
        micro.append((deprot, chargingFreeEnergyMBAR(simulation, prot, deprot, protocol, siteIndex=siteIndex)))
    dg, std, weights = combineChannel([r.deltaG for _s, r in micro], [r.std for _s, r in micro],
                                       temperature, side)
    return MacrostateReference(dg, std, [float(w) for w in weights], micro, side)


def _isHybrid(simulation: "CpHSimulation") -> bool:
    """Return whether the simulation titrates with the hybrid explicit/implicit-solvent engine."""
    from ..hybrid import HybridGBMove  # imported here, so that this module can be imported on its own
    titration = getattr(simulation, "titration", None)
    return isinstance(getattr(titration, "move", None), HybridGBMove)


def hybridChargingFreeEnergy(simulation: "CpHSimulation", protonatedState: int,
                                deprotonatedState: int, protocol: CalibrationProtocol, *,
                                siteIndex: int = 0) -> Tuple[float, float]:
    r"""
    Calculate the reference deprotonation free energy of one pair of microstates for the hybrid
    engine.

    The hybrid move is accepted or rejected based on the change of the GB energy of the stripped
    solute, evaluated at configurations from explicit solvent. Its reference energy is therefore the
    free energy of the same perturbation over the same configurations. Both end states are sampled
    with explicit-solvent MD, in which the site is held in that state. Every ``sampleInterval``
    steps, the GB energy of the switch to the other end state is recorded. The two sets of work
    values are combined with the Bennett acceptance ratio (:func:`bar`):

    .. math:: \Delta G_\mathrm{ref} = k_BT\,\mathrm{BAR}\big(
              \beta\Delta E_\mathrm{GB}^{\mathrm{AH}\to\mathrm{A^-}}\,|\,\mathrm{AH};\;
              \beta\Delta E_\mathrm{GB}^{\mathrm{A^-}\to\mathrm{AH}}\,|\,\mathrm{A^-}\big).

    No lambda windows are needed. The perturbation is an exchange of the charges in a continuum
    solvent. Its energy fluctuates by a few kT, and not by hundreds of kT as in explicit solvent.
    The explicit Context is never at an intermediate point. It is always in one of the two end
    states, and the GB evaluations do not change it.

    The result applies to the ensemble that the hybrid chain would sample if its protonation moves
    were exact. They are not exact, because the relaxation after an accepted move is not part of the
    acceptance test. The result should therefore be validated with a titration at ``pH = pKa``
    (:func:`titrationFraction`) and refined if necessary. The titration measures the chain that is
    actually run.

    Parameters
    ----------
    simulation : CpHSimulation
        A simulation of the model compound that was built with the hybrid engine, with positions and
        velocities.
    protonatedState, deprotonatedState : int
        Indices of the two states.
    protocol : CalibrationProtocol
        The sampling schedule. In each end state, ``equilibrationSteps`` MD steps are discarded
        before the sampling, and ``productionSteps // sampleInterval`` samples are taken.
        ``numBootstrap`` and ``seed`` are used as well, but ``numWindows`` is not.
    siteIndex : int, default=0
        Index of the titratable site.

    Returns
    -------
    deltaG : float
        ``G(A-) - G(AH)`` in kJ/mol, which is the sign convention of the reference energies.
    std : float
        Standard error of the bootstrap in kJ/mol (``nan`` if ``protocol.numBootstrap == 0``).

    Raises
    ------
    ValueError
        If the simulation was not built with the hybrid engine, or if the protocol takes no samples.
    """
    if not _isHybrid(simulation):
        raise ValueError(
            "hybridChargingFreeEnergy needs a simulation with the hybrid engine (CpHSimulation(..., "
            "engine=HybridGBEngine())). For the NCMC engine, use chargingFreeEnergyMBAR.")
    numSamples = protocol.productionSteps // protocol.sampleInterval
    if numSamples < 1:
        raise ValueError(
            f"productionSteps ({protocol.productionSteps}) must be at least sampleInterval "
            f"({protocol.sampleInterval}) to collect a sample.")

    gbModel = simulation.titration.move.gbModel
    context = simulation.context
    kt = (u.MOLAR_GAS_CONSTANT_R * simulation.temperature * u.kelvin).value_in_unit(u.kilojoule_per_mole)
    saved = simulation.protonation.getStateVector()

    works: Dict[int, np.ndarray] = {}
    try:
        for start, end in ((protonatedState, deprotonatedState),
                           (deprotonatedState, protonatedState)):
            vector = list(saved)
            vector[siteIndex] = int(start)
            simulation.protonation.setStateVector(vector)
            if protocol.equilibrationSteps:
                simulation.step(protocol.equilibrationSteps)
            samples = np.empty(numSamples)
            for n in range(numSamples):
                simulation.step(protocol.sampleInterval)
                state = context.getState(getPositions=True)
                samples[n] = gbModel.switchEnergy(
                    state.getPositions(asNumpy=True), state.getPeriodicBoxVectors(asNumpy=True),
                    vector, [(siteIndex, int(end))]) / kt
            works[start] = samples
    finally:
        simulation.protonation.setStateVector(saved)

    rng = np.random.default_rng(protocol.seed)
    delta_f, std = bar(works[protonatedState], works[deprotonatedState],
                       numBootstrap=protocol.numBootstrap, rng=rng)
    return kt * delta_f, kt * std


@dataclass
class HybridMacrostateReference:
    """
    The reference energy of a macrostate for the hybrid engine and the values of the microstates
    from which it was combined.

    Attributes
    ----------
    deltaG : float
        ``Delta G_ref`` of the macrostate (kJ/mol), from :func:`boltzmannCombineReferenceEnergies`.
    std : float
        Propagated standard error of the bootstrap (kJ/mol).
    weights : list of float
        Boltzmann weight of each protonated microstate.
    micro : list of (int, float, float)
        ``(state, deltaG, std)`` for each protonated microstate.
    """

    deltaG: float
    std: float
    weights: List[float]
    micro: List[Tuple[int, float, float]]


def hybridMacrostateFreeEnergy(
        simulation: "CpHSimulation", protonatedStates: Sequence[int], deprotonatedState: int,
        protocol: CalibrationProtocol, *, siteIndex: int = 0,
        commonEquilibrationSteps: int = 0) -> HybridMacrostateReference:
    """
    Calculate the reference energy of a macrostate for the hybrid engine.

    The free energy of each protonated microstate comes from :func:`hybridChargingFreeEnergy`, and
    :func:`boltzmannCombineReferenceEnergies` combines them. This is the counterpart of
    :func:`macrostateChargingFreeEnergy` for the hybrid engine. It uses the same convention without
    degeneracy (log-mean-exp), because the hybrid move makes its proposals with the same
    :class:`~protonica.moves.SingleSiteMove`. All microstates start from the same configuration here
    as well.

    Parameters
    ----------
    simulation : CpHSimulation
        A simulation of the model compound that was built with the hybrid engine.
    protonatedStates : sequence of int
        Indices of the protonated microstates. All of them share ``deprotonatedState``.
    deprotonatedState : int
        Index of the common deprotonated state.
    protocol : CalibrationProtocol
        The sampling schedule (see :func:`hybridChargingFreeEnergy`).
    siteIndex : int, default=0
        Index of the titratable site.
    commonEquilibrationSteps : int, default=0
        MD steps that are run once before the common start is saved.

    Returns
    -------
    HybridMacrostateReference
    """
    context = simulation.context
    if commonEquilibrationSteps:
        simulation.step(commonEquilibrationSteps)
    start = context.getState(getPositions=True, getVelocities=True)
    temperature = simulation.temperature

    micro: List[Tuple[int, float, float]] = []
    for state in protonatedStates:
        context.setPeriodicBoxVectors(*start.getPeriodicBoxVectors())
        context.setPositions(start.getPositions())
        context.setVelocities(start.getVelocities())
        dg, std = hybridChargingFreeEnergy(simulation, state, deprotonatedState, protocol,
                                              siteIndex=siteIndex)
        micro.append((int(state), dg, std))

    dg, std, weights = boltzmannCombineReferenceEnergies(
        [m[1] for m in micro], [m[2] for m in micro], temperature)
    return HybridMacrostateReference(dg, std, [float(w) for w in weights], micro)


class _Estimate(tuple):
    """The result of :func:`calibrateSite` for a channel, ``(deltaG, std)``, with the mean volume of
    the box in which it was sampled."""

    volumeMean: float = float("nan")


def calibrateSite(simulation: "CpHSimulation", protocol: CalibrationProtocol, *,
                   siteIndex: int = 0,
                   keys: Optional[Sequence[str]] = None) -> Dict[str, Tuple[float, float]]:
    """
    Estimate all reference deprotonation free energies for a site of a model compound.

    Every channel is calculated with :func:`channelEdges` and :func:`channelChargingFreeEnergy`. A
    channel can have several protonated microstates, such as the four syn/anti x OD1/OD2 rotamers of
    a carboxylate. It can also have several deprotonated ones, such as the two invertomers of the
    neutral N-terminal proline. The microstates are combined with Boltzmann weights into one
    **macrostate** reference energy. If a single microstate represented the channel, ``Delta G_ref``
    would be biased whenever the microstates differ in energy (see
    :func:`boltzmannCombineReferenceEnergies` and :func:`combineChannel`). A channel with a single
    microstate (histidine ``"HD1"`` / ``"HE2"``, CYS, LYS, TYR) needs only one call of
    :func:`chargingFreeEnergyMBAR`.

    If the simulation was built with the hybrid engine (``engine=HybridGBEngine(...)``), it is
    calibrated for that engine instead. The value of each microstate then comes from
    :func:`hybridChargingFreeEnergy`, and :func:`hybridMacrostateFreeEnergy` combines them. The
    result is a GB reference energy for the file that the hybrid engine reads.

    Parameters
    ----------
    simulation : CpHSimulation
        The solvated simulation of the model compound (see :func:`chargingFreeEnergyMBAR`).
    protocol : CalibrationProtocol
        The sampling schedule.
    siteIndex : int, default=0
        Index of the titratable site.
    keys : sequence of str, optional
        The keys of the reference energies to calibrate. The default is the keys of the residue in
        the pKa map of the simulation (e.g. ``["default"]`` or ``["HD1", "HE2"]``).

    Returns
    -------
    dict
        ``{key: (Delta G_ref, standard error)}`` in kJ/mol. These are the charging free energies of
        the macrostates, combined with Boltzmann weights over the microstates of each channel.

    Raises
    ------
    ValueError
        If a key does not belong to a channel of the site. The error is raised before anything is
        sampled.
    """
    site = simulation.titrationSites[siteIndex]
    if keys is None:
        keys = _channelKeys(simulation, site)

    hybrid = _isHybrid(simulation)
    _checkKeys(site, keys)
    channels = {key: channelEdges(site, key) for key in keys}     # a wrong key raises an error before anything is sampled
    results: Dict[str, Tuple[float, float]] = {}
    for key, (edges, side) in channels.items():
        if hybrid:
            protonatedStates, deprotonatedState = channelMicrostates(site, key)
            macro = hybridMacrostateFreeEnergy(
                simulation, protonatedStates, deprotonatedState, protocol,
                siteIndex=siteIndex,
            )
        else:
            macro = channelChargingFreeEnergy(simulation, edges, side, protocol, siteIndex=siteIndex)
        results[key] = _Estimate((macro.deltaG, macro.std))
        results[key].volumeMean = getattr(macro, "volumeMean", float("nan"))
    return results

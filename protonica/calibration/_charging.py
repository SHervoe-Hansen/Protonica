"""
The estimator: the free energy of a deprotonation from equilibrium sampling along the path of the charges, for a pair of states, for
a form that is several states, and for every channel of a site (:func:`calibrateSite`).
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

if TYPE_CHECKING:  # avoid a runtime import cycle; only for type hints
    from ..cphsimulation import CpHSimulation


@dataclass
class CalibrationProtocol:
    """
    The schedule of a charging free energy, and of the titration that validates it.

    The defaults are those of ``"standard"``: 24 windows of 1 ns, for a value to a few tenths of a kJ/mol. :meth:`preset`
    has a longer schedule and a shorter one, and changes single fields of them.

    Attributes
    ----------
    numWindows : int, default=24
        Number of lambda windows spanning the protonated (lambda=0) to deprotonated
        (lambda=1) state, evenly spaced. The path is smooth, so two dozen windows are
        plenty; raise if the overlap of neighboring windows is poor.
    equilibrationSteps : int, default=10000
        MD steps discarded at each window before sampling.
    productionSteps : int, default=500000
        MD steps sampled at each window; ``productionSteps // sampleInterval`` samples are
        collected, and one where that is zero.
    sampleInterval : int, default=500
        MD steps between collected samples, i.e. the decorrelation gap. 500 steps is 1 ps at the
        2 fs timestep, comfortably above the 0.2 to 0.4 ps correlation time measured for a capped
        residue in TIP3P, which is what lets ``mbarStride`` keep every sample.
    numBootstrap : int, default=200
        Bootstrap resamples for the BAR uncertainty (0 disables, returning ``nan``).
    seed : int, optional
        Seed for the bootstrap RNG, for reproducible uncertainties.
    mbarStride : int, default=1
        Samples to skip between the frames handed to MBAR. The default keeps every one, which is
        right whenever ``sampleInterval`` is set above the correlation time, since then the
        samples are already independent and striding would discard information the MD paid for.

        Independence is assumed here rather than measured, and ``sampleInterval`` is the knob that
        earns the assumption. For a capped residue in TIP3P the correlation time of the
        window-to-window energy difference is 0.2 to 0.4 ps, rising along the lambda path, so the
        default 1 ps interval sits a comfortable factor above it. The assumption is not load-bearing
        either way: if it fails, the block bootstrap sees the correlation and widens the error bar,
        as long as a window is several correlation times long (a warning says where one is not).
    validationIterations : int, default=500
        Number of titration sweeps of a validation.
    validationMDSteps : int, default=5000
        MD steps between titration sweeps during validation.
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
            whole = int(value) if isinstance(value, float) and value.is_integer() else value         # (5e7 is one)
            if isinstance(whole, bool) or not isinstance(whole, (int, np.integer)):
                raise TypeError(f"{name} is a whole number, not {value!r}.")
            least = 2 if name == "numWindows" else 0
            if whole < least:
                raise ValueError(f"{name} must be at least {least}, and is {value}.")
            setattr(self, name, int(whole))

    @classmethod
    def preset(cls, name: str, **changes: Any) -> "CalibrationProtocol":
        """
        One of three schedules by its name, with ``changes`` to single fields.

        ``"quick"`` is 8 windows of 0.1 ns, to see that everything runs. ``"standard"``, the defaults of the class, is 24 windows of
        1 ns, for a value to a few tenths of a kJ/mol. ``"production"`` is 24 windows of 100 ns, the schedule of the tables that come with
        Protonica: 0.02 kJ/mol, for 2.4 microseconds of each protonation state. A validation has 100, 500 and 10 000
        titration sweeps. (The times are for steps of 2 fs.)

        Parameters
        ----------
        name : str
            ``"quick"``, ``"standard"`` or ``"production"``.
        **changes
            Fields of the class that shall have another value, as ``numWindows=32``.

        Returns
        -------
        CalibrationProtocol
        """
        if name not in _PRESETS:
            raise ValueError(f"There is no schedule {name!r}. There are {', '.join(map(repr, _PRESETS))}.")
        return cls(**{**_PRESETS[name], **changes})

    @property
    def numSamples(self) -> int:
        """The samples of a window: ``productionSteps // sampleInterval``, and one where that is zero."""
        return max(1, self.productionSteps // max(1, self.sampleInterval))

    def lambdas(self) -> List[float]:
        """
        Return the evenly spaced lambda schedule from 0 (protonated) to 1 (deprotonated).

        Returns
        -------
        list of float
            ``numWindows`` values, ``0.0`` and ``1.0`` inclusive.
        """
        return [float(x) for x in np.linspace(0.0, 1.0, self.numWindows)]


_PRESETS: Dict[str, Dict[str, int]] = {
    "quick": {"numWindows": 8, "equilibrationSteps": 2_000, "productionSteps": 50_000, "sampleInterval": 500, "numBootstrap": 50,
              "validationIterations": 100, "validationMDSteps": 2_000},
    "standard": {},                                                  # (the defaults of the class)
    "production": {"equilibrationSteps": 20_000, "productionSteps": 50_000_000, "validationIterations": 10_000},
}


def _protocolOf(protocol: Union[None, str, CalibrationProtocol]) -> CalibrationProtocol:
    """A schedule that is given as such, or by the name of a preset; ``"standard"`` if none is given. One without a sample in its windows is refused."""
    protocol = CalibrationProtocol.preset(protocol or "standard") if protocol is None or isinstance(protocol, str) else protocol
    if protocol.sampleInterval > protocol.productionSteps:
        raise ValueError(f"A window of {protocol.productionSteps} steps (productionSteps) has no sample in it, with one in every {protocol.sampleInterval} "
                         f"(sampleInterval).")
    return protocol


def _lambda_driver(simulation, siteIndex: int, fromState: int, toState: int):
    """
    A callable that puts one site a fraction ``lam`` along ``fromState -> toState``, plus its undo.

    Returns ``(set_lambda, restore)``. Under parameter offsets the Context evaluates
    ``base + sum(global * offset)``, so the charging path is driven by writing the site's globals
    with ``Context.setParameter``, never touching the base parameters. That is both the cheap route
    and the honest one: ``setParameter`` pushes a handful of scalars, where writing the base
    rewrote every particle of the site and pushed the whole nonbonded parameter array through
    ``updateParametersInContext`` -- once per window, per retained frame.

    :meth:`~protonica.offsets.ProtonationLambdas.interpolated` blends the two states' globals
    linearly and the parameters are affine in the globals, so the path is exactly the linear charge
    interpolation a direct base-parameter write would produce: bit-identical in double precision,
    and on a GPU differing only by that platform's own precision, to which a base write is equally
    subject.

    Every one of the site's globals is written on each call, so the site's incoming state cannot
    leak into the windows; it is saved here and handed back by ``restore``.

    Parameters
    ----------
    simulation : CpHSimulation
        The simulation whose Context holds the globals.
    siteIndex : int
        Index of the titration site being charged.
    fromState, toState : int
        State indices at ``lam = 0`` and ``lam = 1`` respectively.

    Returns
    -------
    tuple of (callable, callable)
        ``set_lambda(lam)``, and ``restore()`` to put the site back as it was found.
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
    Charging free energy ``G(deprotonated) - G(protonated)`` of the model compound.

    Samples equilibrium MD at each lambda window along the linear-charge path between the two
    states (the exact path the NCMC switch drives through the site's globals, scaled 1-4
    exceptions included), evaluates the reduced energy at the neighboring windows, and
    combines adjacent-window BAR estimates. The context's charge state is snapshotted and
    restored, so the caller's protonation bookkeeping is left untouched.

    Parameters
    ----------
    simulation : CpHSimulation
        A prepared, solvated model-compound simulation with positions and velocities set. Its
        structural-MD integrator (index 0) samples each window; nothing is frozen (an
        equilibrium free energy, not an NCMC switch).
    protonatedState, deprotonatedState : int
        State indices of the site defining lambda=0 and lambda=1.
    protocol : CalibrationProtocol
        Sampling schedule.
    siteIndex : int, default=0
        Index of the titratable site (a model compound has one).

    Returns
    -------
    deltaG : float
        ``G(deprotonated) - G(protonated)`` in kJ/mol -- i.e. ``Delta G_ref`` before any
        finite-size correction.
    std : float
        BAR standard error in kJ/mol (``nan`` if the protocol disables bootstrapping).
    """
    context = simulation.context
    # noinspection PyProtectedMember
    #   TitrationManager/CpHSimulation are tightly coupled collaborators here; _RT is the
    #   thermal-energy helper (there is no public accessor).
    rt = simulation._RT().value_in_unit(u.kilojoule_per_mole)
    lambdas = protocol.lambdas()
    # The charging path is driven through the site's offset globals, so the base parameters are
    # never written and nothing has to be snapshotted or put back but the globals themselves.
    set_lambda, restore_lambdas = _lambda_driver(
        simulation, siteIndex, protonatedState, deprotonatedState)

    def reduced_potential(lam_value: float) -> float:
        set_lambda(lam_value)
        energy = context.getState(getEnergy=True).getPotentialEnergy()
        return energy.value_in_unit(u.kilojoule_per_mole) / rt

    # forward[k]: reduced (U_{k+1} - U_k) on window-k samples; backward[k]: (U_{k-1} - U_k).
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
                set_lambda(lam)  # restore this window's charges for continued sampling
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
    Charging free energy ``G(deprotonated) - G(protonated)`` by MBAR over all lambda windows.

    Samples the same equilibrium-MD lambda schedule as :func:`chargingFreeEnergy`, but records
    each retained frame's reduced potential in *every* window (not just its neighbors) and
    combines them with :func:`mbar`. Reports an autocorrelation-aware **block-bootstrap** error
    and the adjacent-window **overlap** -- so a hysteretic/under-converged window (as for a
    buried net-charge change) shows up as low overlap and an honestly large uncertainty rather
    than a deceptively tight pairwise-BAR error. A sequential-BAR value on the same frames is
    returned as a cross-check.

    Parameters
    ----------
    simulation : CpHSimulation
        Prepared solvated model-compound simulation (see :func:`chargingFreeEnergy`).
    protonatedState, deprotonatedState : int
        State indices defining lambda=0 and lambda=1.
    protocol : CalibrationProtocol
        Sampling schedule (windows, equilibration/production steps, sample interval, seed).
    siteIndex : int, default=0
        Titratable-site index.
    mbarStride : int, optional
        Samples to skip between retained frames, overriding ``protocol.mbarStride``.
    uknPath : str, optional
        If given, the retained frames' reduced-potential matrix (with each frame shifted by its
        own first-column value -- MBAR, BAR, the bootstrap and any autocorrelation estimate are
        invariant to a per-frame constant, and the shift keeps the entries exactly representable
        in float32 at half the size), together with ``N_k``, the lambda schedule and the sampled
        box volumes, is written there as a compressed ``.npz``. This is what lets block lengths
        and error models be re-validated offline instead of re-running days of MD.
    numBootstrap : int, optional
        Block-bootstrap resamples for the uncertainty; defaults to ``protocol.numBootstrap``
        (``0`` disables, returning ``nan``, and so does one frame per window).
    progress : callable, optional
        Called ``progress(steps_done, total_steps)`` periodically as MD advances -- several times
        per lambda window, not just at window boundaries -- so a long window still streams a live
        heartbeat/ETA (e.g. an ``mdinfo``-style status file) during non-interactive runs.
        ``steps_done`` is cumulative integrated MD steps; ``total_steps`` the run total. Never
        affects the result.
    directory : str, optional
        A folder in which every window is kept once it is finished. A calculation that was stopped
        goes on when it is asked for again with the same folder, from where the last of these windows
        ended; the simulation has to be one of the same system. A folder that holds the windows of
        another System, other states or another schedule is refused. The caller removes it when the
        result is kept.

    Returns
    -------
    MbarChargingResult
        ``deltaG`` (kJ/mol) and its diagnostics.

    Warns
    -----
    RuntimeWarning
        If two neighboring windows hardly overlap, or a window is too short for the standard error:
        fewer than four blocks of correlated frames.
    """
    context = simulation.context
    # noinspection PyProtectedMember
    rt = simulation._RT().value_in_unit(u.kilojoule_per_mole)
    lambdas = protocol.lambdas()
    n_states = len(lambdas)
    # The charging path is driven through the site's offset globals, so the base parameters are
    # never written and nothing has to be snapshotted or put back but the globals themselves.
    set_lambda, restore_lambdas = _lambda_driver(
        simulation, siteIndex, protonatedState, deprotonatedState)

    reweight_seconds = 0.0          # cost of cross-evaluating retained frames in every window
    md_seconds = 0.0                # cost of the dynamics itself

    volumes: List[float] = []               # box volume per retained frame (the NPT receipt)

    def reduced_row() -> np.ndarray:
        nonlocal reweight_seconds
        t0 = time.perf_counter()
        row = np.empty(n_states)
        for j, lam_j in enumerate(lambdas):
            set_lambda(lam_j)
            state = context.getState(getEnergy=True)
            if j == 0:                      # box vectors ride along on any State, so this is free
                a, b, c = state.getPeriodicBoxVectors().value_in_unit(u.nanometer)
                volumes.append(float(np.linalg.det(np.array([a, b, c], dtype=float))))
            row[j] = state.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole) / rt
        reweight_seconds += time.perf_counter() - t0
        return row

    numSamples = protocol.numSamples
    stride = max(1, protocol.mbarStride if mbarStride is None else mbarStride)
    report_every = max(1, numSamples // 25)               # ~25 progress heartbeats per window
    steps_per_window = protocol.equilibrationSteps + numSamples * protocol.sampleInterval
    total_steps = n_states * steps_per_window
    samples: List[np.ndarray] = []                       # per window: (frames, n_states)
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
                    progress(steps_done, total_steps)    # heartbeat after this window's equilibration
            rows: List[np.ndarray] = []
            for s in range(numSamples):
                if protocol.sampleInterval:
                    _t = time.perf_counter()
                    simulation.step(protocol.sampleInterval)
                    md_seconds += time.perf_counter() - _t
                    steps_done += protocol.sampleInterval
                if s % stride == 0:
                    rows.append(reduced_row())
                    set_lambda(lam)                      # restore this window's charges
                if progress is not None and ((s + 1) % report_every == 0 or time.monotonic() - said > 60.0):
                    progress(steps_done, total_steps)    # intra-window heartbeat (sub-window granularity)
                    said = time.monotonic()
            samples.append(np.asarray(rows))
            if not np.isfinite(samples[-1]).all():           # (before the window is kept, and the next begins where it ended)
                raise mm.OpenMMException(f"Energy is NaN in the window at lambda = {lam:g}")
            if kept is not None:
                kept.write(len(samples) - 1, context, energies=samples[-1], volumes=np.asarray(volumes[before:]))
            if progress is not None:
                progress(steps_done, total_steps)        # window complete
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
        # Without any overlap the equations are solved by zero for every window, and so is every
        # resample of the bootstrap: 0.00 +/- 0.00.
        k = int(np.argmin(overlaps))
        warnings.warn(
            f"The windows at lambda = {lambdas[k]:g} and {lambdas[k + 1]:g} hardly overlap (overlapMin "
            f"is {overlapMin:.2g}, on a scale from 0 to 1): the samples do not tell the free energy "
            f"between them, and the standard error does not show it. Take more windows "
            f"(CalibrationProtocol.numWindows).", RuntimeWarning, stacklevel=2)
    n_eff = 1.0 / np.sum(weights ** 2, axis=1)           # Kish effective size per state

    # Sequential-BAR cross-check on the retained frames.
    bar_df = 0.0
    for k in range(n_states - 1):
        fwd = samples[k][:, k + 1] - samples[k][:, k]
        rev = samples[k + 1][:, k] - samples[k + 1][:, k + 1]
        bar_df += _bar_point(np.asarray(fwd), np.asarray(rev))
    barDeltaG = bar_df * rt

    # Autocorrelation-aware block bootstrap: block length ~2x the worst IAT seen in each window's
    # perturbation energies. The adjacent-window difference alone proved blind to a slow
    # orthogonal mode of the carboxylate anti (second-numbered proton) microstates: across two
    # production calibrations, their exactly-degenerate OD1/OD2 pairs scattered ~2x wider than
    # the bootstrap error claimed while the syn pairs were calibrated (x0.87), so the end-to-end
    # difference -- the full charging perturbation, and the cheapest series with a chance of
    # projecting on such a mode -- is timed as well and the longer of the two wins per window.
    n_boot = protocol.numBootstrap if numBootstrap is None else numBootstrap
    taus = [max(_integrated_autocorr_time(_window_delta(samples, k, n_states)),
                _integrated_autocorr_time(samples[k][:, -1] - samples[k][:, 0]))
            for k in range(n_states) if len(samples[k])]
    per_window = [max(1, int(math.ceil(2.0 * t))) for t in taus]
    blockLength = max(per_window) if per_window else 1     # conservative: the worst window sets it

    if uknPath:
        # Offline re-analysis dump (see the uknPath parameter). u_kn minus its first row is the
        # same estimator input up to a per-frame constant; entries are then O(10^2), exact in
        # float32.
        np.savez_compressed(
            uknPath,
            u_kn=(u_kn - u_kn[0]).astype(np.float32),
            N_k=np.asarray(N_k, dtype=np.int64),
            lambdas=np.asarray(lambdas, dtype=np.float64),
            volumes_nm3=np.asarray(volumes, dtype=np.float32),
            rt_kJ_per_mol=np.float64(rt),
            stride=np.int64(stride), block_len=np.int64(blockLength))    # the keywords name the file's arrays
    std = float("nan")
    if n_boot and n_boot > 0 and _BLOCKS * blockLength > min(N_k):
        warnings.warn(
            f"The windows are too short for a standard error: {min(N_k)} frames in each, in blocks of "
            f"{blockLength} that may be correlated. "
            + ("The one reported is too small. " if max(N_k) > 1 else "")
            + "Take more samples (CalibrationProtocol.productionSteps).", RuntimeWarning, stacklevel=2)
    if n_boot and n_boot > 0 and max(N_k) > 1:
        rng = np.random.default_rng(protocol.seed)
        boot = np.empty(n_boot)
        for b in range(n_boot):
            # (the free energies differ little from those of all samples, so the weights that are there serve for each resample)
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
    A macrostate reference energy and the microstate breakdown it was combined from.

    Attributes
    ----------
    deltaG : float
        Macrostate ``Delta G_ref`` (kJ/mol) from :func:`boltzmannCombineReferenceEnergies`.
    std : float
        Propagated bootstrap standard error (kJ/mol).
    weights : list of float
        Boltzmann weight of each protonated microstate (parallel to ``microstates``).
    microstates : list of (int, MbarChargingResult)
        ``(stateIndex, per-microstate charging-FE result)`` for every combined microstate.
    """
    deltaG: float
    std: float
    weights: List[float]
    microstates: List[Tuple[int, "MbarChargingResult"]]
    #: The side the microstates are on (:func:`channelEdges`): ``"protonated"`` -- several protonated
    #: microstates against one deprotonated state -- or ``"deprotonated"``.
    side: str = "protonated"

    @property
    def overlapMin(self) -> float:
        """Worst adjacent-window overlap across the combined microstates."""
        return min((r.overlapMin for _s, r in self.microstates), default=float("nan"))

    @property
    def volumeMean(self) -> float:
        """Mean volume (nm^3) of the box over the sampling of all combined microstates."""
        return float(np.mean([r.volumeMean for _s, r in self.microstates])) if self.microstates else float("nan")

    @property
    def reweightFraction(self) -> float:
        """Largest share of run time any combined microstate spent cross-evaluating frames.

        High values mean the K-fold reweighting is competing with the dynamics; the lever is a
        larger ``sampleInterval``, which cuts frames and cost together while leaving them
        independent, rather than an ``mbarStride`` above 1, which cuts frames alone."""
        vals = [r.reweightFraction for _s, r in self.microstates
                if isinstance(r.reweightFraction, float) and math.isfinite(r.reweightFraction)]
        return max(vals) if vals else float("nan")

    @property
    def stride(self) -> int:
        """Largest stride any combined microstate settled on, i.e. the coarsest subsampling the
        measured correlation times called for."""
        return max((r.stride for _s, r in self.microstates), default=1)


def macrostateChargingFreeEnergy(
        simulation: "CpHSimulation", protonatedStates: Sequence[int], deprotonatedState: int,
        protocol: CalibrationProtocol, *, siteIndex: int = 0,
        commonEquilibrationSteps: int = 0) -> MacrostateReference:
    """
    Macrostate charging free energy: combine several protonated microstates sharing one
    deprotonated state (e.g. the four syn/anti carboxylic-acid rotamers).

    Runs :func:`chargingFreeEnergyMBAR` for each state in ``protonatedStates`` against the
    common ``deprotonatedState`` and combines them with
    :func:`boltzmannCombineReferenceEnergies` (errors propagated). With a single protonated
    state it reduces exactly to one :func:`chargingFreeEnergyMBAR` call, so callers can route
    every channel through it uniformly.

    To keep the comparison fair, all microstates start from a **common** configuration: the
    context is snapshotted once (after optional ``commonEquilibrationSteps`` of MD) and every
    microstate's sampling is reset to that snapshot -- otherwise the first microstate would
    cold-start from the built/minimized config while later ones inherit warm, relaxed ones,
    biasing the first low.

    Parameters
    ----------
    simulation : CpHSimulation
        Prepared solvated model-compound simulation.
    protonatedStates : sequence of int
        State indices of the protonated microstates to combine (all sharing
        ``deprotonatedState``).
    deprotonatedState : int
        The common deprotonated state index (lambda = 1 endpoint).
    protocol : CalibrationProtocol
        Sampling schedule handed to each microstate's :func:`chargingFreeEnergyMBAR`.
    siteIndex : int, default=0
        Titratable-site index.
    commonEquilibrationSteps : int, default=0
        MD steps run once before snapshotting the shared start (0 = snapshot the built config;
        each microstate still gets ``protocol.equilibrationSteps`` per window on top).

    Returns
    -------
    MacrostateReference
        The combined ``deltaG`` / ``std`` plus the per-microstate results and weights.
    """
    context = simulation.context
    if commonEquilibrationSteps:
        simulation.step(commonEquilibrationSteps)
    start = context.getState(getPositions=True, getVelocities=True)
    temperature = simulation.temperature

    micro: List[Tuple[int, MbarChargingResult]] = []
    for state in protonatedStates:
        context.setPeriodicBoxVectors(*start.getPeriodicBoxVectors())   # the barostat moved it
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
    A channel's reference energy over its edges (:func:`channelEdges`): each edge's charging free
    energy from one common start, as :func:`macrostateChargingFreeEnergy` runs the protonated
    microstates, combined by :func:`combineChannel` on the channel's side. On the protonated side it
    is :func:`macrostateChargingFreeEnergy`; ``microstates`` then lists each edge by the state on
    the channel's side (the protonated or the deprotonated microstate).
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
        context.setPeriodicBoxVectors(*start.getPeriodicBoxVectors())   # the barostat moved it
        context.setPositions(start.getPositions())
        context.setVelocities(start.getVelocities())
        micro.append((deprot, chargingFreeEnergyMBAR(simulation, prot, deprot, protocol, siteIndex=siteIndex)))
    dg, std, weights = combineChannel([r.deltaG for _s, r in micro], [r.std for _s, r in micro],
                                       temperature, side)
    return MacrostateReference(dg, std, [float(w) for w in weights], micro, side)


def _isHybrid(simulation: "CpHSimulation") -> bool:
    """Whether the simulation titrates by the hybrid explicit/implicit-solvent engine."""
    from ..hybrid import HybridGBMove  # local import: keeps this module importable standalone
    titration = getattr(simulation, "titration", None)
    return isinstance(getattr(titration, "move", None), HybridGBMove)


def hybridChargingFreeEnergy(simulation: "CpHSimulation", protonatedState: int,
                                deprotonatedState: int, protocol: CalibrationProtocol, *,
                                siteIndex: int = 0) -> Tuple[float, float]:
    r"""
    Reference deprotonation free energy of one microstate pair under the hybrid engine.

    The hybrid move accepts on the GB energy change of the stripped solute, evaluated at
    explicit-solvent configurations, so its reference energy is the free energy of that same
    perturbation over the same configurations. Both end states are sampled by explicit-solvent MD
    with the site held in them, the GB energy of switching to the other end state is recorded
    every ``sampleInterval`` steps, and the two work sets are combined by the Bennett acceptance
    ratio (:func:`bar`):

    .. math:: \Delta G_\mathrm{ref} = k_BT\,\mathrm{BAR}\big(
              \beta\Delta E_\mathrm{GB}^{\mathrm{AH}\to\mathrm{A^-}}\,|\,\mathrm{AH};\;
              \beta\Delta E_\mathrm{GB}^{\mathrm{A^-}\to\mathrm{AH}}\,|\,\mathrm{A^-}\big).

    No lambda windows are needed: the perturbation is a charge swap in a continuum solvent, whose
    energy change fluctuates by a few kT, not the hundreds of an explicit-solvent swap. The
    explicit Context is never switched part way -- it is held in one end state or the other --
    and the GB evaluations do not touch it.

    This is the estimate of the ensemble the hybrid chain would sample if its protonation moves
    were exact; they are not (the post-acceptance relaxation lies outside the acceptance test),
    so validate the result by titration at ``pH = pKa`` (:func:`titrationFraction`), which
    measures the chain actually run, and refine if needed.

    Parameters
    ----------
    simulation : CpHSimulation
        A model-compound simulation built with the hybrid engine (positions and velocities set).
    protonatedState, deprotonatedState : int
        The pair's state indices.
    protocol : CalibrationProtocol
        Uses ``equilibrationSteps`` (MD discarded in each end state before sampling),
        ``productionSteps`` and ``sampleInterval`` (``productionSteps // sampleInterval``
        samples per end state), ``numBootstrap`` and ``seed``. ``numWindows`` is not used.
    siteIndex : int, default=0
        Index of the titratable site.

    Returns
    -------
    deltaG : float
        ``G(A-) - G(AH)`` in kJ/mol, the reference-energy sign convention.
    std : float
        Bootstrap standard error in kJ/mol (``nan`` when ``protocol.numBootstrap == 0``).

    Raises
    ------
    ValueError
        If the simulation was not built with the hybrid engine, or the protocol samples nothing.
    """
    if not _isHybrid(simulation):
        raise ValueError(
            "hybridChargingFreeEnergy needs a simulation built with the hybrid engine "
            "(CpHSimulation(..., engine=HybridGBEngine())); for the NCMC engine use "
            "chargingFreeEnergyMBAR.")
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
    A hybrid-engine macrostate reference energy and the microstate values it was combined from.

    Attributes
    ----------
    deltaG : float
        Macrostate ``Delta G_ref`` (kJ/mol) from :func:`boltzmannCombineReferenceEnergies`.
    std : float
        Propagated bootstrap standard error (kJ/mol).
    weights : list of float
        Boltzmann weight of each protonated microstate.
    micro : list of (int, float, float)
        ``(state, deltaG, std)`` per protonated microstate.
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
    Hybrid-engine macrostate reference energy: :func:`hybridChargingFreeEnergy` per protonated
    microstate, combined by :func:`boltzmannCombineReferenceEnergies`.

    The counterpart of :func:`macrostateChargingFreeEnergy` for the hybrid engine, with the same
    degeneracy-free (log-mean-exp) convention -- the hybrid move proposes through the same
    :class:`~protonica.moves.SingleSiteMove` -- and the same shared starting configuration for
    every microstate.

    Parameters
    ----------
    simulation : CpHSimulation
        A model-compound simulation built with the hybrid engine.
    protonatedStates : sequence of int
        The protonated microstates, all sharing ``deprotonatedState``.
    deprotonatedState : int
        The common deprotonated state.
    protocol : CalibrationProtocol
        Sampling schedule, see :func:`hybridChargingFreeEnergy`.
    siteIndex : int, default=0
        Titratable-site index.
    commonEquilibrationSteps : int, default=0
        MD steps run once before the shared starting configuration is taken.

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
    """What :func:`calibrateSite` gives for a channel, ``(deltaG, std)``, and the mean volume of the box behind it."""

    volumeMean: float = float("nan")


def calibrateSite(simulation: "CpHSimulation", protocol: CalibrationProtocol, *,
                   siteIndex: int = 0,
                   keys: Optional[Sequence[str]] = None) -> Dict[str, Tuple[float, float]]:
    """
    Estimate every reference deprotonation free energy of a model compound's site.

    Routes every channel through :func:`channelEdges` and :func:`channelChargingFreeEnergy`, so a
    channel represented by several protonated microstates (a carboxylate's four syn/anti x OD1/OD2
    rotamers) or deprotonated ones (the neutral N-terminal proline's two invertomers) is
    Boltzmann-combined into one **macrostate** reference energy rather than represented by a single
    microstate, which would bias ``Delta G_ref`` whenever they differ in energy (see
    :func:`boltzmannCombineReferenceEnergies` and :func:`combineChannel`). A single-microstate
    channel (histidine ``"HD1"`` / ``"HE2"``, CYS, LYS, TYR) reduces to one
    :func:`chargingFreeEnergyMBAR` call.

    A simulation built with the hybrid engine (``engine=HybridGBEngine(...)``) is calibrated for
    that engine instead: each microstate's value comes from :func:`hybridChargingFreeEnergy`
    and the combination is :func:`hybridMacrostateFreeEnergy`, so the result is a GB
    reference energy for the file the hybrid engine reads.

    Parameters
    ----------
    simulation : CpHSimulation
        The solvated model-compound simulation (see :func:`chargingFreeEnergyMBAR`).
    protocol : CalibrationProtocol
        Sampling schedule.
    siteIndex : int, default=0
        Index of the titratable site.
    keys : sequence of str, optional
        Reference-energy keys to calibrate. Defaults to the residue's keys in the
        simulation's pKa map (e.g. ``["default"]`` or ``["HD1", "HE2"]``).

    Returns
    -------
    dict
        ``{key: (Delta G_ref, standard error)}`` in kJ/mol: the macrostate charging free
        energies (Boltzmann-combined over each channel's protonated microstates).

    Raises
    ------
    ValueError
        If a key stands for no channel of the site, before anything is sampled.
    """
    site = simulation.titrationSites[siteIndex]
    if keys is None:
        keys = _channelKeys(simulation, site)

    hybrid = _isHybrid(simulation)
    _checkKeys(site, keys)
    channels = {key: channelEdges(site, key) for key in keys}     # a wrong key stops before any is sampled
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

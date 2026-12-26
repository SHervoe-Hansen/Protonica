"""
Free energies from sampled energies: Bennett's acceptance ratio between two states (:func:`bar`) and between many (:func:`mbar`), how
much neighboring states have in common, and the resampling in blocks that gives an error for correlated samples. NumPy alone.
"""
import math
import warnings
from dataclasses import dataclass
from typing import Iterator, List, Optional, Sequence, Tuple

import numpy as np


def _fermi(x: np.ndarray) -> np.ndarray:
    """
    Numerically safe Fermi function ``1 / (1 + exp(x))`` for an array of reduced arguments.

    Parameters
    ----------
    x : numpy.ndarray
        Reduced arguments.

    Returns
    -------
    numpy.ndarray
        ``1 / (1 + exp(x))`` with the exponent clipped to avoid overflow.
    """
    return 1.0 / (1.0 + np.exp(np.clip(x, -700.0, 700.0)))


def _bar_point(workForward: np.ndarray, workReverse: np.ndarray,
               tol: float = 1e-10, maxIterations: int = 500) -> float:
    """
    Solve the Bennett acceptance-ratio equation for the reduced free-energy difference.

    Parameters
    ----------
    workForward : numpy.ndarray
        Reduced forward work ``beta (U_B - U_A)`` evaluated on samples from state A.
    workReverse : numpy.ndarray
        Reduced reverse work ``beta (U_A - U_B)`` evaluated on samples from state B.
    tol : float, default=1e-10
        Convergence tolerance on the bracketed root.
    maxIterations : int, default=500
        Maximum bisection iterations.

    Returns
    -------
    float
        The reduced free-energy difference ``beta (F_B - F_A)``. Falls back to the
        exponential-average estimate when one side has no samples; ``nan`` if neither has any, or
        if a work value is ``nan``.
    """
    n_f, n_r = len(workForward), len(workReverse)
    if n_f + n_r == 0 or np.isnan(workForward).any() or np.isnan(workReverse).any():
        return float("nan")
    if n_f == 0:
        # Only reverse work: Zwanzig from B, Delta F = ln <exp(-w_r)>.
        return _logmeanexp(-workReverse)
    if n_r == 0:
        # Only forward work: Zwanzig from A, Delta F = -ln <exp(-w_f)>.
        return -_logmeanexp(-workForward)

    m = math.log(n_f / n_r)

    def g(df: float) -> float:
        # Monotonically increasing in df: -n_r as df->-inf, +n_f as df->+inf.
        left = np.sum(_fermi(workForward - df + m))
        right = np.sum(_fermi(workReverse + df - m))
        return float(left - right)

    lo, hi = -1000.0, 1000.0
    for _ in range(maxIterations):
        mid = 0.5 * (lo + hi)
        gm = g(mid)
        if abs(gm) < tol or (hi - lo) < tol:
            break
        if gm < 0.0:
            lo = mid
        else:
            hi = mid
    mid = 0.5 * (lo + hi)
    # A legitimate adjacent-window BAR difference is a few reduced units, so a root pinned at the
    # bracket edge means the true root lies outside [-1000, 1000] and the estimate is unreliable.
    if abs(mid) > 999.0:
        warnings.warn(
            "_bar_point: BAR root pinned at the edge of the [-1000, 1000] reduced-unit bracket; the "
            "per-window free-energy difference is unexpectedly large and the estimate may be unreliable.",
            RuntimeWarning,
            stacklevel=2,
        )
    return mid


def _logmeanexp(values: np.ndarray) -> float:
    """
    Stable ``log(mean(exp(values)))`` for a 1-D array.

    Parameters
    ----------
    values : numpy.ndarray
        Reduced values.

    Returns
    -------
    float
        ``log(mean(exp(values)))``; ``-inf`` for an empty array.
    """
    if len(values) == 0:
        return float("-inf")
    vmax = float(np.max(values))
    return vmax + math.log(float(np.mean(np.exp(values - vmax))))


def bar(workForward: Sequence[float], workReverse: Sequence[float], *,
        numBootstrap: int = 0, rng: Optional[np.random.Generator] = None) -> Tuple[float, float]:
    """
    Bennett acceptance-ratio free-energy difference from bidirectional reduced work.

    Parameters
    ----------
    workForward : sequence of float
        Reduced forward work ``beta (U_B - U_A)`` on samples from state A.
    workReverse : sequence of float
        Reduced reverse work ``beta (U_A - U_B)`` on samples from state B.
    numBootstrap : int, default=0
        Bootstrap resamples for the uncertainty; ``0`` returns ``nan`` for the standard error.
    rng : numpy.random.Generator, optional
        Random generator for the bootstrap (a default is created if omitted).

    Returns
    -------
    delta_f : float
        Reduced free-energy difference ``beta (F_B - F_A)``; ``nan`` if a work value is.
    std : float
        Bootstrap standard error (in reduced units), or ``nan`` when ``numBootstrap == 0`` or no
        side has two samples. It takes the samples for independent.

    Warns
    -----
    RuntimeWarning
        If the two states hardly overlap: the samples then do not tell the free energy, and neither
        value is to be trusted.
    """
    w_f = np.asarray(workForward, dtype=float)
    w_r = np.asarray(workReverse, dtype=float)
    delta_f = _bar_point(w_f, w_r)
    if math.isnan(delta_f):
        return delta_f, float("nan")
    overlap = _workOverlap(w_f, w_r, delta_f)
    if overlap < _LOW_OVERLAP:
        # Without any overlap every value between the two sets of work solves the equation, for the
        # samples as for each of their resamples.
        warnings.warn(
            f"The two states hardly overlap ({overlap:.2g}, on a scale from 0 to 1): the work does not tell "
            f"the free energy between them, and the standard error does not show it.",
            RuntimeWarning, stacklevel=2)

    if numBootstrap <= 0 or max(len(w_f), len(w_r)) < 2:
        return delta_f, float("nan")

    if rng is None:
        rng = np.random.default_rng()
    estimates = np.empty(numBootstrap)
    for b in range(numBootstrap):
        bf = rng.choice(w_f, size=len(w_f), replace=True) if len(w_f) else w_f
        br = rng.choice(w_r, size=len(w_r), replace=True) if len(w_r) else w_r
        estimates[b] = _bar_point(bf, br)
    return delta_f, float(np.std(estimates))


def _workOverlap(workForward: np.ndarray, workReverse: np.ndarray, deltaF: float) -> float:
    """
    How far two states overlap, on the scale of :func:`mbarOverlaps`, from the reduced work between
    them and their free-energy difference.
    """
    potentials = np.array([np.concatenate([np.zeros(len(workForward)), workReverse]),
                           np.concatenate([workForward, np.zeros(len(workReverse))])])
    weights = mbarWeights(potentials, [len(workForward), len(workReverse)], np.array([0.0, deltaF]))
    return float(mbarOverlaps(weights)[0])


#: How many samples are worked on at a time. A matrix of 24 windows of 100 000 samples has 460 MB, and a copy of it as many.
_CHUNK = 1 << 14

#: Below this share of what two states have in common the samples do not tell the free energy between them, and it stays as it was guessed.
_NOTHING_IN_COMMON = 1e-10


def _chunks(numSamples: int) -> Iterator[slice]:
    return (slice(start, start + _CHUNK) for start in range(0, numSamples, _CHUNK))


def _logOfSum(exponents: np.ndarray, axis: int) -> np.ndarray:
    """``log(sum(exp(exponents)))`` along an axis, for exponents of any size."""
    top = exponents.max(axis=axis, keepdims=True)
    return np.log(np.exp(exponents - top).sum(axis=axis)) + top.squeeze(axis)


def mbar(u_kn: np.ndarray, N_k: Sequence[int], *, fGuess: Optional[np.ndarray] = None,
         tol: float = 1e-7, maxIterations: int = 1000) -> np.ndarray:
    """
    Multistate Bennett acceptance ratio: dimensionless free energies of K states.

    Solves the MBAR self-consistent equations (Shirts & Chodera, J. Chem. Phys. 129, 124105)
    by Newton's method, using all samples from all states jointly -- the
    multistate generalization of :func:`bar`. For ``K == 2`` it reproduces BAR exactly.

    Parameters
    ----------
    u_kn : numpy.ndarray, shape (K, N)
        Reduced potential of each of the ``N`` pooled samples evaluated in each of the ``K``
        states (``u_kn[k, n] = beta U_k(x_n)``).
    N_k : sequence of int, length K
        Number of samples drawn from each state, ordered to match the columns of ``u_kn``
        (so ``sum(N_k) == N``). It may be 0: the free energy of such a state comes from the samples
        of the others.
    fGuess : numpy.ndarray, optional
        Initial dimensionless free energies. They are also what is returned between states whose samples
        have nothing in common. Without them the start is BAR from each state to the next, which is close
        where the states are a ladder.
    tol : float, default=1e-7
        Convergence tolerance on the maximum free-energy change between iterations.
    maxIterations : int, default=1000
        Iteration cap. A ladder takes three or four, and a hundred from a guess that is far off.

    Returns
    -------
    numpy.ndarray, shape (K,)
        Dimensionless free energies ``f_k`` with the gauge ``f_0 = 0``.
    """
    u_kn, N_k = np.asarray(u_kn, dtype=float), np.asarray(N_k, dtype=float)
    sampled = N_k > 0.0
    own, counts = (u_kn, N_k) if sampled.all() else (u_kn[sampled], N_k[sampled])
    f_own = _alongTheStates(own, counts) if fGuess is None else np.array(fGuess, dtype=float)[sampled]
    # The equations as they are written give free energies from free energies, and at the solution the same ones. Applied again and
    # again they lead to it from anywhere, in hundreds of steps where neighbors have little in common. So they are applied
    # once, which is a first step from a poor guess and the proof of the solution, and Newton's method goes on from there.
    left, solved = maxIterations, False
    while left > 0 and not solved:
        step = f_own - _fromSamples(own, own, counts, f_own)
        f_own, left, solved = f_own - step, left - 1, float(np.ptp(step)) < tol
        if not solved and left > 0:
            change, used = _changeToSolution(mbarWeights(own, counts, f_own), counts, tol=tol, maxIterations=left)
            f_own, left = f_own + change, left - used
    if not solved:
        warnings.warn(
            f"mbar did not converge to tol={tol:g} within {maxIterations} iterations (the last one changed the free "
            f"energies by {np.ptp(step):g}); the returned estimate may be unreliable.", RuntimeWarning, stacklevel=2)
    f = np.empty(len(u_kn))
    f[sampled] = f_own
    if not sampled.all():
        f[~sampled] = _fromSamples(u_kn[~sampled], own, counts, f_own)
    return f - f[0]


def _alongTheStates(u_kn: np.ndarray, N_k: np.ndarray) -> np.ndarray:
    """A start for :func:`mbar`: the free energies from each state to the next, by BAR between the two."""
    ends = np.cumsum(N_k).astype(int)
    samples = [slice(end - int(count), end) for end, count in zip(ends, N_k)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)          # (where the states are no ladder it is a poor start, and no more)
        steps = [_bar_point(u_kn[k + 1, own] - u_kn[k, own], u_kn[k, following] - u_kn[k + 1, following])
                 for k, (own, following) in enumerate(zip(samples, samples[1:]))]
    return np.concatenate([[0.0], np.cumsum(steps)])


def _fromSamples(u_kn: np.ndarray, own: np.ndarray, N_k: np.ndarray, f: np.ndarray) -> np.ndarray:
    """The free energies of the states ``u_kn`` from samples (energies ``own``) of states whose free energies are ``f``."""
    parts = []
    for chunk in _chunks(own.shape[1]):
        mixture = _logOfSum((np.log(N_k) + f)[:, None] - own[:, chunk], axis=0)
        parts.append(_logOfSum(-u_kn[:, chunk] - mixture, axis=1))
    return -_logOfSum(np.array(parts), axis=0)


def mbarWeights(u_kn: np.ndarray, N_k: Sequence[int], f: np.ndarray) -> np.ndarray:
    """
    MBAR sample weights ``W[k, n]`` (each state's row sums to 1 over the pooled samples).

    ``W[k, n]`` is the normalized probability that pooled sample ``n`` carries in state ``k``;
    it underlies both the overlap matrix and the effective sample size.
    """
    u_kn, N_k, f = (np.asarray(array, dtype=float) for array in (u_kn, N_k, f))
    sampled, weights = N_k > 0.0, np.empty(u_kn.shape)
    for chunk in _chunks(u_kn.shape[1]):
        exponents = f[:, None] - u_kn[:, chunk]
        exponents -= exponents[sampled].max(axis=0)              # (cancels, and keeps the exponentials in range)
        np.exp(exponents, out=exponents)
        weights[:, chunk] = exponents / (N_k @ exponents)
    return weights


def _mixture(weights: np.ndarray, N_k: np.ndarray, change: np.ndarray,
             times: Optional[np.ndarray]) -> Tuple[float, np.ndarray, np.ndarray]:
    """
    The equations of MBAR at free energies that differ by ``change`` from those that ``weights`` are for.

    Returns the function that is lowest at the solution, the sum of each state's weights (1 at the solution) and those of the products of
    the weights of any two states. ``times`` says how often each sample counts (once, if it is ``None``).
    """
    top = change.max()                                           # (what all have in common drops out, and the rest stays in range)
    factor = np.exp(change - top)
    lowest, sums, products = -float(N_k @ (change - top)), np.zeros(len(N_k)), np.zeros((len(N_k), len(N_k)))
    for chunk in _chunks(weights.shape[1]):
        own = weights[:, chunk] * factor[:, None]
        mixture = N_k @ own
        often = np.ones(len(mixture)) if times is None else times[chunk]
        with np.errstate(divide="ignore", invalid="ignore"):      # (a step that goes too far leaves no number, and is not taken)
            own /= mixture
            lowest += float(often @ np.log(mixture))
        sums += own @ often
        products += (own * often) @ own.T
    return lowest, sums, products


def _changeToSolution(weights: np.ndarray, N_k: np.ndarray, times: Optional[np.ndarray] = None, *,
                      tol: float = 1e-7, maxIterations: int = 200) -> Tuple[np.ndarray, int]:
    """
    By how much the free energies that ``weights`` are for differ from the solution of MBAR's equations.

    With ``times`` it is the solution for samples of which each counts so often: a resample of a bootstrap needs no copy of
    the samples. The solution is the minimum of a convex function, and Newton's method finds it. Returns the change and how many
    steps it took. It is a part of the way if the solution is too far for these weights.
    """
    N_k = np.asarray(N_k, dtype=float)
    change = np.zeros(len(N_k))
    lowest, sums, products = _mixture(weights, N_k, change, times)
    for used in range(1, maxIterations + 1):
        if not sums.min() > 0.0:                                 # too far for these weights: an exponential is nothing, or no number
            return change, used
        # The curvature, scaled so that its values lie between 0 and 1. One is 0, for all free energies together are not
        # determined. So is one for every group of states that has no samples in common with the others.
        root = np.sqrt(N_k * sums)
        values, directions = np.linalg.eigh(np.eye(len(N_k)) - np.outer(N_k / root, N_k / root) * products)
        told = values > _NOTHING_IN_COMMON
        along = directions[:, told]
        step = -(along @ ((along.T @ (N_k * (sums - 1.0) / root)) / values[told])) / root
        size = float(np.ptp(step))
        if size < tol:
            break
        # Far from the minimum the step can be too long: it has to lead down, and no weight may be lost. (Close to the minimum the
        # function is flat to its last digit, and the step is right.)
        while True:
            there = _mixture(weights, N_k, change + step, times)
            if size < 1e-3 or (there[0] <= lowest + 1e-12 * abs(lowest) and there[1].min() > 0.0):
                break
            step, size = 0.25 * step, 0.25 * size
        change, (lowest, sums, products) = change + step, there
        if np.ptp(change) > 50.0:                                # (a long way: the equations as they are written put it right)
            return change, used
    return change + step, used


def mbarOverlaps(weights: np.ndarray) -> np.ndarray:
    """
    Adjacent-window overlap as the cosine similarity of successive weight rows, in ``[0, 1]``.

    ``1`` means two neighboring states reweight the same configurations identically (excellent
    overlap); values near ``0`` mean their sampled ensembles are effectively disjoint -- the
    fingerprint of a lagging/hysteretic window that biases the free energy.
    """
    out = []
    for k in range(weights.shape[0] - 1):
        a, b = weights[k], weights[k + 1]
        denom = math.sqrt(float(a @ a) * float(b @ b))
        out.append(float(a @ b) / denom if denom > 0.0 else 0.0)
    return np.asarray(out)


# Below this overlap of two neighboring windows the samples do not tell the free energy between them.
_LOW_OVERLAP = 0.03

# A window of fewer blocks of correlated frames than this does not tell the error of its estimate.
_BLOCKS = 4


def _integrated_autocorr_time(series: np.ndarray) -> float:
    """Integrated autocorrelation time via the initial-positive-sequence estimator."""
    x = np.asarray(series, dtype=float)
    n = len(x)
    if n < 4:
        return 1.0
    x = x - x.mean()
    var = float(x @ x) / n
    if var <= 0.0:
        return 1.0
    tau = 1.0
    for lag in range(1, n // 2):
        c = float(x[:-lag] @ x[lag:]) / (n * var)
        if c <= 0.0:
            break
        tau += 2.0 * c
    return max(1.0, tau)


def _window_delta(samples: List[np.ndarray], k: int, n_states: int) -> np.ndarray:
    """Window ``k``'s frames as the energy DIFFERENCE to an adjacent window, ``u_j(x) - u_k(x)``.

    This, not the total reduced potential, is what the free energy depends on. ``u_k(x)`` is the
    potential of the whole solvated box, dominated by bulk water that cancels exactly in the
    difference, since the perturbation only moves charge on a handful of solute atoms. Timing the
    autocorrelation of the total therefore measures bulk solvent relaxation, which the estimate is
    independent of, and overstates the correlation time of the estimator by an order of magnitude
    (measured at ~1.7 ps against ~0.2 ps for a capped cysteine in TIP3P).

    The last window has no ``k+1``, so it looks backwards; the pair is adjacent either way.
    """
    j = k + 1 if k + 1 < n_states else k - 1
    return samples[k][:, j] - samples[k][:, k]


def _blockResample(numFrames: int, blockLength: int, rng: np.random.Generator) -> np.ndarray:
    """How often each of a window's frames is in a resample that is drawn in blocks of successive frames."""
    if numFrames == 0 or blockLength >= numFrames:
        drawn = rng.integers(0, numFrames, size=numFrames) if numFrames else np.empty(0, dtype=int)
    else:
        starts = rng.integers(0, numFrames - blockLength + 1, size=math.ceil(numFrames / blockLength))
        drawn = (starts[:, None] + np.arange(blockLength)).ravel()[:numFrames]
    return np.bincount(drawn, minlength=numFrames).astype(float)


@dataclass
class MbarChargingResult:
    """Result of :func:`chargingFreeEnergyMBAR` -- the value plus overlap/quality diagnostics."""
    deltaG: float          # kJ/mol, G(deprotonated) - G(protonated)
    std: float              # kJ/mol, block-bootstrap standard error (autocorrelation-aware); nan if not told
    overlapMin: float      # smallest adjacent-window weight overlap (0..1); low => hysteresis
    nEffMin: float        # smallest per-window effective sample size (Kish)
    framesPerWindow: int  # frames retained per window for the MBAR energy matrix
    blockLength: int          # bootstrap block length (~2x integrated autocorrelation time)
    barDeltaG: float      # sequential-BAR value on the same frames (cross-check), kJ/mol
    stride: int = 1         # samples skipped between retained frames (measured, unless overridden)
    reweightFraction: float = float("nan")   # share of run time spent cross-evaluating frames
    volumeMean: float = float("nan")     # mean box volume over retained frames, nm^3 (NPT receipt)
    volumeSD: float = float("nan")       # its standard deviation, nm^3; ~0 under NVT or a pinned box

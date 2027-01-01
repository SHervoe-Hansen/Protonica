"""
Estimate free energies from sampled energies.

The module contains the Bennett acceptance ratio for two states (:func:`bar`) and for many states
(:func:`mbar`). It also contains the overlap of neighboring states and a resampling in blocks, which
gives an error for correlated samples. NumPy is the only dependency.
"""
import math
import warnings
from dataclasses import dataclass
from typing import Iterator, List, Optional, Sequence, Tuple

import numpy as np


def _fermi(x: np.ndarray) -> np.ndarray:
    """
    Return the Fermi function ``1 / (1 + exp(x))`` for an array of reduced arguments, without
    overflow.

    Parameters
    ----------
    x : numpy.ndarray
        The reduced arguments.

    Returns
    -------
    numpy.ndarray
        ``1 / (1 + exp(x))``, with the exponent clipped to avoid an overflow.
    """
    return 1.0 / (1.0 + np.exp(np.clip(x, -700.0, 700.0)))


def _bar_point(workForward: np.ndarray, workReverse: np.ndarray,
               tol: float = 1e-10, maxIterations: int = 500) -> float:
    """
    Solve the Bennett acceptance-ratio equation for the reduced free-energy difference.

    Parameters
    ----------
    workForward : numpy.ndarray
        Reduced forward work ``beta (U_B - U_A)`` of the samples from state A.
    workReverse : numpy.ndarray
        Reduced reverse work ``beta (U_A - U_B)`` of the samples from state B.
    tol : float, default=1e-10
        Convergence tolerance for the bracketed root.
    maxIterations : int, default=500
        Maximum number of bisection steps.

    Returns
    -------
    float
        The reduced free-energy difference ``beta (F_B - F_A)``. If only one side has samples, this
        is the estimate from their exponential average. The result is ``nan`` if neither side has
        samples, or if a work value is ``nan``.
    """
    n_f, n_r = len(workForward), len(workReverse)
    if n_f + n_r == 0 or np.isnan(workForward).any() or np.isnan(workReverse).any():
        return float("nan")
    if n_f == 0:
        # With only reverse work, use the Zwanzig equation from B: Delta F = ln <exp(-w_r)>.
        return _logmeanexp(-workReverse)
    if n_r == 0:
        # With only forward work, use the Zwanzig equation from A: Delta F = -ln <exp(-w_f)>.
        return -_logmeanexp(-workForward)

    m = math.log(n_f / n_r)

    def g(df: float) -> float:
        # Increases monotonically with df, from -n_r at -inf to +n_f at +inf.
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
    # Two adjacent windows normally differ by a few reduced units. If the root is at the edge of the
    # bracket, the true root lies outside [-1000, 1000], and the estimate is not reliable.
    if abs(mid) > 999.0:
        warnings.warn(
            "_bar_point: the BAR solution is at the edge of the search interval from -1000 to 1000 kT. The "
            "free-energy difference of a window is unexpectedly large, and the estimate may be unreliable.",
            RuntimeWarning,
            stacklevel=2,
        )
    return mid


def _logmeanexp(values: np.ndarray) -> float:
    """
    Return ``log(mean(exp(values)))`` for a 1-D array in a numerically stable way.

    Parameters
    ----------
    values : numpy.ndarray
        The reduced values.

    Returns
    -------
    float
        ``log(mean(exp(values)))``, or ``-inf`` for an empty array.
    """
    if len(values) == 0:
        return float("-inf")
    vmax = float(np.max(values))
    return vmax + math.log(float(np.mean(np.exp(values - vmax))))


def bar(workForward: Sequence[float], workReverse: Sequence[float], *,
        numBootstrap: int = 0, rng: Optional[np.random.Generator] = None) -> Tuple[float, float]:
    """
    Estimate the free-energy difference from reduced work in both directions with the Bennett
    acceptance ratio.

    Parameters
    ----------
    workForward : sequence of float
        Reduced forward work ``beta (U_B - U_A)`` of the samples from state A.
    workReverse : sequence of float
        Reduced reverse work ``beta (U_A - U_B)`` of the samples from state B.
    numBootstrap : int, default=0
        Number of bootstrap resamples for the uncertainty. With ``0`` the standard error is ``nan``.
    rng : numpy.random.Generator, optional
        Random number generator for the bootstrap. If it is not given, a default one is created.

    Returns
    -------
    delta_f : float
        Reduced free-energy difference ``beta (F_B - F_A)``, or ``nan`` if a work value is ``nan``.
    std : float
        Standard error of the bootstrap in reduced units. It is ``nan`` if ``numBootstrap == 0`` or
        if neither side has two samples. The samples are assumed to be independent.

    Warns
    -----
    RuntimeWarning
        If the two states hardly overlap. The samples then do not determine the free energy, and
        neither of the two values can be trusted.
    """
    w_f = np.asarray(workForward, dtype=float)
    w_r = np.asarray(workReverse, dtype=float)
    delta_f = _bar_point(w_f, w_r)
    if math.isnan(delta_f):
        return delta_f, float("nan")
    overlap = _workOverlap(w_f, w_r, delta_f)
    if overlap < _LOW_OVERLAP:
        # Without any overlap, every value between the two sets of work values solves the equation.
        # This is true for the samples and for each of their resamples.
        warnings.warn(
            f"The two states hardly overlap ({overlap:.2g}, on a scale from 0 to 1). The free energy between them "
            "is not reliable, and the standard error does not show this.",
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
    Return the overlap of two states, on the same scale as :func:`mbarOverlaps`.

    It is calculated from the reduced work between the two states and their free-energy difference.
    """
    potentials = np.array([np.concatenate([np.zeros(len(workForward)), workReverse]),
                           np.concatenate([workForward, np.zeros(len(workReverse))])])
    weights = mbarWeights(potentials, [len(workForward), len(workReverse)], np.array([0.0, deltaF]))
    return float(mbarOverlaps(weights)[0])


#: Number of samples that are processed at a time. The matrix for 24 windows of 100,000 samples
#: takes 460 MB, and a copy of it would take the same amount again.
_CHUNK = 1 << 14

#: If two states have a smaller share of their samples in common than this, the samples do not
#: determine the free energy between them, and the initial guess is kept.
_NOTHING_IN_COMMON = 1e-10


def _chunks(numSamples: int) -> Iterator[slice]:
    return (slice(start, start + _CHUNK) for start in range(0, numSamples, _CHUNK))


def _logOfSum(exponents: np.ndarray, axis: int) -> np.ndarray:
    """Return ``log(sum(exp(exponents)))`` along an axis, for exponents of any size."""
    top = exponents.max(axis=axis, keepdims=True)
    return np.log(np.exp(exponents - top).sum(axis=axis)) + top.squeeze(axis)


def mbar(u_kn: np.ndarray, N_k: Sequence[int], *, fGuess: Optional[np.ndarray] = None,
         tol: float = 1e-7, maxIterations: int = 1000) -> np.ndarray:
    """
    Calculate the dimensionless free energies of K states with the multistate Bennett acceptance
    ratio.

    The self-consistent MBAR equations (Shirts & Chodera, J. Chem. Phys. 129, 124105) are solved
    with Newton's method, using the samples of all states together. MBAR is the generalization of
    :func:`bar` to many states. For ``K == 2`` it gives exactly the same result.

    Parameters
    ----------
    u_kn : numpy.ndarray, shape (K, N)
        Reduced potential ``u_kn[k, n] = beta U_k(x_n)`` of each of the ``N`` pooled samples in each
        of the ``K`` states.
    N_k : sequence of int, length K
        Number of samples from each state, so that ``sum(N_k) == N``. The columns of ``u_kn`` must
        be in the same order. A state can have 0 samples. Its free energy then comes from the
        samples of the other states.
    fGuess : numpy.ndarray, optional
        Initial dimensionless free energies. If the samples of some states have nothing in common,
        the free energies between these states are returned as they were in the guess. Without a
        guess, the calculation starts from BAR between each state and the next one. This is close to
        the solution if the states form a ladder.
    tol : float, default=1e-7
        Convergence tolerance for the largest change of the free energies between two iterations.
    maxIterations : int, default=1000
        Maximum number of iterations. A ladder of states needs three or four of them, and about a
        hundred if the guess is far off.

    Returns
    -------
    numpy.ndarray, shape (K,)
        Dimensionless free energies ``f_k`` relative to the first state, so that ``f_0 = 0``.
    """
    u_kn, N_k = np.asarray(u_kn, dtype=float), np.asarray(N_k, dtype=float)
    sampled = N_k > 0.0
    own, counts = (u_kn, N_k) if sampled.all() else (u_kn[sampled], N_k[sampled])
    f_own = _alongTheStates(own, counts) if fGuess is None else np.array(fGuess, dtype=float)[sampled]
    # The MBAR equations give new free energies from old ones, and at the solution they give the
    # same values again. If they are applied again and again, they lead to the solution from any
    # starting point, but this takes hundreds of steps if neighboring states have little in common.
    # They are therefore applied only once, and Newton's method continues from there. This one
    # application is a first step from a poor guess, and it also shows whether the solution has been
    # reached.
    left, solved = maxIterations, False
    while left > 0 and not solved:
        step = f_own - _fromSamples(own, own, counts, f_own)
        f_own, left, solved = f_own - step, left - 1, float(np.ptp(step)) < tol
        if not solved and left > 0:
            change, used = _changeToSolution(mbarWeights(own, counts, f_own), counts, tol=tol, maxIterations=left)
            f_own, left = f_own + change, left - used
    if not solved:
        warnings.warn(
            f"mbar did not converge to tol={tol:g} within {maxIterations} iterations. The last iteration changed "
            f"the free energies by {np.ptp(step):g}, so the returned estimate may be unreliable.", RuntimeWarning, stacklevel=2)
    f = np.empty(len(u_kn))
    f[sampled] = f_own
    if not sampled.all():
        f[~sampled] = _fromSamples(u_kn[~sampled], own, counts, f_own)
    return f - f[0]


def _alongTheStates(u_kn: np.ndarray, N_k: np.ndarray) -> np.ndarray:
    """Return a starting point for :func:`mbar`, with the free energy from each state to the next
    one from BAR."""
    ends = np.cumsum(N_k).astype(int)
    samples = [slice(end - int(count), end) for end, count in zip(ends, N_k)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)          # if the states are not a ladder, this is only a poor starting point
        steps = [_bar_point(u_kn[k + 1, own] - u_kn[k, own], u_kn[k, following] - u_kn[k + 1, following])
                 for k, (own, following) in enumerate(zip(samples, samples[1:]))]
    return np.concatenate([[0.0], np.cumsum(steps)])


def _fromSamples(u_kn: np.ndarray, own: np.ndarray, N_k: np.ndarray, f: np.ndarray) -> np.ndarray:
    """Return the free energies of the states with the energies ``u_kn``.

    The samples come from states with the energies ``own`` and the free energies ``f``."""
    parts = []
    for chunk in _chunks(own.shape[1]):
        mixture = _logOfSum((np.log(N_k) + f)[:, None] - own[:, chunk], axis=0)
        parts.append(_logOfSum(-u_kn[:, chunk] - mixture, axis=1))
    return -_logOfSum(np.array(parts), axis=0)


def mbarWeights(u_kn: np.ndarray, N_k: Sequence[int], f: np.ndarray) -> np.ndarray:
    """
    Return the MBAR weights ``W[k, n]`` of the samples.

    ``W[k, n]`` is the normalized probability of the pooled sample ``n`` in state ``k``. The row of
    each state sums to 1 over all pooled samples. The overlap matrix and the effective sample size
    are both calculated from these weights.
    """
    u_kn, N_k, f = (np.asarray(array, dtype=float) for array in (u_kn, N_k, f))
    sampled, weights = N_k > 0.0, np.empty(u_kn.shape)
    for chunk in _chunks(u_kn.shape[1]):
        exponents = f[:, None] - u_kn[:, chunk]
        exponents -= exponents[sampled].max(axis=0)              # this cancels, and it keeps the exponentials in range
        np.exp(exponents, out=exponents)
        weights[:, chunk] = exponents / (N_k @ exponents)
    return weights


def _mixture(weights: np.ndarray, N_k: np.ndarray, change: np.ndarray,
             times: Optional[np.ndarray]) -> Tuple[float, np.ndarray, np.ndarray]:
    """
    Evaluate the MBAR equations at free energies that differ by ``change`` from those of
    ``weights``.

    The result has three parts:

    * the value of the function that has its minimum at the solution
    * the sum of the weights of each state, which is 1 at the solution
    * the sum of the products of the weights for every pair of states

    ``times`` is the number of times that each sample is counted. ``None`` means once.
    """
    top = change.max()                                           # a common change of all states cancels, and the rest stays in range
    factor = np.exp(change - top)
    lowest, sums, products = -float(N_k @ (change - top)), np.zeros(len(N_k)), np.zeros((len(N_k), len(N_k)))
    for chunk in _chunks(weights.shape[1]):
        own = weights[:, chunk] * factor[:, None]
        mixture = N_k @ own
        often = np.ones(len(mixture)) if times is None else times[chunk]
        with np.errstate(divide="ignore", invalid="ignore"):      # a step that goes too far gives no number, and it is not taken
            own /= mixture
            lowest += float(often @ np.log(mixture))
        sums += own @ often
        products += (own * often) @ own.T
    return lowest, sums, products


def _changeToSolution(weights: np.ndarray, N_k: np.ndarray, times: Optional[np.ndarray] = None, *,
                      tol: float = 1e-7, maxIterations: int = 200) -> Tuple[np.ndarray, int]:
    """
    Return the change from the free energies of ``weights`` to the solution of the MBAR equations,
    and the number of steps.

    With ``times`` each sample is counted the given number of times, so a resample of the bootstrap
    does not need a copy of the samples. The solution is the minimum of a convex function, and it is
    found with Newton's method. If the solution is too far away for these weights, the returned
    change is only a part of the way.
    """
    N_k = np.asarray(N_k, dtype=float)
    change = np.zeros(len(N_k))
    lowest, sums, products = _mixture(weights, N_k, change, times)
    for used in range(1, maxIterations + 1):
        if not sums.min() > 0.0:                                 # too far for these weights, an exponential is zero or not a number
            return change, used
        # The curvature is scaled so that its eigenvalues lie between 0 and 1. One of them is 0,
        # because a common shift of all free energies is not determined. There is another one for
        # every group of states that has no samples in common with the others.
        root = np.sqrt(N_k * sums)
        values, directions = np.linalg.eigh(np.eye(len(N_k)) - np.outer(N_k / root, N_k / root) * products)
        told = values > _NOTHING_IN_COMMON
        along = directions[:, told]
        step = -(along @ ((along.T @ (N_k * (sums - 1.0) / root)) / values[told])) / root
        size = float(np.ptp(step))
        if size < tol:
            break
        # Far from the minimum, the step can be too long. It is shortened until the function
        # decreases and no weight is lost. Close to the minimum, the function is flat to its last
        # digit, and the step is right.
        while True:
            there = _mixture(weights, N_k, change + step, times)
            if size < 1e-3 or (there[0] <= lowest + 1e-12 * abs(lowest) and there[1].min() > 0.0):
                break
            step, size = 0.25 * step, 0.25 * size
        change, (lowest, sums, products) = change + step, there
        if np.ptp(change) > 50.0:                                # after such a long way, mbar() first applies the equations again
            return change, used
    return change + step, used


def mbarOverlaps(weights: np.ndarray) -> np.ndarray:
    """
    Return the overlap of adjacent windows, as the cosine similarity of successive rows of weights.

    The values are in ``[0, 1]``. A value of ``1`` means that two neighboring states give identical
    weights to the same configurations, which is an excellent overlap. Values near ``0`` mean that
    their sampled ensembles have practically nothing in common. This is typical of a window that
    lags behind or shows hysteresis, and it biases the free energy.
    """
    out = []
    for k in range(weights.shape[0] - 1):
        a, b = weights[k], weights[k + 1]
        denom = math.sqrt(float(a @ a) * float(b @ b))
        out.append(float(a @ b) / denom if denom > 0.0 else 0.0)
    return np.asarray(out)


# If two neighboring windows overlap less than this, the samples do not determine the free energy
# between them.
_LOW_OVERLAP = 0.03

# If a window has fewer blocks of correlated frames than this, they do not determine the error of
# its estimate.
_BLOCKS = 4


def _integrated_autocorr_time(series: np.ndarray) -> float:
    """Return the integrated autocorrelation time, estimated from the initial positive sequence."""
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
    """Return the energy difference ``u_j(x) - u_k(x)`` to an adjacent window for the frames of
    window ``k``.

    The free energy depends on this difference and not on the total reduced potential. ``u_k(x)`` is
    the potential of the whole solvated box. Most of it comes from the bulk water, which cancels
    exactly in the difference, because the perturbation only changes the charges of a few solute
    atoms. The autocorrelation of the total potential would therefore describe the relaxation of the
    bulk solvent, which has no effect on the estimate. It would overestimate the correlation time of
    the estimator by an order of magnitude (about 1.7 ps instead of about 0.2 ps, measured for a
    capped cysteine in TIP3P).

    The last window has no ``k+1``, so the previous window is used for it. The two windows are
    adjacent in both cases.
    """
    j = k + 1 if k + 1 < n_states else k - 1
    return samples[k][:, j] - samples[k][:, k]


def _blockResample(numFrames: int, blockLength: int, rng: np.random.Generator) -> np.ndarray:
    """Return how often each frame of a window is in a resample that is drawn in blocks of
    successive frames."""
    if numFrames == 0 or blockLength >= numFrames:
        drawn = rng.integers(0, numFrames, size=numFrames) if numFrames else np.empty(0, dtype=int)
    else:
        starts = rng.integers(0, numFrames - blockLength + 1, size=math.ceil(numFrames / blockLength))
        drawn = (starts[:, None] + np.arange(blockLength)).ravel()[:numFrames]
    return np.bincount(drawn, minlength=numFrames).astype(float)


@dataclass
class MbarChargingResult:
    """The result of :func:`chargingFreeEnergyMBAR`, which is the free energy with diagnostics of
    its overlap and quality."""
    deltaG: float          # kJ/mol, G(deprotonated) - G(protonated)
    std: float              # kJ/mol, block-bootstrap standard error (includes the autocorrelation), nan if it is not known
    overlapMin: float      # smallest overlap of adjacent windows (0 to 1), a low value means hysteresis
    nEffMin: float        # smallest effective sample size of a window (Kish)
    framesPerWindow: int  # retained frames of each window in the MBAR energy matrix
    blockLength: int          # block length of the bootstrap (about twice the integrated autocorrelation time)
    barDeltaG: float      # sequential BAR on the same frames as a cross-check, kJ/mol
    stride: int = 1         # stride between the retained frames (``mbarStride``)
    reweightFraction: float = float("nan")   # fraction of the run time for evaluating the frames in all windows
    volumeMean: float = float("nan")     # mean box volume of the retained frames, nm^3 (documents the NPT sampling)
    volumeSD: float = float("nan")       # its standard deviation, nm^3 (about 0 with NVT or a pinned box)

"""
Free energies from sampled energies: Bennett's acceptance ratio between two states (:func:`bar`) and between many (:func:`mbar`), how
much neighboring states have in common, and the resampling in blocks that gives an error for correlated samples. NumPy alone.
"""
import math
import warnings
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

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


def _logsumexp_axis(a: np.ndarray, axis: int) -> np.ndarray:
    """Stable ``log(sum(exp(a)))`` along ``axis`` (an all -inf slice maps to -inf, not NaN)."""
    a_max = np.max(a, axis=axis, keepdims=True)
    a_max = np.where(np.isfinite(a_max), a_max, 0.0)
    out = np.log(np.sum(np.exp(a - a_max), axis=axis, keepdims=True)) + a_max
    return np.squeeze(out, axis=axis)


def mbar(u_kn: np.ndarray, N_k: Sequence[int], *, fGuess: Optional[np.ndarray] = None,
         tol: float = 1e-7, maxIterations: int = 10000) -> np.ndarray:
    """
    Multistate Bennett acceptance ratio: dimensionless free energies of K states.

    Solves the MBAR self-consistent equations (Shirts & Chodera, J. Chem. Phys. 129, 124105)
    by fixed-point iteration in log space, using all samples from all states jointly -- the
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
        Initial dimensionless free energies; a good guess (e.g. a bootstrap warm start from the
        full-data solution) sharply cuts the iteration count. Defaults to zeros.
    tol : float, default=1e-7
        Convergence tolerance on the maximum free-energy change between iterations.
    maxIterations : int, default=10000
        Iteration cap.

    Returns
    -------
    numpy.ndarray, shape (K,)
        Dimensionless free energies ``f_k`` with the gauge ``f_0 = 0``.
    """
    u_kn = np.asarray(u_kn, dtype=float)
    n_states = u_kn.shape[0]
    N_k = np.asarray(N_k, dtype=float)
    # A per-sample shift cancels exactly in the MBAR ratio; subtract it for numerical range.
    u_kn = u_kn - u_kn.min(axis=0, keepdims=True)
    log_N = _logCounts(N_k)
    f = np.zeros(n_states) if fGuess is None else np.array(fGuess, dtype=float)
    f = f - f[0]
    delta = float("inf")
    for _ in range(maxIterations):
        log_denom = _logsumexp_axis(log_N + f[:, None] - u_kn, axis=0)      # (N,)
        f_new = -_logsumexp_axis(-u_kn - log_denom[None, :], axis=1)        # (K,)
        f_new -= f_new[0]
        delta = float(np.max(np.abs(f_new - f)))
        if delta < tol:
            return f_new
        f = f_new
    warnings.warn(
        f"mbar did not converge to tol={tol:g} within {maxIterations} iterations "
        f"(last max free-energy change {delta:g}); the returned estimate and any bootstrap "
        f"resamples built on it may be unreliable.",
        RuntimeWarning,
        stacklevel=2,
    )
    return f


def _logCounts(N_k: np.ndarray) -> np.ndarray:
    """``log N_k`` as a column: ``-inf`` for a state without samples, which is no part of the mixture."""
    return np.log(N_k, where=N_k > 0.0, out=np.full(len(N_k), -np.inf))[:, None]


def mbarWeights(u_kn: np.ndarray, N_k: Sequence[int], f: np.ndarray) -> np.ndarray:
    """
    MBAR sample weights ``W[k, n]`` (each state's row sums to 1 over the pooled samples).

    ``W[k, n]`` is the normalized probability that pooled sample ``n`` carries in state ``k``;
    it underlies both the overlap matrix and the effective sample size.
    """
    u_kn = np.asarray(u_kn, dtype=float)
    u_kn = u_kn - u_kn.min(axis=0, keepdims=True)
    log_N = _logCounts(np.asarray(N_k, dtype=float))
    log_denom = _logsumexp_axis(log_N + f[:, None] - u_kn, axis=0)          # (N,)
    return np.exp(f[:, None] - u_kn - log_denom[None, :])                   # (K, N)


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


def _block_resample(rows: np.ndarray, blockLength: int, rng: np.random.Generator) -> np.ndarray:
    """Moving-block bootstrap of a time-ordered sample array (rows are frames)."""
    m = len(rows)
    if m == 0 or blockLength >= m:
        idx = rng.integers(0, m, size=m) if m else np.empty(0, dtype=int)
        return rows[idx]
    n_blocks = int(math.ceil(m / blockLength))
    starts = rng.integers(0, m - blockLength + 1, size=n_blocks)
    idx = np.concatenate([np.arange(s, s + blockLength) for s in starts])[:m]
    return rows[idx]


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

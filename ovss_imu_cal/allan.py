"""Overlapping Allan deviation for IMU noise characterization.

For a time series x[n] sampled at rate f_s, the overlapping Allan variance at
averaging time tau = m / f_s (m samples per cluster) is

    sigma_A^2(tau) = (1 / (2 * (N - 2m))) * sum_{i=0}^{N-2m-1}
                         ( mean(x[i+m:i+2m]) - mean(x[i:i+m]) )^2

This is the overlapping estimator (every window used, not just contiguous
disjoint ones), giving tighter confidence intervals for the same N.

For an IMU rate signal (gyro or accel), the Allan deviation σ_A(τ) plotted
log-log over τ has characteristic slopes:

    slope -1/2 (short τ):  white noise       σ_A = N / sqrt(τ)
    slope   0 (mid τ):     bias instability  σ_A = B * sqrt(2 ln2 / π)
    slope +1/2 (long τ):   random walk       σ_A = K * sqrt(τ / 3)

N and K are what the estimators want. K is the +1/2 line read at τ = 3 s, not
the curve itself at 3 s: there the curve is still white noise, and reading it
returns a multiple of N whatever K is. So the three terms are fitted together.

OpenVINS / Kalibr want the continuous-time noise densities:

    sigma_w     [rad/s/√Hz]     gyro noise density
    sigma_wb    [rad/s^2/√Hz]   gyro bias random walk
    sigma_a     [m/s^2/√Hz]     accel noise density
    sigma_ab    [m/s^3/√Hz]     accel bias random walk

See Allan, "Statistics of Atomic Frequency Standards", Proc. IEEE 1966, and
IEEE Std 952-1997 for the IMU convention.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Tuple

import numpy as np


def overlapping_allan_deviation(x: np.ndarray, fs: float) -> Tuple[np.ndarray, np.ndarray]:
    """Compute overlapping Allan deviation.

    Parameters
    ----------
    x  : 1-D array of samples (gyro rate [rad/s] or accel [m/s^2])
    fs : sample rate [Hz]

    Returns
    -------
    (tau, sigma) : log-spaced averaging times [s] and Allan deviation at each.
    """
    x = np.asarray(x, dtype=np.float64).ravel()
    n = x.size
    if n < 32:
        raise ValueError(f"not enough samples: {n}")

    # m = cluster size in samples. Log-spaced from 1 to n//3 (standard upper
    # bound for stable estimator).
    m_max = max(2, n // 3)
    log_count = int(np.floor(np.log2(m_max))) + 1
    m = np.unique(np.round(np.logspace(0, np.log10(m_max), log_count * 3)).astype(np.int64))
    m = m[m >= 1]

    # Phase (integrated) sequence: theta[k] = sum_{i<k} x[i] / fs. The classic
    # identity turns the double-mean difference into a single array lookup:
    #     avg(x[a:a+m]) = (theta[a+m] - theta[a]) / m.
    theta = np.concatenate(([0.0], np.cumsum(x))) / fs
    taus = m / fs
    sigmas = np.empty_like(taus)

    for i, mi in enumerate(m):
        two_m = 2 * mi
        if two_m >= n:
            sigmas[i] = np.nan
            continue
        # Order-2 phase differences over overlapping clusters of size m.
        d = theta[two_m:] - 2.0 * theta[mi : n + 1 - mi] + theta[: n + 1 - two_m]
        sigmas[i] = np.sqrt(np.mean(d * d) / (2.0 * taus[i] * taus[i]))

    # Drop invalid (too few clusters) entries
    good = np.isfinite(sigmas)
    return taus[good], sigmas[good]


# Allan variance at averaging time tau is a sum of terms linear in N^2, B^2, K^2.
_BIAS_FLOOR = 2.0 * np.log(2.0) / np.pi
# Shortest tau fitted: below it the IMU's own low-pass filter bends the curve.
_MIN_TAU = 0.1
# Longest tau fitted, as a fraction of the capture: beyond it there are too few
# independent clusters for the point to mean anything.
_MAX_TAU_FRACTION = 1.0 / 9.0


@dataclass
class ImuNoiseEstimate:
    """White noise, bias floor and random walk fitted to one Allan curve."""

    noise_density: float  # N
    random_walk: float  # K; an upper bound when random_walk_resolved is False
    random_walk_resolved: bool  # the curve visibly turns up within the capture
    bias_instability: float  # B
    tau: np.ndarray
    sigma: np.ndarray

    def to_kalibr_dict(self, axis_label: str = "") -> dict:
        return {
            f"noise_density{axis_label}": float(self.noise_density),
            f"random_walk{axis_label}": float(self.random_walk),
        }


# Old name, kept for callers.
ImuNoiseFit = ImuNoiseEstimate


def _nonnegative_fit(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Least squares with every coefficient >= 0 (a has three columns, so try all supports)."""
    best, best_cost = np.zeros(a.shape[1]), float(b @ b)
    for size in range(1, a.shape[1] + 1):
        for support in combinations(range(a.shape[1]), size):
            columns = list(support)
            x, *_ = np.linalg.lstsq(a[:, columns], b, rcond=None)
            if np.any(x < 0):
                continue
            residual = a[:, columns] @ x - b
            cost = float(residual @ residual)
            if cost < best_cost:
                best_cost = cost
                best = np.zeros(a.shape[1])
                best[columns] = x
    return best


def estimate_noise_density(tau: np.ndarray, sigma: np.ndarray, duration: float | None = None) -> ImuNoiseEstimate:
    """Fit sigma_A^2(tau) = N^2/tau + B^2 (2 ln2/pi) + K^2 tau/3.

    ``duration`` is the capture length [s]; by default it is taken from the
    curve, which overlapping_allan_deviation computes up to a third of it.

    When the random walk never dominates the curve, the capture was too short to
    measure it. ``random_walk`` is then the largest K the curve allows, and
    ``random_walk_resolved`` is False.
    """
    tau = np.asarray(tau, dtype=np.float64)
    sigma = np.asarray(sigma, dtype=np.float64)
    if duration is None:
        duration = 3.0 * float(tau[-1])
    keep = (tau >= _MIN_TAU) & (tau <= duration * _MAX_TAU_FRACTION) & (sigma > 0)
    if np.count_nonzero(keep) < 6 or tau[keep][-1] < 1.0:
        raise ValueError(f"capture too short to fit: {duration:.1f} s")
    t, variance = tau[keep], sigma[keep] ** 2

    terms = np.column_stack([1.0 / t, np.full_like(t, _BIAS_FLOOR), t / 3.0])
    # A point's relative scatter goes as 1/sqrt(clusters). Weight by the fitted
    # curve rather than the data: weighting by the data favours points that
    # happen to come out low.
    clusters = np.sqrt(duration / t)
    expected = variance
    for _ in range(8):
        weight = clusters / expected
        a = terms * weight[:, None]
        scale = np.linalg.norm(a, axis=0)
        coefficients = _nonnegative_fit(a / scale, variance * weight) / scale
        expected = np.maximum(terms @ coefficients, 1e-12 * variance.max())

    white, floor, walk = coefficients
    # Resolved means the walk already dominates at half the longest tau. At the
    # last point alone, scatter in a short capture passes for an upturn.
    half = 0.5 * t[-1]
    walk_share = walk * half / 3.0 / (white / half + floor * _BIAS_FLOOR + walk * half / 3.0)
    resolved = bool(walk_share > 0.5)
    # The random walk alone can never exceed the whole curve (plus its scatter).
    bound = float(np.sqrt(np.min(3.0 * variance / t * (1.0 + 3.0 / clusters))))
    return ImuNoiseEstimate(
        noise_density=float(np.sqrt(white)),
        random_walk=float(np.sqrt(walk)) if resolved else bound,
        random_walk_resolved=resolved,
        bias_instability=float(np.sqrt(floor)),
        tau=tau,
        sigma=sigma,
    )


# Old name, kept for callers.
fit_noise_density = estimate_noise_density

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
    slope +1   (long τ):   rate ramp         σ_A = R * τ / sqrt(2)

N and K are what the estimators want. K is the +1/2 line read at τ = 3 s, not
the curve itself at 3 s: there the curve is still white noise, and reading it
returns a multiple of N whatever K is. So the terms are fitted together. The ramp
is slow drift, mostly temperature. No filter setting takes it, but it has to be in
the fit: without it, warm-up drift is reported as a random walk.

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
from typing import Sequence, Tuple

import numpy as np


def pooled_allan_deviation(segments: Sequence[np.ndarray], fs: float) -> Tuple[np.ndarray, np.ndarray]:
    """Overlapping Allan deviation of one axis recorded in several pieces.

    Each piece is differenced on its own, so neither the time between pieces nor
    a change of pose there enters the curve. Averaging times run up to a third of
    the longest piece. Equal to overlapping_allan_deviation for a single piece.
    """
    segments = [np.asarray(x, dtype=np.float64).ravel() for x in segments]
    n = max((x.size for x in segments), default=0)
    if n < 32:
        raise ValueError(f"not enough samples: {n}")
    m = _cluster_sizes(n)
    total, count = np.zeros(m.size), np.zeros(m.size)
    for x in segments:
        # Allan variance ignores a constant; removing it keeps the sums small.
        theta = np.concatenate(([0.0], np.cumsum(x - x.mean()))) / fs
        for i, mi in enumerate(m):
            if 2 * mi >= x.size:
                break
            d = theta[2 * mi :] - 2.0 * theta[mi : x.size + 1 - mi] + theta[: x.size + 1 - 2 * mi]
            total[i] += float(d @ d)
            count[i] += d.size
    taus = m / fs
    return taus, np.sqrt(total / count / (2.0 * taus * taus))


def _cluster_sizes(n: int) -> np.ndarray:
    """Log-spaced cluster sizes from 1 to n//3, the usual limit for a stable estimate."""
    m_max = max(2, n // 3)
    log_count = int(np.floor(np.log2(m_max))) + 1
    return np.unique(np.round(np.logspace(0, np.log10(m_max), log_count * 3)).astype(np.int64))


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
    return pooled_allan_deviation([x], fs)


# Allan variance at averaging time tau is a sum of terms linear in N^2, B^2, K^2, R^2.
_BIAS_FLOOR = 2.0 * np.log(2.0) / np.pi
# Shortest tau fitted: below it the IMU's own low-pass filter bends the curve.
_MIN_TAU = 0.1
# Longest tau fitted, as a fraction of the capture: beyond it there are too few
# independent clusters for the point to mean anything.
_MAX_TAU_FRACTION = 1.0 / 9.0


@dataclass
class ImuNoiseEstimate:
    """White noise, bias floor, random walk and drift fitted to one Allan curve."""

    noise_density: float  # N
    random_walk: float  # K; an upper bound when random_walk_resolved is False
    random_walk_resolved: bool  # the curve visibly turns up within the capture
    bias_instability: float  # B
    tau: np.ndarray
    sigma: np.ndarray
    rate_ramp: float = 0.0  # R, slow drift [unit/s]
    misfit: float = 0.0  # largest |ln(curve / fit)| over the fitted range
    misfit_tau: float = 0.0  # where that is [s]

    def model(self, tau: np.ndarray) -> np.ndarray:
        """The fitted curve. An unresolved walk is a bound, not part of it."""
        walk = self.random_walk if self.random_walk_resolved else 0.0
        return np.sqrt(
            self.noise_density**2 / tau
            + self.bias_instability**2 * _BIAS_FLOOR
            + walk**2 * tau / 3.0
            + self.rate_ramp**2 * tau**2 / 2.0
        )

    def to_kalibr_dict(self, axis_label: str = "") -> dict:
        return {
            f"noise_density{axis_label}": float(self.noise_density),
            f"random_walk{axis_label}": float(self.random_walk),
        }


# Old name, kept for callers.
ImuNoiseFit = ImuNoiseEstimate


def _nonnegative_fit(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Least squares with every coefficient >= 0 (a has few columns, so try all supports)."""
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


def _low_scatter(clusters: np.ndarray) -> np.ndarray:
    """How low, as a fraction of the truth, an Allan variance from this many clusters can fall.

    The 1 % point of chi-square over its degrees of freedom (Wilson-Hilferty).
    """
    spread = 2.0 / (9.0 * np.maximum(clusters - 1.0, 1.0))
    return np.maximum(1.0 - spread - 2.326 * np.sqrt(spread), 0.05) ** 3


def estimate_noise_density(tau: np.ndarray, sigma: np.ndarray, duration: float | None = None) -> ImuNoiseEstimate:
    """Fit sigma_A^2(tau) = N^2/tau + B^2 (2 ln2/pi) + K^2 tau/3 + R^2 tau^2/2.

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

    terms = np.column_stack([1.0 / t, np.full_like(t, _BIAS_FLOOR), t / 3.0, t * t / 2.0])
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

    white, floor, walk, ramp = coefficients
    # Resolved means the walk is more than half of the curve somewhere, no later
    # than half the longest tau. At the last point alone, scatter in a short capture
    # passes for an upturn; past the walk, drift may take over again.
    early = t <= 0.5 * t[-1]
    resolved = bool(np.any((walk * t / 3.0 > 0.5 * expected)[early]))
    # The random walk alone can never exceed the whole curve.
    bound = float(np.sqrt(np.min(3.0 * variance / t / _low_scatter(duration / t))))
    log_error = np.abs(0.5 * np.log(variance / expected))
    # Beyond this the point's own scatter explains a miss.
    log_error[clusters < 10.0] = 0.0
    worst = int(np.argmax(log_error))
    return ImuNoiseEstimate(
        noise_density=float(np.sqrt(white)),
        random_walk=float(np.sqrt(walk)) if resolved else bound,
        random_walk_resolved=resolved,
        bias_instability=float(np.sqrt(floor)),
        tau=tau,
        sigma=sigma,
        rate_ramp=float(np.sqrt(ramp)),
        misfit=float(log_error[worst]),
        misfit_tau=float(t[worst]),
    )


# Old name, kept for callers.
fit_noise_density = estimate_noise_density

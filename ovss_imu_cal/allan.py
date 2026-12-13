"""Overlapping Allan deviation for IMU noise characterization.

For a time series x[n] sampled at rate f_s, the overlapping Allan variance at
averaging time tau = m / f_s (m samples per cluster) is

    sigma_A^2(tau) = (1 / (2 * (N - 2m))) * sum_{i=0}^{N-2m-1}
                         ( mean(x[i+m:i+2m]) - mean(x[i:i+m]) )^2

This is the overlapping estimator (every window used, not just contiguous
disjoint ones), giving tighter confidence intervals for the same N.

For an IMU rate signal (gyro or accel), the Allan deviation σ_A(τ) plotted
log-log over τ has characteristic slopes:

    slope -1/2 (short τ):  white noise → noise density N = σ_A(τ=1 s)
    slope   0 (mid τ):     bias instability (K)
    slope +1/2 (long τ):   random walk    → K_RW = σ_A(τ=3 s) * sqrt(3) / sqrt(3600)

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


@dataclass
class ImuNoiseEstimate:
    """Single-point noise-density + random-walk estimates read off an Allan curve.

    These are NOT fits — each value is a single σ_A sample looked up on the
    computed τ grid. For a capture long enough to show a clean −½-slope
    white-noise decade and a flat bias-instability floor, a proper log-log
    linear regression would give tighter numbers; this estimator is a quick
    shortcut matching the Kalibr convention.
    """
    noise_density: float  # σ_A at τ = 1 s (approx white-noise asymptote)
    random_walk: float    # σ_A(τ=3 s) * sqrt(3) / sqrt(3600) — Kalibr convention
    tau: np.ndarray
    sigma: np.ndarray

    def to_kalibr_dict(self, axis_label: str = "") -> dict:
        return {
            f"noise_density{axis_label}": float(self.noise_density),
            f"random_walk{axis_label}": float(self.random_walk),
        }


# Legacy alias — old name implied a regression that this function never performed.
ImuNoiseFit = ImuNoiseEstimate


def estimate_noise_density(tau: np.ndarray, sigma: np.ndarray) -> ImuNoiseEstimate:
    """Read σ_A at τ=1 s (white-noise density) and τ=3 s (random-walk proxy).

    Log-linear interpolation so the sample tau grid doesn't need to hit 1 / 3
    exactly. Values outside [tau[0], tau[-1]] silently clamp via numpy.interp;
    treat results as unreliable if your capture doesn't cover both targets.
    """
    log_tau = np.log(tau)
    log_sigma = np.log(sigma)
    def _interp(target_tau: float) -> float:
        return float(np.exp(np.interp(np.log(target_tau), log_tau, log_sigma)))

    n_density = _interp(1.0)
    sigma_3 = _interp(3.0)
    rw = sigma_3 * np.sqrt(3.0) / np.sqrt(3600.0)
    return ImuNoiseEstimate(noise_density=n_density, random_walk=rw, tau=tau, sigma=sigma)


# Legacy alias — this function never performed a regression, name was misleading.
fit_noise_density = estimate_noise_density

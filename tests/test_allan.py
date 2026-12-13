"""Validate the Allan-deviation implementation against known-theory signals.

White noise (rate) should give σ_A(τ) ∝ τ^(-1/2). On a log-log plot the slope
is -0.5 regardless of the white-noise amplitude. The intercept at τ=1 recovers
the noise density. We check both.
"""
from __future__ import annotations

import io

import numpy as np

from ovss_imu_cal.allan import fit_noise_density, overlapping_allan_deviation
from ovss_imu_cal.reader import read_imu_samples


def test_white_noise_slope_and_density() -> None:
    rng = np.random.default_rng(1)
    fs = 200.0
    n = 200_000  # 1000 s at 200 Hz
    noise_density = 0.01  # σ in whatever unit; what we should recover
    sigma_per_sample = noise_density * np.sqrt(fs)
    x = rng.standard_normal(n) * sigma_per_sample

    tau, sigma = overlapping_allan_deviation(x, fs)

    # Fit log-log slope on the first decade of τ (the white-noise region).
    mask = tau <= 5.0
    slope, _ = np.polyfit(np.log(tau[mask]), np.log(sigma[mask]), 1)
    assert -0.55 < slope < -0.45, f"expected -1/2 slope on white noise, got {slope:.3f}"

    fit = fit_noise_density(tau, sigma)
    # Noise density at τ=1 s should match the input within ~10% for n=200k.
    assert abs(fit.noise_density - noise_density) / noise_density < 0.1, (
        f"expected N ≈ {noise_density}, got {fit.noise_density}"
    )


def test_reader_rejects_bad_magic() -> None:
    import pytest

    with pytest.raises(ValueError, match="not an OVSS stream"):
        list(read_imu_samples(io.BytesIO(b"XXXX\x01\x00\x00\x00")))


def test_reader_extracts_imu_records() -> None:
    import struct

    # Build a minimal OVSS v1 stream: header + 3 IMU records + end.
    buf = io.BytesIO()
    buf.write(b"OVSS")
    buf.write(struct.pack("<I", 1))
    for i in range(3):
        buf.write(b"I")
        buf.write(struct.pack("<8d", float(i) * 0.005, 0.1, 0.2, 0.3, 0.0, 0.0, 9.81, float("nan")))
    buf.write(b"E")
    buf.seek(0)

    samples = list(read_imu_samples(buf))
    assert len(samples) == 3
    assert samples[0].t == 0.0
    assert samples[2].t == 0.010
    assert samples[0].wx == 0.1
    assert samples[0].az == 9.81

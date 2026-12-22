"""Validate the Allan-deviation implementation against known-theory signals.

White noise (rate) should give σ_A(τ) ∝ τ^(-1/2). On a log-log plot the slope
is -0.5 regardless of the white-noise amplitude. The intercept at τ=1 recovers
the noise density. We check both.
"""
from __future__ import annotations

import io

import numpy as np
import pytest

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


def imu_axis(seed: int, density: float, walk: float, seconds: float, fs: float = 200.0) -> np.ndarray:
    """White noise of a known density plus a bias that random-walks at a known rate."""
    rng = np.random.default_rng(seed)
    n = int(seconds * fs)
    bias = np.cumsum(rng.standard_normal(n)) * walk / np.sqrt(fs)
    return rng.standard_normal(n) * density * np.sqrt(fs) + bias


@pytest.mark.parametrize("walk", [1e-5, 4e-5])
def test_random_walk_is_recovered(walk: float) -> None:
    # Two walks, one white noise: the answer has to follow the walk, not the noise.
    fits = []
    for seed in range(4):
        x = imu_axis(seed, 2e-4, walk, 7200.0)
        fits.append(fit_noise_density(*overlapping_allan_deviation(x, 200.0), duration=7200.0))
    assert all(f.random_walk_resolved for f in fits)
    assert np.median([f.random_walk for f in fits]) == pytest.approx(walk, rel=0.25)
    assert np.median([f.noise_density for f in fits]) == pytest.approx(2e-4, rel=0.05)


def test_unseen_random_walk_is_reported_as_a_bound() -> None:
    # 5 minutes cannot show a 1e-5 walk under 2e-4 of white noise.
    x = imu_axis(3, 2e-4, 1e-5, 300.0)
    fit = fit_noise_density(*overlapping_allan_deviation(x, 200.0), duration=300.0)
    assert not fit.random_walk_resolved
    assert fit.random_walk > 1e-5


def test_exact_curve() -> None:
    tau = np.logspace(-2, 3, 60)
    n, b, k = 2e-3, 1e-4, 4e-5
    sigma = np.sqrt(n**2 / tau + b**2 * 2 * np.log(2) / np.pi + k**2 * tau / 3)
    fit = fit_noise_density(tau, sigma, duration=9000.0)
    assert fit.noise_density == pytest.approx(n, rel=1e-6)
    assert fit.bias_instability == pytest.approx(b, rel=1e-3)
    assert fit.random_walk == pytest.approx(k, rel=1e-6)


def test_cli_marks_a_bound(tmp_path) -> None:
    import struct

    from ovss_imu_cal.cli import main

    axes = np.column_stack([imu_axis(i, 2e-4 if i < 3 else 2e-3, 1e-6, 120.0) for i in range(6)])
    capture, out = tmp_path / "still.ovss", tmp_path / "imu.yaml"
    with capture.open("wb") as fp:
        fp.write(b"OVSS" + struct.pack("<I", 1))
        for i, row in enumerate(axes):
            fp.write(b"I" + struct.pack("<8d", i / 200.0, *row, float("nan")))
        fp.write(b"E")
    assert main([str(capture), "--output", str(out)]) == 0
    walks = [line for line in out.read_text().splitlines() if "random_walk" in line]
    assert len(walks) == 2 and all("UPPER BOUND" in line for line in walks)


def test_reader_rejects_bad_magic() -> None:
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

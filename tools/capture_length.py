"""How long to record a D455, and what a cold start does: simulated captures.

    python tools/capture_length.py [--runs 32]

Each run simulates one gyro and two accelerometer axes with the noise terms fitted
to RPNG's real D455 (tests/data/d455_rpng_allan.csv): white noise, flicker and
random walk. A cold start adds biases that settle by COLD with a 12 minute time
constant. That model and its size are assumptions, not measurements of a D455.
Prints how often the random walk is measured, and the median value or upper bound.
"""
from __future__ import annotations

import argparse
from multiprocessing import Pool

import numpy as np

from ovss_imu_cal.allan import estimate_noise_density, pooled_allan_deviation
from ovss_imu_cal.still import still_pieces

FS = 20.0  # enough for averaging times from 0.1 s, and quick
# noise density, bias instability, random walk
AXES = {
    "accel y": (8.33e-4, 5.79e-4, 7.5e-5),
    "accel z": (9.1e-4, 2.86e-4, 5e-6),
    "gyro x": (9.3e-5, 1.16e-5, 3e-7),
}
COLD = {"accel y": 0.05, "accel z": 0.05, "gyro x": 1.3e-3}  # m/s^2, m/s^2, rad/s
SETTLE_MIN = 12.0
COLUMN = {"gyro x": 1, "accel y": 5, "accel z": 6}


def imu_noise(rng: np.random.Generator, noise, seconds: float) -> np.ndarray:
    density, flicker, walk = noise
    n = int(seconds * FS)
    long = 4 * n  # so that the flicker does not wrap around within the capture
    f = np.fft.rfftfreq(long, 1 / FS)
    f[0] = np.inf
    amplitude = np.sqrt(flicker**2 / (2 * np.pi * f) * FS * long / 2)
    x = np.fft.irfft(amplitude * (rng.standard_normal(f.size) + 1j * rng.standard_normal(f.size)), long)[:n]
    x += rng.standard_normal(n) * density * np.sqrt(FS)
    return x + np.cumsum(rng.standard_normal(n)) * walk / np.sqrt(FS)


def capture(seed: int, hours: float, cold: bool) -> np.ndarray:
    """Rows of t, w, a. Axes that are not simulated only carry white noise."""
    rng = np.random.default_rng([seed, int(hours * 60)])
    n = int(hours * 3600 * FS)
    t = np.arange(n) / FS
    rows = np.column_stack([t, rng.standard_normal((n, 3)) * 4e-4, rng.standard_normal((n, 3)) * 4e-3])
    for axis, noise in AXES.items():
        rows[:, COLUMN[axis]] = imu_noise(rng, noise, hours * 3600)
        if cold:
            rows[:, COLUMN[axis]] += COLD[axis] * (1 - np.exp(-t / 60 / SETTLE_MIN))
    return rows


def one(job):
    still = still_pieces(capture(*job))
    result = [still.warmup / 60]
    for axis in AXES:
        curve = pooled_allan_deviation([p[:, COLUMN[axis] - 1] for p in still.pieces], still.fs)
        fit = estimate_noise_density(*curve, still.longest)
        result += [fit.random_walk_resolved, fit.random_walk]
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=int, default=32)
    runs = ap.parse_args().runs
    print("true walk: " + ", ".join(f"{axis} {noise[2]:.1e}" for axis, noise in AXES.items()))
    with Pool() as pool:
        for cold in (False, True):
            for hours in (0.5, 1, 3, 8):
                r = np.array(pool.map(one, [(seed, hours, cold) for seed in range(runs)]), float)
                axes = "  ".join(
                    f"{axis}: {100 * r[:, 1 + 2 * i].mean():3.0f}% {np.median(r[:, 2 + 2 * i]):.1e}" for i, axis in enumerate(AXES)
                )
                print(f"{'cold' if cold else 'warm'} {hours:>4} h  left out {np.median(r[:, 0]):3.0f} min  {axes}", flush=True)


if __name__ == "__main__":
    main()

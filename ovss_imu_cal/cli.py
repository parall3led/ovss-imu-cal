"""CLI: compute IMU noise densities from an OVSS v1 capture.

    ovss-imu-cal input.ovss [--output cal.yaml] [--plot plot.png]

Reads every 'I' record, estimates the sample rate from inter-arrival times,
computes the overlapping Allan deviation for each of 6 channels (3 gyro + 3
accel), fits noise density + random walk, and emits a Kalibr-shaped YAML
block that can be pasted into `kalibr_imu_chain.yaml`.

Expects a stationary IMU capture (camera on a tripod, no vibration). 30 min
is the usual minimum. The random walk only shows at long averaging times, so
2-3 hours is what it usually takes to measure it; a shorter capture gets an
upper bound, marked as one.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List

import numpy as np

from .allan import fit_noise_density, overlapping_allan_deviation
from .reader import ImuSample, read_imu_samples


def _collect(path: Path) -> List[ImuSample]:
    with path.open("rb") as fp:
        return list(read_imu_samples(fp))


def _estimate_rate(times: np.ndarray) -> float:
    dt = np.diff(times)
    # Trim 1% tails to reject stream hiccups / dropped batches.
    lo, hi = np.quantile(dt, [0.01, 0.99])
    dt = dt[(dt >= lo) & (dt <= hi)]
    return 1.0 / float(np.median(dt))


def _axis_fit(data: np.ndarray, fs: float):
    tau, sigma = overlapping_allan_deviation(data, fs)
    return fit_noise_density(tau, sigma, len(data) / fs)


def _emit_yaml(gyro_fits, accel_fits) -> str:
    gx, gy, gz = gyro_fits
    ax, ay, az = accel_fits
    # Kalibr convention: scalar density per IMU, taken as the max across axes
    # (the conservative worst-case estimate).
    gyro_nd = max(gx.noise_density, gy.noise_density, gz.noise_density)
    gyro_rw = max(gx.random_walk, gy.random_walk, gz.random_walk)
    accel_nd = max(ax.noise_density, ay.noise_density, az.noise_density)
    accel_rw = max(ax.random_walk, ay.random_walk, az.random_walk)
    bound = "  UPPER BOUND, capture too short to measure it"
    gyro_note = "" if all(f.random_walk_resolved for f in gyro_fits) else bound
    accel_note = "" if all(f.random_walk_resolved for f in accel_fits) else bound
    lines = [
        "# IMU noise densities identified from an Allan-deviation fit on a stationary capture.",
        "# These replace Kalibr's generic BMI085 defaults with values for THIS unit.",
        "",
        f"accelerometer_noise_density: {accel_nd:.6e}  # [m/s^2/sqrt(Hz)]",
        f"accelerometer_random_walk:   {accel_rw:.6e}  # [m/s^3/sqrt(Hz)]{accel_note}",
        f"gyroscope_noise_density:     {gyro_nd:.6e}  # [rad/s/sqrt(Hz)]",
        f"gyroscope_random_walk:       {gyro_rw:.6e}  # [rad/s^2/sqrt(Hz)]{gyro_note}",
    ]
    return "\n".join(lines) + "\n"


def _write_plot(path: Path, gyro_fits, accel_fits, gyro_rate: float, accel_rate: float) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print(f"matplotlib not installed; skipping plot at {path}", file=sys.stderr)
        return

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4))
    labels = ("x", "y", "z")
    colors = ("tab:red", "tab:green", "tab:blue")

    for fit, lbl, c in zip(gyro_fits, labels, colors):
        a1.loglog(fit.tau, fit.sigma, color=c, label=f"ω{lbl}")
    a1.set_title(f"Gyro Allan deviation ({gyro_rate:.1f} Hz)")
    a1.set_xlabel("τ [s]")
    a1.set_ylabel("σ_A [rad/s]")
    a1.grid(True, which="both", ls=":", alpha=0.5)
    a1.legend()

    for fit, lbl, c in zip(accel_fits, labels, colors):
        a2.loglog(fit.tau, fit.sigma, color=c, label=f"a{lbl}")
    a2.set_title(f"Accel Allan deviation ({accel_rate:.1f} Hz)")
    a2.set_xlabel("τ [s]")
    a2.set_ylabel("σ_A [m/s²]")
    a2.grid(True, which="both", ls=":", alpha=0.5)
    a2.legend()

    fig.tight_layout()
    fig.savefig(path, dpi=140)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Allan-deviation IMU noise identification from an OVSS v1 capture.")
    ap.add_argument("input", type=Path, help="OVSS v1 capture (stationary IMU).")
    ap.add_argument("--output", type=Path, default=None, help="Write Kalibr-format YAML block here.")
    ap.add_argument("--plot", type=Path, default=None, help="Write a log-log Allan-deviation plot here.")
    ap.add_argument("--min-seconds", type=float, default=60.0, help="Minimum capture duration to accept.")
    args = ap.parse_args(argv)

    samples = _collect(args.input)
    if not samples:
        print(f"no IMU records in {args.input}", file=sys.stderr)
        return 2

    arr = np.array(
        [(s.t, s.wx, s.wy, s.wz, s.ax, s.ay, s.az) for s in samples], dtype=np.float64
    )
    t = arr[:, 0]
    duration = float(t[-1] - t[0])
    if duration < args.min_seconds:
        print(f"capture is {duration:.1f}s — need ≥ {args.min_seconds:.1f}s for a usable fit", file=sys.stderr)
        return 3

    fs = _estimate_rate(t)
    print(f"{len(samples)} samples, {duration:.1f}s, estimated rate {fs:.2f} Hz", file=sys.stderr)

    gyro_fits = [_axis_fit(arr[:, 1 + i], fs) for i in range(3)]
    accel_fits = [_axis_fit(arr[:, 4 + i], fs) for i in range(3)]

    for name, fits in (("gyro", gyro_fits), ("accel", accel_fits)):
        short = [axis for axis, fit in zip("xyz", fits) if not fit.random_walk_resolved]
        if short:
            print(
                f"{name} random walk not visible on {', '.join(short)}: reporting an upper bound; record for longer",
                file=sys.stderr,
            )

    yaml = _emit_yaml(gyro_fits, accel_fits)
    if args.output:
        args.output.write_text(yaml)
        print(f"wrote {args.output}", file=sys.stderr)
    else:
        sys.stdout.write(yaml)

    if args.plot:
        _write_plot(args.plot, gyro_fits, accel_fits, fs, fs)
        print(f"wrote {args.plot}", file=sys.stderr)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

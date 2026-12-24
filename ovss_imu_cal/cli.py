"""CLI: compute IMU noise densities from an OVSS v1 capture.

    ovss-imu-cal input.ovss [--for filter] [--reference d455] [--output cal.yaml]

Reads every 'I' record, leaves out gaps and disturbances, computes the
overlapping Allan deviation for each of 6 channels (3 gyro + 3 accel), fits noise
density + random walk, and emits the four Kalibr noise values, alone or written
into an existing `kalibr_imu_chain.yaml` (--chain).

Expects a stationary IMU capture (camera on something solid, untouched). Record
3 hours: half an hour measures the white noise, but the random walk only shows at
long averaging times. Where a capture cannot measure it, the value is an upper
bound and marked as one.
"""
from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import numpy as np

from .allan import ImuNoiseEstimate, estimate_noise_density, pooled_allan_deviation
from .reader import read_imu_array
from .reference import FILTER_WALK, FILTER_WHITE, KEYS, REFERENCES, filter_factor
from .still import StillCapture, still_pieces

UNITS = {
    "accelerometer_noise_density": "m/s^2/sqrt(Hz)",
    "accelerometer_random_walk": "m/s^3/sqrt(Hz)",
    "gyroscope_noise_density": "rad/s/sqrt(Hz)",
    "gyroscope_random_walk": "rad/s^2/sqrt(Hz)",
}
BOUND = "UPPER BOUND, capture too short to measure it"
# A curve this far (natural log) from its fit has something in it that is not IMU noise.
MISFIT_LIMIT = 0.25
# Units differ; three times the reference is more than that.
REFERENCE_RATIO = 3.0


@dataclass
class Value:
    value: float
    bound: bool = False
    note: str = ""


def _say(text: str) -> None:
    print(text, file=sys.stderr)


def _fit_axes(capture: StillCapture) -> List[ImuNoiseEstimate]:
    fits = []
    for axis in range(6):
        tau, sigma = pooled_allan_deviation([p[:, axis] for p in capture.pieces], capture.fs)
        fits.append(estimate_noise_density(tau, sigma, capture.longest))
    return fits


def _worst_axis(fits: List[ImuNoiseEstimate]) -> Dict[str, Value]:
    """Kalibr takes one value per sensor: the largest of its three axes."""
    values = {}
    for name, axes in (("accelerometer", fits[3:]), ("gyroscope", fits[:3])):
        values[f"{name}_noise_density"] = Value(max(f.noise_density for f in axes))
        # The largest measured walk stands if no other axis could exceed it.
        worst = max(axes, key=lambda f: f.random_walk)
        bound = not worst.random_walk_resolved
        values[f"{name}_random_walk"] = Value(worst.random_walk, bound, BOUND if bound else "")
    return values


def _report_axes(fits: List[ImuNoiseEstimate]) -> None:
    for name, axes in (("gyro", fits[:3]), ("accel", fits[3:])):
        for axis, f in zip("xyz", axes):
            walk = f"{'' if f.random_walk_resolved else '<'}{f.random_walk:.2e}"
            _say(f"  {name} {axis}: noise {f.noise_density:.2e}  random walk {walk}  drift {f.rate_ramp * 3600:.1e}/h")
            if f.misfit > MISFIT_LIMIT:
                cause = "vibration or a periodic source" if f.misfit_tau < 30 else "temperature changes"
                _say(
                    f"  warning: {name} {axis} is {100 * np.expm1(f.misfit):.0f}% off the noise model at "
                    f"tau = {f.misfit_tau:.2g} s; look for {cause} (--plot)"
                )
        short = [axis for axis, f in zip("xyz", axes) if not f.random_walk_resolved]
        if short:
            _say(f"  {name} random walk not visible on {', '.join(short)}: upper bound only")


def _use_reference(values: Dict[str, Value], name: str) -> None:
    """Compare with a known unit, and let it stand in for a walk this capture only bounds."""
    for key, known in REFERENCES[name].items():
        v = values[key]
        ratio = v.value / known
        if v.bound:
            if ratio >= 1.0:
                v.value, v.bound = known, False
                v.note = f"from the {name} reference; this capture only shows that the walk itself is below {ratio * known:.1e}"
            continue
        _say(f"  {key}: {ratio:.2f} x the {name} reference")
        if not 1.0 / REFERENCE_RATIO < ratio < REFERENCE_RATIO:
            _say(f"  warning: {key} is far from a normal {name}; check the units, the mount and the capture")


def _emit_yaml(values: Dict[str, Value], purpose: str) -> str:
    lines = ["# IMU noise densities identified from an Allan-deviation fit on a stationary capture."]
    if purpose == "filter":
        lines.append(f"# For a filter: white noise x{FILTER_WHITE:g}, random walk x{FILTER_WALK:g} over the measurement.")
    else:
        lines.append("# As measured: for Kalibr or ov_zcalib. A filter wants them inflated (--for filter).")
    lines.append("")
    for key in KEYS:
        v = values[key]
        note = f"  {v.note}" if v.note else ""
        lines.append(f"{key + ':':<29}{v.value:.6e}  # [{UNITS[key]}]{note}")
    return "\n".join(lines) + "\n"


def _fill_chain(text: str, values: Dict[str, Value], purpose: str) -> str:
    """Replace the four noise values in a kalibr_imu_chain.yaml and leave the rest alone."""
    what = "for a filter" if purpose == "filter" else "as measured"
    for key in KEYS:
        v = values[key]
        note = f"; {v.note}" if v.note else ""
        text, n = re.subn(
            rf"(?m)^([ \t]*){key}:.*$",
            lambda m: f"{m.group(1)}{key}: {v.value:.6e}  # ovss-imu-cal, {what}{note}",
            text,
        )
        if n != 1:
            raise ValueError(f"expected one {key} in the chain, found {n}")
    return text


def _write_plot(path: Path, fits: List[ImuNoiseEstimate], fs: float) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        _say(f"matplotlib not installed; skipping plot at {path}")
        return

    fig, panels = plt.subplots(1, 2, figsize=(10, 4))
    groups = (("Gyro", "ω", "rad/s", fits[:3]), ("Accel", "a", "m/s²", fits[3:]))
    for ax, (title, symbol, unit, axes) in zip(panels, groups):
        for f, label, color in zip(axes, "xyz", ("tab:red", "tab:green", "tab:blue")):
            ax.loglog(f.tau, f.sigma, color=color, label=f"{symbol}{label}")
            ax.loglog(f.tau, f.model(f.tau), color=color, ls="--", lw=0.8)
        ax.set_title(f"{title} Allan deviation ({fs:.1f} Hz; dashed: fit)")
        ax.set_xlabel("τ [s]")
        ax.set_ylabel(f"σ_A [{unit}]")
        ax.grid(True, which="both", ls=":", alpha=0.5)
        ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Allan-deviation IMU noise identification from an OVSS v1 capture.")
    ap.add_argument("input", type=Path, help="OVSS v1 capture (stationary IMU).")
    ap.add_argument("--output", type=Path, default=None, help="Write the YAML here instead of stdout.")
    ap.add_argument(
        "--for",
        dest="purpose",
        choices=("calibration", "filter"),
        default="calibration",
        help="calibration: as measured (default). filter: inflated x2 / x10, as OpenVINS configs are.",
    )
    ap.add_argument(
        "--reference",
        choices=sorted(REFERENCES),
        default=None,
        help="Compare with a known unit, and use its random walk where this capture only bounds it.",
    )
    ap.add_argument("--chain", type=Path, default=None, help="kalibr_imu_chain.yaml to copy with the new values in it.")
    ap.add_argument("--plot", type=Path, default=None, help="Write a log-log Allan-deviation plot here.")
    ap.add_argument("--no-still-check", action="store_true", help="Accept an IMU noisier than a D455 at rest.")
    ap.add_argument("--min-seconds", type=float, default=60.0, help="Shortest still stretch to accept.")
    args = ap.parse_args(argv)

    with args.input.open("rb") as fp:
        imu = read_imu_array(fp)
    if not len(imu):
        _say(f"no IMU records in {args.input}")
        return 2
    try:
        capture = still_pieces(imu, absolute_limits=not args.no_still_check)
    except ValueError as error:
        _say(f"{args.input}: {error}")
        return 3
    _say(f"{len(imu)} samples, {capture.recorded:.1f}s, rate {capture.fs:.2f} Hz")
    if capture.gaps:
        _say(f"  {capture.gaps} gap(s), {capture.missing:.1f}s missing")
    if capture.moving and not args.no_still_check:
        _say(
            f"too noisy for a D455 at rest: typically {capture.gyro_std:.3g} rad/s, {capture.accel_std:.3g} m/s^2 over "
            f"half a second. Record it on a solid surface, untouched; for a noisier IMU, add --no-still-check"
        )
        return 3
    if capture.bumps:
        _say(f"  {capture.bumps} disturbance(s) left out")
    if capture.warmup:
        _say(f"  first {capture.warmup / 60:.0f} min left out: the biases were still settling (warm-up)")
    if capture.gaps or capture.bumps or capture.warmup:
        _say(f"  using {capture.used:.1f}s in {len(capture.pieces)} piece(s), longest {capture.longest:.1f}s")
    if capture.longest < args.min_seconds:
        _say(f"longest still stretch is {capture.longest:.1f}s — need ≥ {args.min_seconds:.1f}s for a usable fit")
        return 3

    fits = _fit_axes(capture)
    _report_axes(fits)
    values = _worst_axis(fits)
    if args.reference:
        _use_reference(values, args.reference)
    if args.purpose == "filter":
        for key, v in values.items():
            v.value *= filter_factor(key)

    if args.chain:
        try:
            yaml = _fill_chain(args.chain.read_text(), values, args.purpose)
        except ValueError as error:
            _say(f"{args.chain}: {error}")
            return 4
    else:
        yaml = _emit_yaml(values, args.purpose)
    if args.output:
        args.output.write_text(yaml)
        _say(f"wrote {args.output}")
    else:
        sys.stdout.write(yaml)

    if args.plot:
        _write_plot(args.plot, fits, capture.fs)
        _say(f"wrote {args.plot}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

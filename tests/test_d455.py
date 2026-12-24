"""Against real D455 data, and against what goes wrong in a real capture."""
from __future__ import annotations

import io
import struct
from pathlib import Path

import numpy as np
import pytest

from ovss_imu_cal.allan import fit_noise_density, overlapping_allan_deviation, pooled_allan_deviation
from ovss_imu_cal.cli import main
from ovss_imu_cal.reader import read_imu_array, read_imu_samples
from ovss_imu_cal.reference import D455
from ovss_imu_cal.still import still_pieces

RPNG = np.loadtxt(Path(__file__).parent / "data" / "d455_rpng_allan.csv", delimiter=",")
RPNG_SECONDS = 73712.0
GRAVITY = np.array([0.0, -9.81, 0.0])  # a D455 standing upright


def rpng_fits():
    return [fit_noise_density(RPNG[:, 0], RPNG[:, c], RPNG_SECONDS) for c in range(1, 7)]


def capture(seconds: float, fs: float = 200.0, seed: int = 0, scale: float = 1.0) -> np.ndarray:
    """A still D455 with the reference white noise: rows of t, w, a, temperature."""
    rng = np.random.default_rng(seed)
    n = int(seconds * fs)
    gyro = 0.003 + rng.standard_normal((n, 3)) * scale * D455["gyroscope_noise_density"] * np.sqrt(fs)
    accel = GRAVITY + rng.standard_normal((n, 3)) * scale * D455["accelerometer_noise_density"] * np.sqrt(fs)
    return np.column_stack([np.arange(n) / fs, gyro, accel, np.full(n, np.nan)])


def write(path: Path, rows: np.ndarray, end: bytes = b"E") -> Path:
    body = np.empty(len(rows), np.dtype([("tag", "S1"), ("v", "<f8", (8,))]))
    body["tag"], body["v"] = b"I", rows
    path.write_bytes(b"OVSS" + struct.pack("<I", 1) + body.tobytes() + end)
    return path


def yaml_values(text: str) -> dict:
    pairs = (line.split("#")[0].split(":") for line in text.splitlines() if "noise_density:" in line or "random_walk:" in line)
    return {key.strip(): float(value) for key, value in pairs}


# --- real D455 curve ---------------------------------------------------------


def test_real_d455_matches_the_published_values() -> None:
    fits = rpng_fits()
    # RPNG averages the axes and fits differently, so agreement is not exact.
    assert np.mean([f.noise_density for f in fits[:3]]) == pytest.approx(D455["accelerometer_noise_density"], rel=0.2)
    assert np.mean([f.noise_density for f in fits[3:]]) == pytest.approx(D455["gyroscope_noise_density"], rel=0.05)
    accel_y = fits[1]
    assert accel_y.random_walk_resolved
    assert accel_y.random_walk == pytest.approx(7.5e-5, rel=0.1)
    # Even 20 h only bound the gyro walk; the published value lies near the bounds.
    for f in fits[3:]:
        assert not f.random_walk_resolved
        assert f.random_walk == pytest.approx(D455["gyroscope_random_walk"], rel=0.6)


def test_real_d455_gyro_y_is_flagged() -> None:
    # The y gyro has a hump around 0.6-3 s that no IMU noise term explains.
    gyro_y = rpng_fits()[4]
    assert gyro_y.misfit > 0.25
    assert 0.5 < gyro_y.misfit_tau < 5.0


def test_drift_is_not_a_random_walk() -> None:
    # Pure warm-up drift under white noise. Without the ramp term this read as a walk.
    fs, seconds, density, ramp = 20.0, 7200.0, 2e-4, 2e-7
    for seed in range(4):
        n = int(fs * seconds)
        x = np.random.default_rng(seed).standard_normal(n) * density * np.sqrt(fs) + ramp * np.arange(n) / fs
        fit = fit_noise_density(*overlapping_allan_deviation(x, fs), duration=seconds)
        assert not fit.random_walk_resolved
        assert fit.rate_ramp == pytest.approx(ramp, rel=0.1)


# --- real captures -----------------------------------------------------------


def test_a_bump_and_a_new_pose_are_left_out(tmp_path, capsys) -> None:
    rows = capture(600.0)
    bump = (rows[:, 0] > 200.0) & (rows[:, 0] < 201.0)
    rows[bump, 4:7] += np.random.default_rng(9).standard_normal((bump.sum(), 3)) * 0.05
    rows[rows[:, 0] >= 201.0, 4:7] += [0.3, 0.02, 0.1]  # it came to rest tilted
    still = still_pieces(rows)
    assert still.bumps == 1 and len(still.pieces) == 2 and not still.moving
    assert still.longest == pytest.approx(397.0, abs=1.5)
    for axis in range(6):
        tau, sigma = pooled_allan_deviation([p[:, axis] for p in still.pieces], still.fs)
        truth = D455["gyroscope_noise_density" if axis < 3 else "accelerometer_noise_density"]
        assert fit_noise_density(tau, sigma, still.longest).noise_density == pytest.approx(truth, rel=0.1)


def test_white_noise_alone_is_never_a_bump() -> None:
    still = still_pieces(capture(1200.0, seed=5))
    assert still.bumps == 0 and still.gaps == 0 and len(still.pieces) == 1


def test_a_handheld_capture_is_refused(tmp_path, capsys) -> None:
    rows = capture(120.0)
    rows[:, 1:4] += 0.05 * np.sin(2 * np.pi * 3.0 * rows[:, :1])
    assert main([str(write(tmp_path / "held.ovss", rows))]) == 3
    assert "too noisy" in capsys.readouterr().err


def test_gaps_do_not_shift_the_curve() -> None:
    rows = capture(600.0)
    keep = np.ones(len(rows), bool)
    keep[60000:61000] = False  # 5 s lost
    keep[np.random.default_rng(1).integers(0, len(rows), 1200)] = False  # and 1 % of single samples
    still = still_pieces(rows[keep])
    assert still.gaps == 1 and len(still.pieces) == 2
    fit = fit_noise_density(*pooled_allan_deviation([p[:, 0] for p in still.pieces], still.fs), duration=still.longest)
    assert fit.noise_density == pytest.approx(D455["gyroscope_noise_density"], rel=0.1)


def test_uneven_merged_stream() -> None:
    # Tupi's bridge with --imu-method copy: a row per gyro (400 Hz) and per
    # accelerometer (200 Hz) sample, holding the other sensor's last value.
    # 1 / median(dt) reads 800 Hz here; there are 600 rows a second.
    gyro, accel = capture(300.0, 400.0, seed=2), capture(300.0, 200.0, seed=3)
    accel[:, 0] += 0.00125
    t = np.sort(np.concatenate([gyro[:, 0], accel[:, 0]]))[4:]
    g = gyro[np.searchsorted(gyro[:, 0], t, side="right") - 1, 1:4]
    a = accel[np.searchsorted(accel[:, 0], t, side="right") - 1, 4:7]
    still = still_pieces(np.column_stack([t, g, a, np.zeros(len(t))]))
    assert still.fs == pytest.approx(600.0, rel=0.01)
    for axis, key in ((0, "gyroscope_noise_density"), (4, "accelerometer_noise_density")):
        fit = fit_noise_density(*pooled_allan_deviation([p[:, axis] for p in still.pieces], still.fs), duration=still.longest)
        assert fit.noise_density == pytest.approx(D455[key], rel=0.1)


def test_pieces_pool_to_the_same_curve() -> None:
    x = np.random.default_rng(4).standard_normal(20000)
    _, whole = overlapping_allan_deviation(x, 100.0)
    _, pooled = pooled_allan_deviation([x, x + 5.0], 100.0)
    assert pooled == pytest.approx(whole, rel=1e-9)


# --- reader ------------------------------------------------------------------


def stream_with_images(end: bytes = b"E") -> bytes:
    out = io.BytesIO()
    out.write(b"OVSS" + struct.pack("<I", 1))
    out.write(b"C" + struct.pack("<Iii4dI", 0, 4, 3, 1, 1, 2, 2, 0) + b"\0" + struct.pack("<d", 0.0) + struct.pack("<I", 2) + b"ir")
    for i in range(500):
        out.write(b"I" + struct.pack("<8d", i * 0.005, *range(7)))
        if i % 7 == 0:
            out.write(b"F" + struct.pack("<Idfqii", 0, i * 0.005, 0.0, 0, 4, 3) + b"I" * 12)
    out.write(end)
    return out.getvalue()


def test_bulk_reader_agrees_with_the_plain_one() -> None:
    data = stream_with_images()
    plain = np.array([[s.t, s.wx, s.wy, s.wz, s.ax, s.ay, s.az, s.temperature_c] for s in read_imu_samples(io.BytesIO(data))])
    assert np.array_equal(read_imu_array(io.BytesIO(data)), plain) and len(plain) == 500


@pytest.mark.parametrize("cut", [b"I" + b"\0" * 30, b"F" + b"\0" * 5])
def test_a_capture_stopped_mid_record_is_kept(cut, capsys) -> None:
    assert len(read_imu_array(io.BytesIO(stream_with_images(end=cut)))) == 500
    assert "mid-record" in capsys.readouterr().err


# --- output ------------------------------------------------------------------


def test_filter_values_are_inflated(tmp_path) -> None:
    source = write(tmp_path / "still.ovss", capture(300.0))
    raw, filt = tmp_path / "raw.yaml", tmp_path / "filter.yaml"
    assert main([str(source), "--output", str(raw)]) == 0
    assert main([str(source), "--for", "filter", "--output", str(filt)]) == 0
    a, b = yaml_values(raw.read_text()), yaml_values(filt.read_text())
    assert len(a) == 4
    for key in a:
        assert b[key] == pytest.approx(a[key] * (10 if "walk" in key else 2), rel=1e-5)


def test_reference_stands_in_for_an_unseen_walk(tmp_path) -> None:
    source, out = write(tmp_path / "still.ovss", capture(300.0)), tmp_path / "imu.yaml"
    assert main([str(source), "--reference", "d455", "--for", "filter", "--output", str(out)]) == 0
    values = yaml_values(out.read_text())
    # The values Tupi VINS ships in config/d455.
    assert values["accelerometer_random_walk"] == pytest.approx(0.00041327852, rel=1e-5)
    assert values["gyroscope_random_walk"] == pytest.approx(0.00001110622, rel=1e-5)
    assert values["gyroscope_noise_density"] == pytest.approx(0.00020544166, rel=0.15)
    assert "UPPER BOUND" not in out.read_text() and "d455 reference" in out.read_text()


def test_a_far_noisier_imu_is_caught(tmp_path, capsys) -> None:
    source = write(tmp_path / "noisy.ovss", capture(300.0, scale=8.0))
    assert main([str(source), "--reference", "d455"]) == 3
    assert main([str(source), "--reference", "d455", "--no-still-check"]) == 0
    assert "far from a normal d455" in capsys.readouterr().err


def test_chain_keeps_everything_else(tmp_path) -> None:
    base = tmp_path / "kalibr_imu_chain.yaml"
    base.write_text(
        "%YAML:1.0\n\nimu0:\n  #accelerometer_noise_density: 1\n  accelerometer_noise_density: 0.1\n"
        "  accelerometer_random_walk: 0.1\n  gyroscope_noise_density: 0.1\n  gyroscope_random_walk: 0.1\n"
        '  update_rate: 400\n  model: "kalibr"\n'
    )
    source, out = write(tmp_path / "still.ovss", capture(120.0)), tmp_path / "out.yaml"
    assert main([str(source), "--chain", str(base), "--output", str(out)]) == 0
    before, after = base.read_text().splitlines(), out.read_text().splitlines()
    assert [i for i, (a, b) in enumerate(zip(before, after)) if a != b] == [4, 5, 6, 7]
    assert all(line.startswith("  ") for line in after[4:8])
    base.write_text("imu0:\n")
    assert main([str(source), "--chain", str(base)]) == 4


# --- what simulated D455 captures showed -------------------------------------

import sys  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent.parent / "tools"))
import capture_length  # noqa: E402


def simulated_fits(seconds: float, axis: str, seeds: range):
    for seed in seeds:
        x = capture_length.imu_noise(np.random.default_rng(seed), capture_length.AXES[axis], seconds)
        yield fit_noise_density(*overlapping_allan_deviation(x, capture_length.FS), duration=seconds)


def test_an_upper_bound_is_above_the_truth() -> None:
    # Accel y is mostly flicker, so an hour often cannot settle its walk. The old
    # bound took the lowest point of a scattered curve at face value: 22 % too low.
    truth = capture_length.AXES["accel y"][2]
    fits = list(simulated_fits(3600.0, "accel y", range(40)))
    bounds = [f.random_walk for f in fits if not f.random_walk_resolved]
    assert len(bounds) >= 5
    assert min(bounds) > truth


def test_flicker_is_not_a_random_walk() -> None:
    fits = list(simulated_fits(3600.0, "accel z", range(20)))
    assert sum(f.random_walk_resolved for f in fits) <= 2


def test_a_walk_is_not_lost_behind_later_drift() -> None:
    tau = np.logspace(-1, 4, 80)
    n, k, r = 8.7e-4, 2.6e-5, 6e-7  # the real accel x, but for its flicker
    sigma = np.sqrt(n**2 / tau + k**2 * tau / 3 + r**2 * tau**2 / 2)
    fit = fit_noise_density(tau, sigma, duration=36000.0)
    assert fit.random_walk_resolved
    assert fit.random_walk == pytest.approx(k, rel=1e-3)


def test_a_cold_start_is_left_out() -> None:
    for seed in range(4):
        still = still_pieces(capture_length.capture(seed, 3.0, cold=True))
        assert 30 * 60 < still.warmup < 75 * 60
        assert still.starts[0] == pytest.approx(still.warmup, abs=0.1)
        fit = fit_noise_density(
            *pooled_allan_deviation([p[:, 0] for p in still.pieces], still.fs), duration=still.longest
        )
        # A cold gyro used to read as a walk of 3e-6, ten times the real one.
        assert fit.random_walk < 2e-6


def test_a_warm_camera_loses_nothing() -> None:
    assert sum(still_pieces(capture_length.capture(seed, 3.0, cold=False)).warmup > 0 for seed in range(10)) <= 1


def test_cli_reports_warm_up(tmp_path, capsys) -> None:
    rows = capture_length.capture(1, 1.0, cold=True)
    source = write(tmp_path / "cold.ovss", np.column_stack([rows, np.zeros(len(rows))]))
    assert main([str(source)]) == 0
    assert "still settling (warm-up)" in capsys.readouterr().err

"""Turn a raw capture into still, evenly sampled pieces.

An Allan curve assumes even samples from an IMU that nobody touched. Hours of USB
capture rarely are: samples drop, a merged gyro + accelerometer stream can be
unevenly spaced, somebody walks past or bumps the tripod. And a camera that was
just plugged in warms up, which drags its biases along for most of an hour.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np

# Stillness limits of Tupi VINS's d455 preset (zupt_still_* in
# config/d455/estimator_config.yaml): over half a second, the three axes' combined
# standard deviation. Measured there on D455 recordings.
STILL_WINDOW = 0.5
STILL_MAX_GYRO_STD = 0.02  # rad/s
STILL_MAX_ACCEL_STD = 0.1  # m/s^2
# Those limits tell holding from moving. A bump on a desk is smaller, so a window
# is also refused when it is this many times noisier than the capture's median.
BUMP_FACTOR = 2.0
# Left out on both sides of a disturbance, while the mount settles.
SETTLE = 2.0
# Longest hole filled by integrating straight across it.
MAX_GAP = 0.1
# Shorter pieces add little to the curve.
MIN_PIECE = 30.0
# Warm-up is looked for in the first half of a capture, cut into this many blocks,
# if there is at least this much of it [s].
WARMUP_BLOCKS = 36
WARMUP_MIN_CAPTURE = 600.0
# A bias step this many times the second half's typical step is not noise.
WARMUP_FACTOR = 4.5


@dataclass
class StillCapture:
    fs: float
    pieces: List[np.ndarray]  # rows of wx, wy, wz, ax, ay, az, evenly spaced at fs
    recorded: float  # length of the capture [s]
    gaps: int  # holes longer than MAX_GAP
    missing: float  # their total length [s]
    bumps: int  # separate disturbances left out
    gyro_std: float  # of the typical half second, three axes combined [rad/s]
    accel_std: float  # [m/s^2]
    starts: List[float]  # when each piece begins, from the start of the capture [s]
    warmup: float = 0.0  # left out at the start while the biases settled [s]

    @property
    def moving(self) -> bool:
        """Even the typical window exceeds the stillness limits."""
        return self.gyro_std > STILL_MAX_GYRO_STD or self.accel_std > STILL_MAX_ACCEL_STD

    @property
    def longest(self) -> float:
        return max((len(p) for p in self.pieces), default=0) / self.fs

    @property
    def used(self) -> float:
        return sum(len(p) for p in self.pieces) / self.fs


def _resample(t: np.ndarray, x: np.ndarray, fs: float) -> np.ndarray:
    """Average rate over each 1/fs step, from samples at any spacing.

    Hold each sample until the next, integrate on the real stamps, then difference the integral on an even grid.
    That keeps the integral, which is all an Allan curve is made of.
    """
    dt = np.diff(t)
    mean = x.mean(axis=0)
    integral = np.zeros_like(x)
    np.cumsum((x[:-1] - mean) * dt[:, None], axis=0, out=integral[1:])
    n = int(np.floor((t[-1] - t[0]) * fs + 1e-6))
    grid = t[0] + np.arange(n + 1) / fs
    even = np.column_stack([np.interp(grid, t, integral[:, k]) for k in range(x.shape[1])])
    return np.diff(even, axis=0) * fs + mean


def _window_std(t: np.ndarray, x: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Combined standard deviation of three axes between consecutive edges (indices)."""
    n = np.maximum(np.diff(edges), 1)
    x = x - x.mean(axis=0)
    starts = edges[:-1]
    s1 = np.add.reduceat(x, starts, axis=0)
    s2 = np.add.reduceat(x * x, starts, axis=0)
    return np.sqrt(np.maximum((s2 - s1 * s1 / n[:, None]).sum(axis=1), 0.0) / np.maximum(n - 1, 1))


def _warmup_end(pieces: List[np.ndarray], starts: List[float], fs: float, recorded: float) -> float:
    """When the biases stop settling, in seconds from the start; 0 if they never were.

    White noise, bias instability and random walk all change a bias by as much early
    in a capture as late. Warming up does not: it is fast at first and dies out. So
    the second half says how much block averages normally change, and changes far
    beyond that in the first half are warm-up. A large random walk does not trip it.
    """
    if recorded < WARMUP_MIN_CAPTURE:
        return 0.0
    block = recorded / WARMUP_BLOCKS
    n = int(block * fs)
    settling = []
    # Single steps catch fast settling, steps across three blocks its slow tail.
    for span in (1, 3):
        steps, when = [], []
        for piece, start in zip(pieces, starts):
            count = len(piece) // n
            if count <= span:
                continue
            level = piece[: count * n].reshape(count, n, -1).mean(axis=1)
            steps.append(level[span:] - level[:-span])
            when.append(start + block * np.arange(span, count))  # where the later block begins
        if not steps:
            continue
        step, at = np.concatenate(steps), np.concatenate(when)
        late = at - span * block >= 0.5 * recorded
        if np.count_nonzero(late) < 6:
            continue
        typical = np.sqrt(np.mean(step[late] ** 2, axis=0))
        settling.extend(at[~late & np.any(np.abs(step) > WARMUP_FACTOR * typical, axis=1)])
    # Settling starts with the capture and fades. An odd step later on is not it.
    end = 0.0
    for t in sorted(settling):
        if t > end + 4.5 * block:
            break
        end = float(t)
    return min(end, 0.5 * recorded)


def _drop_before(pieces: List[np.ndarray], starts: List[float], fs: float, begin: float):
    kept, kept_starts = [], []
    for piece, start in zip(pieces, starts):
        skip = max(0, int(np.ceil((begin - start) * fs)))
        if (len(piece) - skip) / fs >= MIN_PIECE:
            kept.append(piece[skip:])
            kept_starts.append(start + skip / fs)
    return kept, kept_starts


def still_pieces(imu: np.ndarray, absolute_limits: bool = True) -> StillCapture:
    """Split rows of t, wx, wy, wz, ax, ay, az, ... into still, evenly sampled pieces.

    Without ``absolute_limits``, a window is judged only against the capture's
    own median: for an IMU much noisier than a D455's.
    """
    t, x = imu[:, 0], imu[:, 1:7]
    good = np.isfinite(t) & np.isfinite(x).all(axis=1)
    t, x = t[good], x[good]
    forward = np.concatenate(([True], t[1:] > np.maximum.accumulate(t)[:-1]))
    t, x = t[forward], x[forward]
    if t.size < 32:
        raise ValueError(f"not enough samples: {t.size}")

    dt = np.diff(t)
    hole = dt > MAX_GAP
    # Samples over time covered, not 1 / median(dt): the median is wrong for a
    # stream that alternates between two spacings.
    fs = float(np.count_nonzero(~hole) / dt[~hole].sum())

    # Half-second windows inside each run of samples without a hole.
    runs = np.split(np.arange(t.size), np.flatnonzero(hole) + 1)
    windows = []  # (run, start time, end time, gyro std, accel std)
    for index, run in enumerate(runs):
        count = int((t[run[-1]] - t[run[0]]) / STILL_WINDOW)
        if count < 1:
            continue
        stamps = t[run[0]] + STILL_WINDOW * np.arange(count + 1)
        edges = run[0] + np.searchsorted(t[run], stamps)
        a, b = edges[0], edges[-1]
        gyro = _window_std(t[a:b], x[a:b, :3], edges - a)
        accel = _window_std(t[a:b], x[a:b, 3:], edges - a)
        windows.append((index, stamps, gyro, accel))
    if not windows:
        raise ValueError("no half second without a gap")

    gyro_typical = float(np.median(np.concatenate([w[2] for w in windows])))
    accel_typical = float(np.median(np.concatenate([w[3] for w in windows])))
    gyro_limit, accel_limit = BUMP_FACTOR * gyro_typical, BUMP_FACTOR * accel_typical
    if absolute_limits:
        gyro_limit, accel_limit = min(STILL_MAX_GYRO_STD, gyro_limit), min(STILL_MAX_ACCEL_STD, accel_limit)

    pieces, starts, bumps = [], [], 0
    for index, stamps, gyro, accel in windows:
        run = runs[index]
        bad = np.flatnonzero((gyro > gyro_limit) | (accel > accel_limit))
        # Keep what is left between disturbances, each widened by the settling time.
        spans, begin = [], t[run[0]]
        last_end = -np.inf
        for w in bad:
            start, stop = stamps[w] - SETTLE, stamps[w + 1] + SETTLE
            if start > last_end:
                bumps += 1
            if start > begin:
                spans.append((begin, start))
            begin = max(begin, stop)
            last_end = stop
        spans.append((begin, t[run[-1]]))
        for start, stop in spans:
            if stop - start < MIN_PIECE:
                continue
            a, b = run[0] + np.searchsorted(t[run], [start, stop], side="left")
            b = min(b + 1, run[-1] + 1)
            pieces.append(_resample(t[a:b], x[a:b], fs))
            starts.append(float(t[a] - t[0]))
    recorded = float(t[-1] - t[0])
    warmup = _warmup_end(pieces, starts, fs, recorded)
    if warmup > 0.0:
        pieces, starts = _drop_before(pieces, starts, fs, warmup)
    return StillCapture(
        fs=fs,
        pieces=pieces,
        starts=starts,
        warmup=warmup,
        recorded=recorded,
        gaps=int(np.count_nonzero(hole)),
        missing=float(dt[hole].sum()),
        bumps=bumps,
        gyro_std=gyro_typical,
        accel_std=accel_typical,
    )

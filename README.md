# ovss-imu-cal

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Allan-deviation IMU noise identification from an [OVSS v1](https://github.com/zauberflote1/open_vins)
sensor-stream capture.

A VIO estimator's filter trusts its IMU through four continuous-time noise
densities — `sigma_w`, `sigma_wb`, `sigma_a`, `sigma_ab`. Most projects ship a
generic chip-level default (e.g. BMI085) and never measure the unit in hand.
That's usually fine until drift shows up and there's nothing to tune.

This tool reads an OVSS v1 capture of a stationary IMU, computes the
overlapping Allan deviation for all 6 rate channels, and emits a Kalibr-format
YAML block you can paste into `kalibr_imu_chain.yaml`. No ROS, no hardware
dependency — the OVSS reader is ~100 lines of Python; everything after is
numpy + optional matplotlib.

## Install

```bash
pip install -e .          # minimal (numpy)
pip install -e '.[plot]'  # with matplotlib for the --plot output
```

## Capture

Any producer that writes OVSS v1 'I' records works. The reference workflow
uses [`d455_ovss_producer`](https://github.com/parall3led/openvins-d455-macos):

```bash
# 30 min measures the white noise well. The random walk only shows at long
# averaging times: plan on 2-3 h to measure it.
d455_ovss_producer > stationary.ovss   # camera on a tripod, no vibration
```

The capture should be IMU-only strictly optional — any `C` or `F` records in
the stream are skipped, so a mixed stream also works.

## Use

```bash
ovss-imu-cal stationary.ovss                     # print YAML block to stdout
ovss-imu-cal stationary.ovss --output imu.yaml   # write to file
ovss-imu-cal stationary.ovss --plot allan.png    # log-log σ_A(τ) plot
```

Example output, from a simulated 2 h capture:

```yaml
# IMU noise densities identified from an Allan-deviation fit on a stationary capture.
# These replace Kalibr's generic BMI085 defaults with values for THIS unit.

accelerometer_noise_density: 1.999166e-03  # [m/s^2/sqrt(Hz)]
accelerometer_random_walk:   2.135616e-04  # [m/s^3/sqrt(Hz)]
gyroscope_noise_density:     2.006200e-04  # [rad/s/sqrt(Hz)]
gyroscope_random_walk:       1.022284e-05  # [rad/s^2/sqrt(Hz)]
```

The scalars are the max across axes — the conservative worst-case the estimator
should trust the IMU with.

## Method

**Overlapping Allan variance** on each rate channel:

$$
\sigma_A^2(\tau) = \frac{1}{2\tau^2 (N - 2m)} \sum_{k=0}^{N-2m}\!\left(\phi[k{+}2m] - 2\phi[k{+}m] + \phi[k]\right)^2
$$

with $\phi[k] = \sum_{i<k} x[i]/f_s$ the phase sequence and $\tau = m/f_s$ the
averaging time. The identity turns a nested-mean difference into a single
cumulative-sum lookup; the overlapping form uses every valid window instead of
contiguous disjoint ones, tightening the estimator at the same $N$.

Three terms are fitted to the curve together:

$$
\sigma_A^2(\tau) = \frac{N^2}{\tau} + \frac{2\ln 2}{\pi}B^2 + \frac{K^2\tau}{3}
$$

- $N$, noise density: the $-\tfrac12$ slope at short τ.
- $B$, bias instability: the floor.
- $K$, random walk: the $+\tfrac12$ slope at long τ. "Read it at τ = 3 s" means
  the $+\tfrac12$ *line* at 3 s, not the curve, which is still white noise there.

The fit uses τ from 0.1 s to a ninth of the capture. If the random walk does
not clearly dominate by the end of that range, the capture was too short to
measure it. The tool then reports the largest value the curve allows and marks
it `UPPER BOUND` in the YAML.

> **Values from before December 2026:** `*_random_walk` was
> $\sigma_A(3\,s)\sqrt3/60$, which on white noise is just the noise density
> divided by 60, whatever the real random walk. Re-run your captures.
> `*_noise_density` was right.

## Verify the implementation

The tests simulate IMU axes with a known white noise and a known bias random
walk, and check that:

1. White noise gives a log-log slope of -½ and its density back within 10 %.
2. Two random walks 4× apart, under the same white noise, are each recovered
   within 25 % from 2 h of data.
3. A walk too small to see in 5 minutes is reported as a bound, not a value.

```bash
pip install pytest
pytest
```

## Why this exists

[Part of the VIO integration toolkit for Apple Silicon](https://github.com/parall3led/openvins-d455-macos),
which currently drifts because the shipped `kalibr_imucam_chain.yaml` is for
somebody else's unit. Identifying the IMU noise for the unit in hand is the
first of two calibration fixes; the second is a Kalibr camera-IMU extrinsic
run.

## License

MIT — see [`LICENSE`](LICENSE).

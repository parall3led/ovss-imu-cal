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
# 30 min is the usual floor; longer helps at the bias-instability floor.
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

Example output:

```yaml
# IMU noise densities identified from an Allan-deviation fit on a stationary capture.
accelerometer_noise_density: 2.057220e-02  # [m/s^2/sqrt(Hz)]
accelerometer_random_walk:   3.641831e-04  # [m/s^3/sqrt(Hz)]
gyroscope_noise_density:     5.277385e-03  # [rad/s/sqrt(Hz)]
gyroscope_random_walk:       9.441613e-05  # [rad/s^2/sqrt(Hz)]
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

Noise density + random walk are read off the Allan deviation curve:

- Noise density $N = \sigma_A(\tau=1\,s)$ — short-τ white-noise asymptote
- Random walk $K = \sigma_A(\tau=3\,s) \cdot \sqrt{3} / \sqrt{3600}$ — the Kalibr convention

Log-linear interpolation is used so the sample τ grid doesn't need to hit
1 s / 3 s exactly.

## Verify the implementation

The test writes 1000 s of synthetic white noise at known density and asserts:

1. The log-log slope on the first decade of τ is in [-0.55, -0.45] — the
   theoretical -½ for white noise.
2. The recovered noise density is within 10 % of the input.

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

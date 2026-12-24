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
# 3 hours, then it stops by itself. Ctrl-C any time also works.
sudo native/bin/d455_ovss_producer --imu-only --seconds 10800 > still.ovss
```

Put the camera on something solid, start it and leave it alone. A cold camera is
fine, and so is the odd bump or dropout: they are cut out (see below).

How long to record, from simulated captures with a real D455's noise
(`tools/capture_length.py`, 32 runs each):

| Capture | White noise | Accel y walk measured | From a cold camera |
|---|---|---|---|
| 30 min | within 2 % | 34 % of runs | 0 % |
| 1 h | within 2 % | 69 % | 47 % |
| **3 h** | within 1 % | 100 % | 91 % |
| 8 h | within 1 % | 100 % | 100 % |

Otherwise you get an upper bound. The gyro and the quieter accelerometer axes only
ever give a bound: their real walk is hidden under flicker noise even after 8 h.

`--imu-only` keeps the file small. Any `C` or `F` records in the stream are
skipped, so a capture with images also works.

## Use

```bash
ovss-imu-cal still.ovss                            # as measured, to stdout
ovss-imu-cal still.ovss --plot allan.png           # log-log σ_A(τ) plot with the fit
ovss-imu-cal still.ovss --output imu.yaml          # write to file

# D455, for OpenVINS or Tupi VINS: inflate for the filter and write the values
# into a copy of the config's IMU chain
ovss-imu-cal still.ovss --reference d455 --for filter \
    --chain config/rs_d455/kalibr_imu_chain.yaml --output kalibr_imu_chain.yaml
```

**Which values go where.** Kalibr and Tupi VINS's `ov_zcalib` want the noise as
measured, which is the default. A filter wants room for what its model leaves
out, so `--for filter` multiplies white noise by 2 and random walk by 10, the
factors behind OpenVINS's `rs_d455` and Tupi's `d455` configs. More is not safer:
Tupi reports that a further ×5 / ×10 made D455 runs diverge, with the
accelerometer bias at 0.6–5.4 m/s².

**`--reference d455`** compares the result with RPNG's 20-hour recording of
another D455 and warns when it is more than 3× away. If the capture was too short to
measure a random walk, it uses that unit's value and says so in the YAML.

Example output, from a simulated 2 h capture:

```yaml
# IMU noise densities identified from an Allan-deviation fit on a stationary capture.
# As measured: for Kalibr or ov_zcalib. A filter wants them inflated (--for filter).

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

Four terms are fitted to the curve together:

$$
\sigma_A^2(\tau) = \frac{N^2}{\tau} + \frac{2\ln 2}{\pi}B^2 + \frac{K^2\tau}{3} + \frac{R^2\tau^2}{2}
$$

- $N$, noise density: the $-\tfrac12$ slope at short τ.
- $B$, bias instability: the floor.
- $K$, random walk: the $+\tfrac12$ slope at long τ. "Read it at τ = 3 s" means
  the $+\tfrac12$ *line* at 3 s, not the curve, which is still white noise there.
- $R$, rate ramp: slow drift, mostly temperature. It goes in no config, but
  without it warm-up drift is reported as a random walk.

The fit uses τ from 0.1 s to a ninth of the capture. If the random walk does
not make up more than half of the curve anywhere in that range, the capture was
too short to measure it. The tool then reports the largest value the curve allows,
with room for the scatter of a short capture, and marks it `UPPER BOUND` in the YAML.

> **Values from before December 2026:** `*_random_walk` was
> $\sigma_A(3\,s)\sqrt3/60$, which on white noise is just the noise density
> divided by 60, whatever the real random walk. Re-run your captures.
> `*_noise_density` was right.

### What is left out of a capture

- **Disturbances.** A half-second window counts as disturbed above Tupi VINS's
  D455 stillness limits (0.02 rad/s, 0.1 m/s²) or at twice the capture's own
  median. It is cut out with 2 s on either side.
- **Warm-up.** A camera that was just plugged in heats up and drags its biases
  along. True IMU noise changes a bias as much early in a capture as late, so a
  start that changes far more than the second half is warm-up, and is cut. In
  simulation that is 25–75 minutes of a 3 h capture. Left in, it made a cold gyro's
  random walk read ten times too high.
- **Gaps** over 0.1 s. Shorter ones are integrated across.
- **Pose changes.** The pieces between cuts are differenced separately and pooled,
  so a camera that settles at a new angle adds nothing to the curve.

Samples are placed by their timestamps, so unevenly spaced streams work too.

### Checked against a real D455

`tests/data/d455_rpng_allan.csv` holds 64 points of the Allan curve of a D455 at
rest for 73,712 s, from RPNG's
[ar_table_dataset](https://github.com/rpng/ar_table_dataset). The noise values in
OpenVINS's and Tupi VINS's D455 configs come from that recording.

| | This fit: x, y, z | Published (axis mean) |
|---|---|---|
| Accel noise density | 8.7e-4, 8.3e-4, 9.1e-4 | 1.04e-3 |
| Accel random walk | 2.6e-5, 7.5e-5, < 1.6e-5 | 4.1e-5 |
| Gyro noise density | 9.3e-5, 1.24e-4, 9.2e-5 | 1.03e-4 |
| Gyro random walk | < 8.4e-7, < 1.1e-6, < 6.7e-7 | 1.1e-6 |

- The axes differ by more than the usual quoted value suggests. This tool reports
  the worst one.
- `<` marks an upper bound. The curve stops at τ = 1000 s and never shows a clear gyro
  random walk, so expect a bound from any practical capture.
- The y gyro is up to 35 % off the model near τ = 2.2 s, which no IMU noise
  term explains. The tool warns when it sees this.

This checks the fit, not the whole path: no real D455 capture has been through
the tool yet.

## Verify the implementation

The tests simulate IMU axes with a known white noise and a known bias random
walk, and check that:

1. White noise gives a log-log slope of -½ and its density back within 10 %.
2. Two random walks 4× apart, under the same white noise, are each recovered
   within 25 % from 2 h of data.
3. A walk too small to see in 5 minutes is reported as a bound, not a value.
4. Drift without a random walk is not reported as one.
5. Bumps, pose changes, gaps, uneven sampling and a capture cut off mid-record
   leave the noise density within 10 %.
6. An upper bound is above the true value, and flicker noise is not a random walk.
7. A cold start is cut out, and a warm one loses nothing.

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

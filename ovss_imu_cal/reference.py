"""What a D455's IMU measures, and what to do with a measurement.

The reference is RPNG's still recording of one D455 (73,712 s, BMI055 at 400 Hz),
https://github.com/rpng/ar_table_dataset, calibration/imu/imu.yaml. Tupi VINS and
upstream OpenVINS derive their rs_d455 and d455 noise values from it. RPNG averages
the three axes, while this tool takes the worst one.
"""
from __future__ import annotations

KEYS = (
    "accelerometer_noise_density",
    "accelerometer_random_walk",
    "gyroscope_noise_density",
    "gyroscope_random_walk",
)

D455 = {
    "accelerometer_noise_density": 1.0382453726199955e-3,
    "accelerometer_random_walk": 4.132785219723178e-5,
    "gyroscope_noise_density": 1.0272083263292572e-4,
    "gyroscope_random_walk": 1.1106223553679963e-6,
}
REFERENCES = {"d455": D455}

# A filter needs room for what its model leaves out: scale, temperature,
# vibration. These are the factors behind config/rs_d455 and config/d455. More is
# not safer: with a further x5 / x10, Tupi's D455 runs diverged with the
# accelerometer bias at 0.6-5.4 m/s^2.
FILTER_WHITE = 2.0
FILTER_WALK = 10.0


def filter_factor(key: str) -> float:
    return FILTER_WALK if key.endswith("random_walk") else FILTER_WHITE

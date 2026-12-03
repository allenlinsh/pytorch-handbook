"""Worked solution for exercise 00b."""

import numpy as np


def center_readings(readings: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    row_means = readings.mean(axis=1, keepdims=True)
    differences = readings - row_means
    return differences, differences > 0

"""Worked solution for exercise 00a."""

import numpy as np


def column_seconds(durations_ms, column: int) -> np.ndarray:
    readings = np.asarray(durations_ms, dtype=np.float32)
    return readings[:, column : column + 1] / 1000

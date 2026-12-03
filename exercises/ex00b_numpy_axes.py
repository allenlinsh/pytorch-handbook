"""00b · Compare each reading with its row

A monitoring run gives one row of readings. Subtract the run's own average
from each reading so runs with different starting levels can be compared.

Predict the differences for rows [2, 8] and [10, 10]. Which cells are
strictly above their own row average?

Check your prediction in warmups.md, Exercise 00b, or open:
https://github.com/allenlinsh/pytorch-handbook/blob/main/warmups.md#exercise-00b

Reading: https://numpy.org/doc/stable/user/basics.broadcasting.html
         https://numpy.org/doc/stable/reference/generated/numpy.mean.html
"""

import numpy as np


def center_readings(readings: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (differences, above_average), each with the input shape.

    Rows are runs. Columns are successive readings. For each cell, return
    the reading minus the mean of its own row. The corresponding Boolean is
    True exactly when that difference is greater than zero. A reading equal
    to the computed mean gives False.

    Assume a nonempty 2-D array of finite float32 or float64 readings. Keep
    differences in the input dtype and leave the input unchanged. Use NumPy
    operations on the whole array so the code works for any row or column count.
    """
    raise NotImplementedError("Compare each reading with its own run's average.")

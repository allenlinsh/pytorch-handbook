"""00a · Read one column of measurements

Three timers measure each run. A Python list holds one row per run and
one duration per timer. The measurements are in milliseconds.

Predict the output values and shape. The two rows are [100, 250, 20] and
[700, 125, 500]. Select timer 1 (the second column) and convert to seconds.
Keep one row per run and one column in each row.

Check your prediction in warmups.md, Exercise 00a, or open:
https://github.com/allenlinsh/pytorch-handbook/blob/main/warmups.md#exercise-00a

Reading: https://numpy.org/doc/stable/user/absolute_beginners.html
"""

import numpy as np


def column_seconds(durations_ms, column: int) -> np.ndarray:
    """Return the selected timer's durations as a 2D float32 NumPy array.

    durations_ms is a nonempty list of equal-length, nonempty rows of numbers.
    The column index starts at zero and is valid. Return shape (number of
    rows, 1), even for a single run or a single timer. One second is 1000
    milliseconds. Leave the input unchanged.
    """
    raise NotImplementedError("Select one timer and express its readings in seconds")

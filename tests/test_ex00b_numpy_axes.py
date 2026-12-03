import numpy as np
import pytest

from exercises.ex00b_numpy_axes import center_readings


@pytest.mark.parametrize(
    ("rows", "expected"),
    [
        ([[0, 2, 7], [4, 4, 4]], [[-3, -1, 4], [0, 0, 0]]),
        ([[1, 5], [10, 18]], [[-2, 2], [-4, 4]]),
        ([[-2, 1, 1]], [[-2, 1, 1]]),
        ([[3], [-8], [0]], [[0], [0], [0]]),
        ([[2, 3]], [[-0.5, 0.5]]),
    ],
    ids=["unequal-dimensions", "square", "one-run", "one-reading", "fractional-mean"],
)
@pytest.mark.parametrize("dtype", [np.float32, np.float64], ids=["float32", "float64"])
def test_each_reading_uses_its_own_row(rows, expected, dtype):
    readings = np.array(rows, dtype=dtype)
    original = readings.copy()
    expected = np.array(expected, dtype=dtype)

    differences, above_average = center_readings(readings)

    assert isinstance(differences, np.ndarray) and isinstance(above_average, np.ndarray)
    assert differences.shape == above_average.shape == original.shape
    assert differences.dtype == dtype
    assert above_average.dtype == np.bool_
    np.testing.assert_allclose(differences, expected)
    np.testing.assert_array_equal(above_average, expected > 0)
    np.testing.assert_array_equal(readings, original)

import numpy as np
import pytest

from exercises.ex00a_numpy_arrays import column_seconds


@pytest.mark.parametrize(
    ("rows", "column", "expected"),
    [
        ([[250, 2000, 50], [1000, 375, 750]], 1, [[2.0], [0.375]]),
        ([[0.5, 125, 2500]], 0, [[0.0005]]),
        ([[250], [125], [0]], 0, [[0.25], [0.125], [0.0]]),
        ([[0, 12], [0, 1350]], 1, [[0.012], [1.35]]),
    ],
    ids=["two-runs", "one-run-fractional-input", "one-timer", "last-timer"],
)
def test_returns_one_float32_column_in_seconds(rows, column, expected):
    original = [row.copy() for row in rows]
    result = column_seconds(rows, column)

    assert isinstance(result, np.ndarray)
    assert result.shape == (len(rows), 1)
    assert result.dtype == np.float32
    np.testing.assert_allclose(result, expected, rtol=1e-6)
    assert rows == original

import pytest
import torch

from exercises.ex01_select_scores import select_scores


def test_looks_up_each_id_in_its_own_example_and_position():
    scores = torch.tensor(
        [
            [[0.2, 2.5, -3.0], [4.0, 0.0, 8.0]],
            [[9.0, -1.5, 5.0], [3.0, 7.0, 4.0]],
        ],
        dtype=torch.float64,
    )
    token_ids = torch.tensor([[2, 0], [1, 2]])
    original_scores = scores.clone()
    original_ids = token_ids.clone()

    result = select_scores(scores, token_ids)

    expected = torch.tensor([[-3.0, 4.0], [-1.5, 4.0]], dtype=torch.float64)
    torch.testing.assert_close(result, expected)
    torch.testing.assert_close(scores, original_scores)
    torch.testing.assert_close(token_ids, original_ids)


def test_reads_repeated_ids_from_the_row_at_each_position():
    scores = torch.tensor([[[3.0, 4.0], [5.0, 7.0], [8.0, 9.0]]])
    token_ids = torch.tensor([[1, 1, 1]])

    torch.testing.assert_close(select_scores(scores, token_ids), torch.tensor([[4.0, 7.0, 9.0]]))


@pytest.mark.parametrize("shape", [(1, 1, 1), (3, 1, 4), (0, 2, 3), (2, 0, 3)])
def test_keeps_example_and_position_axes(shape):
    scores = torch.full(shape, -2.0)
    token_ids = torch.zeros(shape[:2], dtype=torch.long)
    expected = torch.full(shape[:2], -2.0)

    torch.testing.assert_close(select_scores(scores, token_ids), expected)

import pytest
import torch

from exercises.ex02_masked_mean import masked_means


def check_means(values, valid, *, per_word, per_sentence):
    word_mean, sentence_mean = masked_means(values, valid)
    torch.testing.assert_close(word_mean, values.new_tensor(per_word))
    torch.testing.assert_close(sentence_mean, values.new_tensor(per_sentence))


def test_longer_sentence_supplies_more_words():
    values = torch.tensor([[2.0, 8.0, 5.0], [9.0, 50.0, 50.0]])
    valid = torch.tensor([[True, True, True], [True, False, False]])
    check_means(values, valid, per_word=6, per_sentence=7)


def test_mask_selects_valid_cells_even_when_a_score_is_zero():
    values = torch.tensor(
        [[float("nan"), 0.0, 6.0], [12.0, -9.0, float("nan")]],
        dtype=torch.float64,
    )
    valid = torch.tensor([[False, True, True], [True, False, False]])
    original_values = values.clone()
    original_valid = valid.clone()

    check_means(values, valid, per_word=6, per_sentence=7.5)
    torch.testing.assert_close(values, original_values, equal_nan=True)
    torch.testing.assert_close(valid, original_valid)


def test_empty_sentence_gets_no_vote():
    values = torch.tensor([[4.0, 8.0], [2.0, 3.0], [15.0, 99.0]])
    valid = torch.tensor([[True, True], [False, False], [True, False]])
    check_means(values, valid, per_word=9, per_sentence=10.5)


@pytest.mark.parametrize(
    "shape", [(2, 3), (0, 3), (2, 0)], ids=["all-padding", "no-sentences", "no-words"]
)
def test_no_valid_scores_returns_two_scalar_zeros(shape):
    values = torch.full(shape, float("nan"), dtype=torch.float64)
    valid = torch.zeros(shape, dtype=torch.bool)
    check_means(values, valid, per_word=0, per_sentence=0)

import math

import pytest
import torch

from exercises.ex04_categorical_scores import observed_log_probs, sample_classes


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_each_observation_uses_its_own_class_and_row_total(dtype):
    logits = torch.tensor([[2, 6, 2], [8, 1, 1]], dtype=dtype).log()
    classes = torch.tensor([1, 0])
    expected = torch.tensor([math.log(0.6), math.log(0.8)], dtype=dtype)
    original = logits.clone()

    torch.testing.assert_close(observed_log_probs(logits, classes), expected)
    torch.testing.assert_close(logits, original)
    torch.testing.assert_close(classes, torch.tensor([1, 0]))
    offsets = torch.tensor([[-80.], [64.]], dtype=dtype)
    torch.testing.assert_close(observed_log_probs(logits + offsets, classes), expected)


def test_unlikely_observation_keeps_a_finite_log_probability():
    logits = torch.tensor([[1000., -1000.]], dtype=torch.float64)
    result = observed_log_probs(logits, torch.tensor([1]))
    torch.testing.assert_close(result, torch.tensor([-2000.], dtype=torch.float64))


def test_single_class_has_log_probability_zero_and_preserves_batch_axis():
    logits = torch.tensor([[-3.5]])
    torch.testing.assert_close(observed_log_probs(logits, torch.tensor([0])), torch.zeros(1))
    draw = sample_classes(logits, torch.Generator().manual_seed(8))
    torch.testing.assert_close(draw, torch.tensor([0]))


def test_log_probability_gradient_depends_on_both_classes():
    logits = torch.tensor([[0., 0.]], dtype=torch.float64, requires_grad=True)
    result = observed_log_probs(logits, torch.tensor([1]))
    assert result.requires_grad, "Keep the selected log probability connected to logits."
    gradient, = torch.autograd.grad(result.sum(), logits)
    torch.testing.assert_close(gradient, torch.tensor([[-0.5, 0.5]], dtype=logits.dtype))


def test_sampling_uses_the_supplied_generator_and_preserves_global_state():
    weights = torch.tensor([[1., 1., 2.], [4., 3., 3.]])
    logits = weights.log().repeat(24, 1)
    original = logits.clone()
    first = torch.Generator().manual_seed(123)
    replay = torch.Generator().manual_seed(123)
    global_before = torch.get_rng_state().clone()
    generator_before = first.get_state().clone()

    first_draws = sample_classes(logits, first)
    assert first_draws.shape == (48,)
    assert first_draws.dtype == torch.int64
    assert not torch.equal(generator_before, first.get_state())
    torch.testing.assert_close(first_draws, sample_classes(logits, replay))
    torch.testing.assert_close(sample_classes(logits, first), sample_classes(logits, replay))
    torch.testing.assert_close(torch.get_rng_state(), global_before)
    torch.testing.assert_close(logits, original)


def test_draws_vary_and_follow_each_rows_probabilities():
    weights = torch.tensor([[1., 3.], [4., 1.]], dtype=torch.float64)
    logits = weights.log().repeat(2048, 1)
    draws = sample_classes(logits, torch.Generator().manual_seed(53))

    assert torch.all((draws == 0) | (draws == 1))
    three_quarters_rate = draws[::2].double().mean().item()
    one_fifth_rate = draws[1::2].double().mean().item()
    assert 0.69 < three_quarters_rate < 0.81, "Rows with weights [1, 3] should draw class 1 about 75% of the time."
    assert 0.14 < one_fifth_rate < 0.26, "Rows with weights [4, 1] should draw class 1 about 20% of the time."

import pytest
import torch
from torch import nn

from exercises.ex05_frozen_targets import LinearReadout, freeze_targets


def test_model_owns_one_trainable_weight_vector():
    initial = torch.tensor([2.0, -1.0], dtype=torch.float64)
    model = LinearReadout(initial)
    assert isinstance(model, nn.Module)
    assert list(dict(model.named_parameters())) == ["weight"]
    assert model.weight.requires_grad
    initial.zero_()
    torch.testing.assert_close(model.weight, torch.tensor([2.0, -1.0], dtype=torch.float64))


@pytest.mark.parametrize("rows", [1, 2])
def test_forward_preserves_row_axis_and_input_gradients(rows):
    model = LinearReadout(torch.tensor([0.5, -2.0]))
    features = torch.tensor([[2.0, 3.0], [-4.0, 0.5]][:rows], requires_grad=True)
    predictions = model(features)
    torch.testing.assert_close(predictions, torch.tensor([-5.0, -3.0][:rows]))
    predictions.sum().backward()
    torch.testing.assert_close(features.grad, torch.tensor([[0.5, -2.0]] * rows))


def test_saved_targets_hold_their_values_after_either_tensor_changes():
    source = torch.tensor([1.0, 4.0], dtype=torch.float64, requires_grad=True)
    predictions = (source * 2).reshape(2, 1)
    saved = freeze_targets(predictions)
    assert not saved.requires_grad and saved.grad_fn is None
    expected = torch.tensor([[2.0], [8.0]], dtype=torch.float64)
    torch.testing.assert_close(saved, expected)
    with torch.no_grad():
        predictions[0, 0] = 100
        saved[1, 0] = -10
    assert saved[0, 0].item() == 2
    assert predictions[1, 0].item() == 8
    assert predictions.requires_grad


def test_only_current_weight_receives_the_slope_of_the_fixed_target_loss():
    x = torch.tensor([[1.0, 2.0], [2.0, -1.0]], dtype=torch.float64)
    old = LinearReadout(torch.tensor([1.0, 2.0], dtype=torch.float64))
    model = LinearReadout(torch.tensor([2.0, 0.0], dtype=torch.float64))
    target = freeze_targets(old(x))
    loss = ((model(x) - target) ** 2).mean()
    loss.backward()
    assert old.weight.grad is None
    torch.testing.assert_close(model.weight.grad, torch.tensor([5.0, -10.0], dtype=torch.float64))

    step = 1e-5
    for column in range(2):
        delta = torch.zeros_like(model.weight)
        delta[column] = step
        with torch.no_grad():
            high = ((x @ (model.weight + delta) - target) ** 2).mean()
            low = ((x @ (model.weight - delta) - target) ** 2).mean()
        observed = (high - low).item() / (2 * step)
        assert model.weight.grad[column].item() == pytest.approx(observed, abs=1e-8)

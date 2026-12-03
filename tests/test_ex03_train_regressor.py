import pytest
import torch
from torch import nn

from exercises.ex03_train_regressor import train_regressor


def linear_model(weights, bias=None):
    model = nn.Linear(len(weights), 1, bias=bias is not None, dtype=torch.float64)
    with torch.no_grad():
        model.weight.copy_(torch.tensor([weights], dtype=torch.float64))
        if bias is not None:
            model.bias.fill_(bias)
    return model


def test_one_step_records_the_starting_error_and_updates_all_parameters():
    model = linear_model([1.0, -1.0], bias=0.5)
    features = torch.tensor([[2.0, 0.0], [0.0, 1.0]], dtype=torch.float64)
    targets = torch.tensor([[0.5], [1.5]], dtype=torch.float64)

    history = train_regressor(model, features, targets, steps=1, learning_rate=0.25)

    # Errors are +2 and -2. Bias gradients cancel; weight gradients are +4 and -2.
    assert isinstance(history, list)
    assert len(history) == 1 and isinstance(history[0], float)
    assert history == pytest.approx([4.0])
    assert model.weight.detach().flatten().tolist() == pytest.approx([0.0, -0.5])
    assert model.bias.item() == pytest.approx(0.5)


def test_each_step_uses_its_own_gradient():
    model = linear_model([0.0])
    features = torch.tensor([[1.0]], dtype=torch.float64)
    targets = torch.tensor([[4.0]], dtype=torch.float64)
    model.weight.grad = torch.full_like(model.weight, 16.0)

    history = train_regressor(model, features, targets, steps=3, learning_rate=0.25)

    assert history == pytest.approx([16.0, 4.0, 1.0])
    assert model.weight.item() == pytest.approx(3.5)


def test_model_learns_slope_and_bias():
    model = linear_model([0.0], bias=0.0)
    features = torch.tensor([[-1.0], [0.0], [1.0]], dtype=torch.float64)
    targets = torch.tensor([[3.0], [1.0], [-1.0]], dtype=torch.float64)

    history = train_regressor(model, features, targets, steps=40, learning_rate=0.2)

    assert len(history) == 40
    assert history[0] == pytest.approx(11 / 3)
    assert history[-1] < 1e-8
    assert model.weight.item() == pytest.approx(-2.0, abs=5e-5)
    assert model.bias.item() == pytest.approx(1.0, abs=5e-5)


def test_zero_steps_keeps_the_supplied_model():
    model = linear_model([2.0], bias=3.0)
    features = torch.tensor([[4.0]], dtype=torch.float64)
    targets = torch.tensor([[0.0]], dtype=torch.float64)

    assert train_regressor(model, features, targets, steps=0, learning_rate=0.1) == []
    assert model.weight.item() == 2.0
    assert model.bias.item() == 3.0

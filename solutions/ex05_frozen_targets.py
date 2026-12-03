"""Worked solution for exercise 05."""

from torch import nn


class LinearReadout(nn.Module):
    def __init__(self, initial_weights):
        super().__init__()
        self.weight = nn.Parameter(initial_weights.detach().clone())

    def forward(self, features):
        return features @ self.weight


def freeze_targets(predictions):
    return predictions.detach().clone()

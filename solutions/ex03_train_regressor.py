"""Train a supplied linear model using full-batch SGD."""

import torch


def train_regressor(model, features, targets, steps, learning_rate):
    optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate)
    history = []
    for _ in range(steps):
        optimizer.zero_grad()
        predictions = model(features)
        loss = torch.nn.functional.mse_loss(predictions, targets)
        history.append(loss.item())
        loss.backward()
        optimizer.step()
    return history

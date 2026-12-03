"""03 · Train a linear regressor

A linear regressor predicts one number from each row of measurements. The
caller supplies a model with its starting weights, a batch of features and
the correct output for every row. Train the model on this same batch for
several steps. Record the mean squared error just before each update.

Predict one update by hand. A model without a bias predicts w * x.
Start with w = 1, input x = 2 and target 5. What is the squared error?
Which way should w move? With learning rate 0.125, what is the next w?

Check your prediction in warmups.md, Exercise 03, or open:
https://github.com/allenlinsh/pytorch-handbook/blob/main/warmups.md#exercise-03

Reading: https://docs.pytorch.org/tutorials/beginner/basics/optimization_tutorial.html
"""


def train_regressor(model, features, targets, steps, learning_rate):
    """Update the supplied model and return one Python float per step.

    model is a torch.nn.Linear with one output. features has shape
    (samples, input_features) and targets has shape (samples, 1).
    Both are nonempty CPU floating-point tensors matching the model's dtype.

    Use PyTorch autograd and plain SGD with the given learning rate.
    Each update uses only that step's gradients, even if the model already
    has a gradient when training starts. Use the mean over the entire batch.
    With zero steps return an empty list and leave the parameters unchanged.
    Assume steps is a nonnegative integer and learning_rate is positive.
    """
    raise NotImplementedError("Train the model and record its losses.")

"""05 · Learn from saved predictions

A new instrument should reproduce a previous instrument's readings. Save the
previous readings, then fit a small model using the new instrument's features.

Predict the slope of one squared error. The old instrument reported 6. The
new model reads x = 3 and predicts w * x. At w = 1, what is the loss?
What is its slope with respect to w? Which model should receive a gradient?

Check your prediction in warmups.md, Exercise 05, or open:
https://github.com/allenlinsh/pytorch-handbook/blob/main/warmups.md#exercise-05

Reading: https://docs.pytorch.org/docs/stable/generated/torch.nn.Parameter.html
         https://docs.pytorch.org/docs/stable/generated/torch.Tensor.detach.html
"""

from torch import nn


class LinearReadout(nn.Module):
    """Combine each row of measurements using the same learned weights."""

    def __init__(self, initial_weights):
        """Register one parameter named weight from the supplied 1D tensor.

        Keep its values, dtype and device. Later edits to initial_weights
        must leave the parameter unchanged. The model has no bias.
        """
        super().__init__()
        raise NotImplementedError("Create the model's weight parameter.")

    def forward(self, features):
        """For each row, sum the products of features and corresponding weights.

        features has shape (rows, columns). weight has shape (columns,).
        Return shape (rows,), including for a single row. Keep the prediction
        differentiable with respect to the model's weights and input features.
        Assume compatible CPU floating-point inputs and nonempty dimensions.
        """
        raise NotImplementedError("Produce one prediction per row.")


def freeze_targets(predictions):
    """Save the values in a separate tensor with no gradient history.

    Preserve shape, dtype and device. Editing either the source predictions
    or the saved tensor later must leave the other tensor unchanged.
    """
    raise NotImplementedError("Save the previous predictions for training.")

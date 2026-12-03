"""04 · Score an observed class and draw a new one

A weather model gives two scores, called logits, for clear and fog. To
turn logits into probabilities, exponentiate the scores and divide each
weight by the total weight. ln means natural logarithm, so exp(ln(3)) = 3.

Predict the probabilities when the logits are [0, ln(3)]. If the weather
was foggy, what log probability did the model assign that observation?
What changes if you add 50 to both logits?

Check your prediction in warmups.md, Exercise 04, or open:
https://github.com/allenlinsh/pytorch-handbook/blob/main/warmups.md#exercise-04

Reading: https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.log_softmax.html
         https://docs.pytorch.org/docs/stable/generated/torch.multinomial.html
"""

import torch


def observed_log_probs(logits: torch.Tensor, class_ids: torch.Tensor) -> torch.Tensor:
    """Return the natural log probability of the observed class in each row.

    logits is a nonempty CPU float32 or float64 tensor of shape (examples,
    classes). class_ids contains one valid int64 class index per example.
    Return shape (examples,), keep the logits' dtype, and keep gradients
    connected to logits. Handle large scores such as [1000., -1000.].
    Normalize each example separately. Leave both inputs unchanged.
    """
    raise NotImplementedError("Score the observed class in each row.")


def sample_classes(logits: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    """Draw one class index from each row's probabilities.

    logits follows the same contract as above. Return int64 on CPU with
    shape (examples,). Use and advance the supplied CPU generator. Leave
    the global generator and logits unchanged. A new generator with the
    same seed should repeat the draws for the same inputs and call order.
    """
    raise NotImplementedError("Draw one class per row using the supplied generator.")

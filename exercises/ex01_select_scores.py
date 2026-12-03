"""01 · Select one score per token

A token is one item in a sequence. Each possible token has an integer ID
starting at zero. At each position, a model gives one score to every possible
token. You know which token occurred and want to look up its score.

Predict the result and its shape. One example has score rows [4, 1, 9] and
[8, 7, 2]. Its two observed token IDs are [0, 2].

Check your prediction in warmups.md, Exercise 01, or open:
https://github.com/allenlinsh/pytorch-handbook/blob/main/warmups.md#exercise-01

Reading: https://docs.pytorch.org/tutorials/beginner/basics/tensorqs_tutorial.html
         https://docs.pytorch.org/docs/stable/generated/torch.gather.html
"""

import torch


def select_scores(scores: torch.Tensor, token_ids: torch.Tensor) -> torch.Tensor:
    """Look up each token's score in its own example and position.

    scores has shape (examples, positions, vocabulary). token_ids has shape
    (examples, positions). Each ID names a column in the corresponding score
    row. Return a tensor of shape (examples, positions) with the same dtype
    and device as scores. Preserve axes of length one or zero.

    Assume floating-point scores, a nonempty vocabulary, and valid int64 IDs
    on the same device as scores. Leave both inputs unchanged.
    """
    raise NotImplementedError("Look up one score per position")

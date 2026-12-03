"""02 · Which observations get equal weight?

A speech model gives one score per word. Sentences have different lengths,
so a batch reserves as many columns as the longest sentence. A Boolean mask
records which cells contain scores.

One sentence has scores [2, 4, 6]. Another has just [12]. Predict the mean
across all four words. Then average the words in each sentence and predict
the mean of the two sentence averages.

Check your prediction in warmups.md, Exercise 02, or open:
https://github.com/allenlinsh/pytorch-handbook/blob/main/warmups.md#exercise-02

Reading: https://docs.pytorch.org/docs/stable/generated/torch.sum.html
         https://docs.pytorch.org/docs/stable/generated/torch.Tensor.masked_fill.html
"""

import torch


def masked_means(
    values: torch.Tensor, valid: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (mean per word, mean per sentence) as two scalar tensors.

    Each input has shape (sentences, positions). A True cell in valid marks
    a finite score in values. Ignore every False cell, even if it holds NaN.
    A score of zero counts when valid is True.

    Give every valid word equal weight in the first mean. Give every
    nonempty sentence equal weight in the second. If the batch has no
    valid words, return two zeros. Keep the dtype and device of values
    and leave both inputs unchanged.

    Assume values is float32 or float64 and valid is a Boolean tensor on
    the same device with the same shape. Either dimension can be zero.
    """
    raise NotImplementedError("Compute the word and sentence averages.")

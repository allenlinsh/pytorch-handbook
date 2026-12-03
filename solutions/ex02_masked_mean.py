"""Worked solution for exercise 02."""

import torch


def masked_means(
    values: torch.Tensor, valid: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    row_sums = values.masked_fill(~valid, 0).sum(dim=1)
    row_counts = valid.sum(dim=1)

    word_mean = row_sums.sum() / row_counts.sum().clamp_min(1)
    row_means = row_sums / row_counts.clamp_min(1)
    nonempty_count = (row_counts > 0).sum()
    sentence_mean = row_means.sum() / nonempty_count.clamp_min(1)
    return word_mean, sentence_mean

"""Worked solution for exercise 01."""

import torch


def select_scores(scores: torch.Tensor, token_ids: torch.Tensor) -> torch.Tensor:
    # Each position requests one column from its own vocabulary row.
    columns = token_ids.unsqueeze(-1)
    chosen = scores.gather(dim=-1, index=columns)
    return chosen.squeeze(-1)

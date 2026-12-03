"""Worked solutions for exercise 04."""

import torch


def observed_log_probs(logits: torch.Tensor, class_ids: torch.Tensor) -> torch.Tensor:
    log_probabilities = logits.log_softmax(dim=1)
    return log_probabilities.gather(1, class_ids.unsqueeze(1)).squeeze(1)


def sample_classes(logits: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    probabilities = logits.softmax(dim=1)
    draws = torch.multinomial(probabilities, num_samples=1, generator=generator)
    return draws.squeeze(1)

"""A checkpoint for a fixed-order training run on CPU."""

import torch


def save_checkpoint(path, model, optimizer, next_batch):
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "next_batch": next_batch,
        },
        path,
    )


def restore_checkpoint(path, model, optimizer):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(saved["model"])
    optimizer.load_state_dict(saved["optimizer"])
    return saved["next_batch"]

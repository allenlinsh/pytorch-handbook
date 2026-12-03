"""06 · Resume a training run

A training run stops immediately after an optimizer step. Capture enough
information in a local file to make its next update after restart match the
uninterrupted run. The batches are fixed and always read in the same order.

Predict the next weight. SGD stores a momentum buffer of 4 for a weight of 2.
The next gradient is zero, momentum is 0.5, and the learning rate is 0.25.
The next buffer equals 0.5 times the old buffer plus the new gradient.
What weight do you expect with the saved buffer? What if only the weight was
restored? If batches 0 and 1 are complete, which batch should run next?

Check your prediction in warmups.md, Exercise 06, or open:
https://github.com/allenlinsh/pytorch-handbook/blob/main/warmups.md#exercise-06

Reading: https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html
"""


def save_checkpoint(path, model, optimizer, next_batch):
    """Save model state, optimizer state, and the next batch index to path.

    next_batch is a zero-based integer. It can be zero before any update or
    the number of batches after the final update. Use PyTorch serialization.
    Save immediately so later training cannot change the file. The caller
    supplies a CPU model and its SGD optimizer. The parent directory exists.
    """
    raise NotImplementedError("Save the training state and batch position")


def restore_checkpoint(path, model, optimizer):
    """Restore into the supplied objects and return the saved next_batch index.

    The caller constructs the same model architecture and an SGD optimizer
    attached to it, with the same parameter groups in the same order. Restore
    the saved optimizer settings as well as its momentum buffers. The checkpoint
    is a trusted local file from save_checkpoint. Run entirely on CPU.
    """
    raise NotImplementedError("Restore the training state and return the next batch index")

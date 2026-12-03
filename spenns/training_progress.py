from __future__ import annotations


def should_update_progress_postfix(epoch: int, total_epochs: int, interval: int = 100) -> bool:
    epoch = int(epoch)
    total_epochs = int(total_epochs)
    interval = int(interval)

    if total_epochs < 1:
        raise ValueError(f"total_epochs must be >= 1. Got {total_epochs}.")
    if interval < 1:
        raise ValueError(f"interval must be >= 1. Got {interval}.")
    if epoch < 0 or epoch >= total_epochs:
        raise ValueError(
            f"epoch must be in [0, total_epochs). Got epoch={epoch}, total_epochs={total_epochs}."
        )

    return epoch == 0 or (epoch + 1) % interval == 0 or epoch == total_epochs - 1

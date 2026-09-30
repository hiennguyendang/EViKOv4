"""Shared early-stopping policy for supervised training loops."""


DEFAULT_PATIENCE = 10
DEFAULT_MIN_EPOCHS_BEFORE_EARLY_STOP = 25


def should_early_stop(
    current_epoch: int,
    stale_epochs: int,
    patience: int = DEFAULT_PATIENCE,
    min_epochs_before_early_stop: int = DEFAULT_MIN_EPOCHS_BEFORE_EARLY_STOP,
) -> bool:
    """Return whether patience is exhausted after the minimum epoch.

    ``current_epoch`` is one-based. Callers reset ``stale_epochs`` to zero
    whenever the selected validation metric improves.
    """

    if current_epoch < 1:
        raise ValueError("current_epoch must be one-based and >= 1")
    if stale_epochs < 0:
        raise ValueError("stale_epochs cannot be negative")
    if patience < 1:
        raise ValueError("patience must be >= 1")
    if min_epochs_before_early_stop < 1:
        raise ValueError("min_epochs_before_early_stop must be >= 1")
    return (
        current_epoch >= min_epochs_before_early_stop
        and stale_epochs >= patience
    )

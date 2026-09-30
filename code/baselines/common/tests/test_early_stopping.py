from baselines.common.early_stopping import should_early_stop


def test_patience_does_not_stop_before_epoch_25():
    assert not should_early_stop(current_epoch=19, stale_epochs=10)
    assert not should_early_stop(current_epoch=24, stale_epochs=15)
    assert should_early_stop(current_epoch=25, stale_epochs=16)


def test_improvement_resets_patience_and_respects_30_epoch_horizon():
    # A new best at E22 resets stale_epochs. With no further best, E30 has
    # only eight stale epochs, so the 30-epoch scheduled horizon completes.
    assert not should_early_stop(current_epoch=22, stale_epochs=0)
    assert not should_early_stop(current_epoch=30, stale_epochs=8)
    assert should_early_stop(current_epoch=32, stale_epochs=10)

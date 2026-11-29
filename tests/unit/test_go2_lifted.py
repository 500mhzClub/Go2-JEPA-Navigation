"""P117 (M4 Go2): unit tests for label-free moving-slot weighting and unit-cluster bootstrap R²/slope."""
import numpy as np

from go2nav.eval.go2_lifted import _unit_bootstrap_r2_slope
from go2nav.training.go2_lifted import causal_history_valid, forward_continuity, label_free_slot_weights


def test_label_free_slot_weights_separates_movers_static_and_glitches():
    starts = np.array([0, 12], np.int64)
    pos = np.zeros((12, 3, 2), np.float32)
    valid = np.ones((12, 3), bool)
    # Slot 0: moves cleanly at 0.25 m/s (0.10 m per 4 frames)
    pos[:, 0, 0] = np.arange(12)*.025
    # Slot 1: completely static wall
    pos[:, 1, 0] = 2.
    # Slot 2: huge single-frame range glitch (3.0 m jump > move_max=0.25 m)
    pos[4:, 2, 0] = 3.
    valid[10:, 1] = False

    w = label_free_slot_weights(starts, pos, valid, static_weight=.15, move_min=.04, move_max=.25)
    assert np.allclose(w[:, 0], 1.)
    assert np.allclose(w[:10, 1], .15) and np.allclose(w[10:, 1], 0.)
    assert np.allclose(w[:, 2], .15)


def test_causal_history_and_forward_continuity_drop_rebinding_jumps():
    import torch
    pos = torch.zeros(1, 8, 2, 2)
    valid = torch.ones(1, 8, 2, dtype=torch.bool)
    # Slot 0: smooth track (0.1 m/step) throughout
    pos[0, :, 0, 0] = torch.arange(8)*.1
    # Slot 1: jumped 2.0 m between frame 1 and 2 (pre-t0 rebind) and 2.0 m between frame 5 and 6 (post-t0 rebind)
    pos[0, :2, 1, 0] = 5.
    pos[0, 2:6, 1, 0] = torch.arange(4)*.1
    pos[0, 6:, 1, 0] = 3.
    hv = causal_history_valid(pos[:, :4], valid[:, :4], max_step_m=.25)
    assert hv[0, :, 0].all()
    assert hv[0, 0, 1].item() is False and hv[0, 1, 1].item() is False
    assert hv[0, 2, 1].item() is True and hv[0, 3, 1].item() is True
    fc = forward_continuity(pos, valid, t0=3, max_step_m=.25)
    assert fc[0, 3:, 0].all()
    assert fc[0, 4, 1].item() is True and fc[0, 5, 1].item() is True
    assert fc[0, 6, 1].item() is False and fc[0, 7, 1].item() is False


def test_unit_bootstrap_r2_slope_exact_on_perfect_and_zero_predictions():
    rng = np.random.default_rng(0)
    true = rng.normal(size=(40, 2))
    units = np.repeat(np.arange(10), 4)
    perfect = _unit_bootstrap_r2_slope(true, true, units, n_boot=200)
    zero = _unit_bootstrap_r2_slope(np.zeros_like(true), true, units, n_boot=200)
    assert perfect['r2']['value'] == 1.0 and perfect['slope']['value'] == 1.0
    assert zero['r2']['value'] == 0.0 and zero['slope']['value'] == 0.0

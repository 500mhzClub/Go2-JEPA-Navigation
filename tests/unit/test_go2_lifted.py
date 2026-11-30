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


def test_lifted_planner_model_modes_and_shapes(tmp_path):
    import torch
    from go2nav.models.lifted_world import LiftedWorldConfig, LiftedWorldModel
    from go2nav.planning.sampling import make_model

    torch.manual_seed(0)
    cfg = LiftedWorldConfig(slot_dim=128, use_vectors=False, slots=6, history=4, latent=32, depth=2, heads=2,
                            head_dim=16, mlp=64, scale_px=4., step_px=.15, reach_px=1.2, cutoff_near=1.6,
                            cutoff_far=2.2)
    m = LiftedWorldModel(cfg)
    torch.nn.init.normal_(m.interaction[-1].weight, std=.1)
    ckpt = tmp_path/'world.pt'
    torch.save(dict(model=m.state_dict(), config=cfg.to_dict(), step=1), ckpt)

    for spec in (f'lifted:{ckpt}', f'lifted_mean:{ckpt}', f'lifted_off:{ckpt}'):
        pm = make_model(spec)
        # Seed synthetic history frames directly (slot 0 present near robot, others absent)
        for t in range(16):
            xy_s = np.full((6, 2), np.nan, np.float32)
            xy_s[0] = [0.8, 0.0]
            seen = np.array([True, False, False, False, False, False])
            ids = np.array([0, -1, -1, -1, -1, -1], np.int32)
            pm.frames.append(dict(xy=xy_s, seen=seen, id=ids, velocity=np.zeros((6, 2), np.float32),
                                  pose=np.array([0., 0., 0.], np.float32)))
        r_xy = np.zeros((3, 16, 2), np.float64)
        r_xy[1, :, 0] = np.linspace(0., .4, 16)
        r_xy[2, :, 0] = np.linspace(0., -.4, 16)
        r_yaw = np.zeros((3, 16), np.float64)
        out = pm.walkers({}, r_xy, r_yaw, np.full(3, 16))
        assert out.shape == (3, 16, 6, 2)
        assert np.all(out[:, :, 1:] == 1e3)
        if spec.startswith('lifted_mean:') or spec.startswith('lifted_off:'):
            assert np.allclose(out[0, :, 0], out[1, :, 0], atol=1e-5)
            assert np.allclose(out[0, :, 0], out[2, :, 0], atol=1e-5)
        else:
            assert not np.allclose(out[1, :, 0], out[2, :, 0], atol=1e-5)
            # Also check exactness of the near-tape fast path when one tape stays far (> cutoff_far)
            r_mix = np.zeros((2, 16, 2), np.float64)
            r_mix[0, :, 0] = 0.0                                    # near (0.8 m < 2.2 m)
            r_mix[1, :, 0] = -5.0                                   # far (5.8 m > 2.2 m)
            out_mix = pm.walkers({}, r_mix, np.zeros((2, 16)), np.full(2, 16))
            assert np.allclose(out_mix[0, :, 0], out[0, :, 0], atol=1e-5)

            # SO(2) bearing alignment: a walker behind (-0.8, 0) rotated 180 deg matches (+0.8, 0) in front!
            pm_back = make_model(spec)
            for t in range(16):
                xy_s = np.full((6, 2), np.nan, np.float32)
                xy_s[0] = [-0.8, 0.0]
                pm_back.frames.append(dict(xy=xy_s, seen=np.array([True, False, False, False, False, False]),
                                           id=np.array([0, -1, -1, -1, -1, -1], np.int32),
                                           velocity=np.zeros((6, 2), np.float32),
                                           pose=np.array([0., 0., 0.], np.float32)))
            out_b = pm_back.walkers({}, -r_xy, np.zeros((3, 16)), np.full(3, 16))
            assert np.allclose(out_b[:, :, 0], -out[:, :, 0], atol=1e-4)


def test_add_radial_range_noise_preserves_bearing_and_is_deterministic():
    from go2nav.training.go2_lifted import add_radial_range_noise, noise_max_step

    pose = np.array([[1., -2., .3], [2., 0., -.5]], np.float32)
    pos_w = np.array([[[3., -1.], [1., 1.]], [[4., 2.], [0., 0.]]], np.float32)
    valid = np.array([[True, False], [True, True]], bool)
    assert np.array_equal(add_radial_range_noise(pos_w, pose, valid, 0., seed=7), pos_w)
    a = add_radial_range_noise(pos_w, pose, valid, .10, seed=7)
    b = add_radial_range_noise(pos_w, pose, valid, .10, seed=7)
    assert np.array_equal(a, b)
    assert np.array_equal(a[0, 1], pos_w[0, 1])                                     # invalid slot untouched
    # Bearing from camera origin must be preserved identically for valid slots
    d_clean = pos_w - pose[:, None, :2]
    d_noisy = a - pose[:, None, :2]
    for t, k in ((0, 0), (1, 0), (1, 1)):
        ang_c = np.arctan2(d_clean[t, k, 1], d_clean[t, k, 0])
        ang_n = np.arctan2(d_noisy[t, k, 1], d_noisy[t, k, 0])
        assert abs(ang_c - ang_n) < 1e-5
    assert noise_max_step(0.) == .25 and noise_max_step(.10) > .60

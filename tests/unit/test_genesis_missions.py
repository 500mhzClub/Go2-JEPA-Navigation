"""Unit tests for P120 aligned Genesis mission harness helpers and M5 patch projection."""
from types import SimpleNamespace

import numpy as np

from go2nav.eval.genesis_missions import _contact_exit
from go2nav.eval.m5_go2_probe import _walker_patch_masks
from go2nav.eval.residual_reuse_bench import _summarize


def _session(disallowed, walkers_xy=(), base_xy=(0.0, 0.0)):
    walkers = [SimpleNamespace(xy=np.array(xy, float)) for xy in walkers_xy]
    return SimpleNamespace(
        contact_events=[{'disallowed_contacts': disallowed}] if disallowed is not None else [],
        obstacles=SimpleNamespace(walkers=walkers) if walkers_xy else None,
        base_xy=np.array(base_xy, float),
    )


def test_contact_exit_attributes_walker_and_wall_cleanly():
    assert _contact_exit(_session([{'object': 'obstacle_0'}]), 'DISALLOWED_CONTACT') == 'contact_walker'
    assert _contact_exit(_session([{'other_object': 'maze_wall_3'}]), 'DISALLOWED_CONTACT') == 'contact_wall'
    # Proximity fallback when contact object name is generic
    assert _contact_exit(_session([{'object': 'body_7'}], walkers_xy=[(0.4, 0.0)]), 'DISALLOWED_CONTACT') == 'contact_walker'
    assert _contact_exit(_session([{'object': 'body_7'}], walkers_xy=[(2.5, 0.0)]), 'DISALLOWED_CONTACT') == 'contact_wall'
    assert _contact_exit(_session(None), 'FALLEN') == 'stop_fallen'


def test_m5_walker_patch_masks_projects_in_view_and_rejects_behind():
    geom = SimpleNamespace(visible=lambda a, b: True)
    pose = np.array([0.0, 0.0, 0.35, 1.0, 0.0, 0.0, 0.0], float)  # facing +x
    # Walker 2.0 m directly ahead -> centered horizontally in 16x16 grid
    masks = _walker_patch_masks(pose, np.array([[2.0, 0.0]], float), geom, 16, 16)
    assert len(masks) == 1
    wk, mask, dist = masks[0]
    assert wk == 0 and mask.shape == (16, 16) and mask.any() and abs(dist - (2.0 - 0.326)) < 1e-3
    cols = np.where(mask.any(0))[0]
    assert 6 <= cols.mean() <= 9
    # Walker behind camera -> ignored
    assert _walker_patch_masks(pose, np.array([[-2.0, 0.0]], float), geom, 16, 16) == []


def test_residual_reuse_identity_and_exact_contrast_recovery():
    # Exogenous disturbance d cancels identically in RR when model predicts exact action contrast tau
    rng = np.random.default_rng(7)
    n = 40
    y_t0 = np.zeros((n, 2))
    d_exo = rng.normal(0.0, 0.5, (n, 2))
    tau = rng.normal(0.0, 0.3, (n, 2))
    y_a = y_t0 + d_exo
    y_ap = y_t0 + d_exo + tau
    mu_a = y_t0.copy()
    mu_ap = y_t0 + tau
    units = np.arange(n) % 5
    res = _summarize(y_a, y_ap, y_t0, mu_a, mu_ap, units)
    assert res['rr']['median_m'] < 1e-6
    assert res['rr']['disp_r2']['value'] == 1.0
    assert res['rr']['tau_r2']['value'] == 1.0
    assert res['prosp']['median_m'] > 0.2  # prospective still faces exogenous noise d_exo


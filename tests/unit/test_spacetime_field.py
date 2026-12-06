"""Unit tests for Self-Supervised Spacetime Dynamic Occupancy Belief Field (`SpacetimeDynamicField`)."""
import torch

from go2nav.models.spacetime_field import SpacetimeDynamicField, SpacetimeFieldConfig


def test_spacetime_field_shapes_mask_isolation_and_grad():
    torch.manual_seed(0)
    cfg = SpacetimeFieldConfig(
        z_dim=32, n_sectors=12, n_hist=6, d_model=64, n_heads=4, n_enc_layers=2, n_dec_layers=2,
    )
    m = SpacetimeDynamicField(cfg).eval()
    b, h, s, d, q = 2, 6, 12, 32, 20
    hz = torch.randn(b, h, s, d)
    hxy = torch.randn(b, h, 2)
    hyaw = torch.randn(b, h)
    hage = torch.linspace(2.0, 0.0, h)[None].expand(b, -1)
    hmask = torch.ones(b, h, dtype=torch.bool)
    hmask[:, :2] = False
    qxy = torch.randn(b, q, 2) * 2.0
    qdt = torch.rand(b, q) * 6.4

    o1 = m(hz, hxy, hyaw, hage, qxy, qdt, hist_mask=hmask)
    assert o1['occ_logit'].shape == (b, q)
    assert o1['soft_logit'].shape == (b, q)
    assert o1['clear_m'].shape == (b, q)
    assert float(o1['clear_m'].min()) >= 0.0 and float(o1['clear_m'].max()) <= cfg.max_clear_m

    # Strict mask isolation: corrupting padded history frames has ZERO effect on outputs
    hz2, hxy2 = hz.clone(), hxy.clone()
    hz2[:, :2] = 99.0
    hxy2[:, :2] = -99.0
    o2 = m(hz2, hxy2, hyaw, hage, qxy, qdt, hist_mask=hmask)
    assert torch.allclose(o1['occ_logit'], o2['occ_logit'], atol=1e-5)
    assert torch.allclose(o1['clear_m'], o2['clear_m'], atol=1e-5)

    # Full gradient flow across every parameter
    m.train()
    o3 = m(hz, hxy, hyaw, hage, qxy, qdt, hist_mask=hmask)
    (o3['occ_logit'].mean() + o3['soft_logit'].mean() + o3['clear_m'].mean()).backward()
    grads = [p.grad.abs().sum().item() for p in m.parameters() if p.grad is not None]
    assert len(grads) == sum(1 for _ in m.parameters())
    assert min(grads) > 0.0


def test_elm_planner_spacetime_risk_and_geodesic_sealing():
    import numpy as np
    from go2nav.planning.elm_hjepa import ELMHJEPAPlanner

    class _SpacetimeCorridorStub:
        st_field = object()
        frames_buf = [{}]

        def total_risk(self, xy, yaw, start_xy=None, start_yaw=None):
            z = np.zeros(xy.shape[:2], dtype=np.float64)
            return z, z, np.full_like(z, 2.0), np.zeros(xy.shape[:2], dtype=bool)

        def belief_value(self, cur_xy, cur_yaw, target_xy, query_xy):
            # Horizontal corridor y in [-0.4, 0.4] with a side bay at x in [-0.4, 0.4], y in [0.4, 1.4]
            in_corr = (np.abs(query_xy[:, 1]) <= 0.4) & (query_xy[:, 0] >= -2.0) & (query_xy[:, 0] <= 2.4)
            in_bay = (query_xy[:, 0] >= -0.4) & (query_xy[:, 0] <= 0.4) & (query_xy[:, 1] >= 0.4) & (query_xy[:, 1] <= 1.4)
            pw = np.where(in_corr | in_bay, 0.02, 0.98).astype(np.float32)
            v = np.linalg.norm(query_xy - target_xy[None], axis=-1).astype(np.float32)
            return v, pw

        def spacetime_risk(self, cur_xy, cur_yaw, query_xy, query_dt):
            # Rude walker moves linearly from x=2.2 to x=0.6 over dt=0..6.4s along y=0 (radius 0.45 m)
            wx = 2.2 - 0.25 * query_dt
            dist = np.sqrt((query_xy[:, 0] - wx) ** 2 + query_xy[:, 1] ** 2)
            p_occ = np.where(dist < 0.45, 0.95, 0.01).astype(np.float32)
            p_soft = np.where(dist < 0.60, 0.95, 0.02).astype(np.float32)
            return p_occ, p_soft, np.clip(dist, 0.0, 3.0).astype(np.float32)

    planner = ELMHJEPAPlanner(horizon_s=6.4, seed=0, model=_SpacetimeCorridorStub())
    snap = dict(xy=np.array([0.0, 0.0]), yaw=0.0, executed=np.zeros(3))
    target = np.array([2.2, 0.0])
    # Populate _last_nbf via proposals()
    _, _ = planner.proposals(snap, target)
    # Tape 0: drive straight into the approaching walker at x=0.6..2.0
    # Tape 1: hold at (0, 0) -> walker reaches x=0.6 at t=6.4s and SEALS the corridor to x=2.2!
    req = np.zeros((2, 64, 3), dtype=np.float32)
    req[0, :, 0] = 0.35
    total, terms = planner.costs(snap, target, req)
    assert bool(terms['breached'][0])          # spacetime risk catches collision along corridor!
    assert not bool(terms['breached'][1])      # hold is collision-free...
    assert bool(terms['sealed'][1])            # ...AND geodesic sealing at t=6.4s marks hold SEALED!

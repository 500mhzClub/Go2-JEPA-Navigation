"""Unit tests for Multimodal `RGB + 360° LiDAR` Spatial JEPA and 360° polar multi-walker decoding."""
import numpy as np
import torch

from go2nav.models.mm_spatial_jepa import (
    MultiModalJEPAConfig,
    MultiModalSpatialJEPA,
    mm_cf_branch_losses,
    mm_episode_losses,
    sectorize_lidar,
)
from go2nav.training.go2_mm_jepa import Polar360WalkerProbe, decode_polar360_peaks


def test_lidar_sectorize_and_mm_jepa_modes():
    rm = np.full((3, 720), 2.5, dtype=np.float32)
    rv = np.ones((3, 720), dtype=bool)
    sec = sectorize_lidar(rm, rv, n_sectors=36)
    assert sec.shape == (3, 36, 44)
    assert np.isfinite(sec).all()

    torch.manual_seed(0)
    for ov in [
        dict(use_cam=True, use_lidar=True, global_pool=False),
        dict(use_cam=True, use_lidar=True, global_pool=True),
        dict(use_cam=False, use_lidar=True, global_pool=False),
    ]:
        cfg = MultiModalJEPAConfig(
            cam_dim=32, cam_h=2, cam_w=4, lidar_dim=44, lidar_sectors=12,
            latent_dim=24, pred_dim=32, history=4, depth=2, heads=2, head_dim=16, mlp_dim=64, rel_rank=8,
            **ov,
        )
        m = MultiModalSpatialJEPA(cfg)
        xc = torch.randn(2, 8, 8, 32)
        xl = torch.randn(2, 8, 12, 44)
        a = torch.randn(2, 7, 3) * 0.1
        terms = mm_episode_losses(m, xc, xl, a, rollout_steps=4)
        assert torch.isfinite(terms['world']).item()
        terms['world'].backward()
        m.update_ema()
        z_h = m.encode(xc[:, :4] if cfg.use_cam else None, xl[:, :4] if cfg.use_lidar else None)
        ro = m.rollout_latent(z_h, a, 4).detach()
        assert ro.shape == (2, 4, cfg.tokens, 24)
        assert abs(float(ro.square().mean()) - 1.0) < 0.05


def test_polar360_probe_and_peak_decoder():
    probe = Polar360WalkerProbe(n_tok=20, d_z=24, n_sectors=36, hidden=32)
    z = torch.randn(2, 4, 20, 24)
    lg, pd, pa = probe(z)
    assert lg.shape == (2, 4, 36)
    assert pd.shape == (2, 4, 36)
    assert pa.shape == (2, 4, 36)

    prob = np.zeros(36, dtype=np.float32)
    dist = np.full(36, 2.0, dtype=np.float32)
    daz = np.zeros(36, dtype=np.float32)
    prob[0] = 0.9   # behind (-pi)
    prob[18] = 0.85 # ahead (0 rad)
    pts = decode_polar360_peaks(prob, dist, daz, thresh=0.5, max_walkers=4)
    assert pts.shape == (2, 2)
    # Check both peaks decoded at ~2.0 m radius on opposite sides
    assert abs(np.linalg.norm(pts[0]) - 2.0) < 0.05
    assert abs(np.linalg.norm(pts[1]) - 2.0) < 0.05
    assert np.dot(pts[0], pts[1]) < -3.0


def test_clearance360_readout_and_expected_risk_costs():
    from go2nav.planning.sampling import Planner
    from go2nav.training.go2_mm_jepa import Clearance360Readout

    ro = Clearance360Readout(n_tok=20, d_z=24)
    g, lb, ls = ro(torch.randn(2, 4, 20, 24))
    assert g.shape == (2, 4) and lb.shape == (2, 4) and ls.shape == (2, 4)
    assert float(g.min()) >= 0.0

    # Verify expected_risk_costs decisively prefers a safe tape over a high-risk tape
    class _DummyFields:
        def value(self, _field, pts):
            return np.full(len(pts), 2.0, dtype=float)
        def static(self, _target):
            return None

    p = object.__new__(Planner)
    p.fields = _DummyFields()
    p.arrive_m = 0.03
    p.walker_price = None
    xy = np.zeros((2, 32, 2), dtype=float)
    xy[0, :, 0] = np.linspace(0.0, 1.0, 32)   # tape 0: charges forward toward walker
    xy[1, :, 0] = np.linspace(0.0, -0.5, 32)  # tape 1: retreats safely
    yaw = np.zeros((2, 32), dtype=float)
    walls = np.full((2, 32), 0.5, dtype=float)
    pb = np.zeros((2, 32), dtype=float)
    pb[0, 4:] = 0.70                          # tape 0 high breach risk
    pb[1, 4:] = 0.05                          # tape 1 low breach risk
    ps = np.where(pb > 0.2, 0.9, 0.1)
    gp = np.where(pb > 0.2, 0.15, 1.2)
    total, terms = p.expected_risk_costs({}, np.array([5.0, 0.0]), xy, yaw, walls, pb, ps, gp)
    assert total[1] + 100.0 < total[0]
    assert bool(terms['breached'][0]) and not bool(terms['breached'][1])


def test_mm_cf_branch_losses_pure_latent():
    torch.manual_seed(0)
    cfg = MultiModalJEPAConfig(
        use_cam=False, use_lidar=True, lidar_dim=44, lidar_sectors=12,
        latent_dim=24, pred_dim=32, history=4, depth=2, heads=2, head_dim=16, mlp_dim=64, rel_rank=8,
    )
    m = MultiModalSpatialJEPA(cfg)
    xl_h = torch.randn(2, 4, 12, 44)
    xl_f = torch.randn(2, 3, 4, 12, 44)
    act = torch.randn(2, 3, 7, 3) * 0.1
    terms = mm_cf_branch_losses(m, xl_h, xl_f, act, cf_weight=1.5)
    assert torch.isfinite(terms['world']).item()
    assert float(terms['cf'].detach()) > 0.0
    terms['world'].backward()
    m.update_ema()

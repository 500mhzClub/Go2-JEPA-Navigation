"""Unit tests for Pure-Latent 2- and 3-Level Spatial H-JEPA, TerminalSealedReadout, and expected-risk planning."""
import math
import numpy as np
import torch

from go2nav.models.spatial_hjepa import (
    SpatialHJEPA,
    SpatialHJEPAConfig,
    compose_body_odometry,
    hjepa_joint_step_losses,
)
from go2nav.planning.sampling import Planner
from go2nav.training.go2_spatial_hjepa import TerminalSealedReadout


def test_compose_body_odometry():
    # 4 steps of 0.25 m straight forward -> net (1.0, 0.0, 0.0)
    a_fwd = torch.tensor([[0.25, 0.0, 0.0]] * 4)
    net = compose_body_odometry(a_fwd)
    assert torch.allclose(net, torch.tensor([1.0, 0.0, 0.0]), atol=1e-5)

    # 4 pure rotations of pi/8 -> net yaw = pi/2
    a_turn = torch.tensor([[0.0, 0.0, math.pi / 8.0]] * 4)
    net_t = compose_body_odometry(a_turn)
    assert abs(float(net_t[2]) - math.pi / 2.0) < 1e-5


def test_spatial_hjepa_2level_and_3level_losses_and_ema():
    torch.manual_seed(0)
    for use_l3 in (False, True):
        cfg = SpatialHJEPAConfig(
            lidar_sectors=12, lidar_dim=44, z_dim=24,
            l1_pred_dim=32, l1_depth=2, l1_heads=2, l1_head_dim=16, l1_mlp_dim=64,
            l2_pred_dim=32, l2_depth=2, l2_heads=2, l2_head_dim=16, l2_mlp_dim=64,
            l3_pred_dim=32, l3_depth=2, l3_heads=2, l3_head_dim=16, l3_mlp_dim=64,
            rel_rank=8, use_l3=use_l3,
        )
        cfg2 = SpatialHJEPAConfig.from_dict(cfg.to_dict())
        assert cfg2.use_l3 == use_l3
        m = SpatialHJEPA(cfg)

        b, k = 2, 3
        r_xl1 = torch.randn(b, 8, 12, 44)      # 4 hist + 4 fut
        r_a1 = torch.randn(b, 7, 3) * 0.1
        r_xl2 = torch.randn(b, 6, 12, 44)      # 2 ctx + 4 fut
        r_a2 = torch.randn(b, 20, 3) * 0.1     # 5 L2 steps * stride 4

        cf_h1 = torch.randn(b, 4, 12, 44)
        cf_f1 = torch.randn(b, k, 4, 12, 44)
        cf_a1 = torch.randn(b, k, 7, 3) * 0.1
        cf_h2 = torch.randn(b, 2, 12, 44)
        cf_f2 = torch.randn(b, k, 4, 12, 44)
        cf_a2 = torch.randn(b, k, 20, 3) * 0.1

        if use_l3:
            r_xl3 = torch.randn(b, 4, 12, 44)  # 2 ctx + 2 fut
            r_a3 = torch.randn(b, 48, 3) * 0.1 # 3 L3 steps * 16
            cf_h3 = torch.randn(b, 2, 12, 44)
            cf_f3 = torch.randn(b, k, 2, 12, 44)
            cf_a3 = torch.randn(b, k, 48, 3) * 0.1
        else:
            r_xl3 = r_a3 = cf_h3 = cf_f3 = cf_a3 = None

        terms = hjepa_joint_step_losses(
            m, r_xl1, r_a1, r_xl2, r_a2, cf_h1, cf_f1, cf_a1, cf_h2, cf_f2, cf_a2,
            r_xl_l3=r_xl3, r_a_l3=r_a3, cf_hist_l3=cf_h3, cf_fut_l3=cf_f3, cf_a_l3=cf_a3,
            l1_steps=4, l2_steps=4, l3_steps=2,
        )
        assert torch.isfinite(terms['world']).item()
        if use_l3:
            assert 'l3_cf' in terms and float(terms['l3_cf'].detach()) > 0.0
        terms['world'].backward()
        m.update_ema()

        z2 = m.encode_l2(r_xl2[:, :2]).detach()
        assert abs(float(z2.square().mean()) - 1.0) < 0.05


def test_terminal_sealed_readout_and_standoff_breaking():
    net = TerminalSealedReadout(n_tok=12, d_z=24)
    z = torch.randn(2, 4, 12, 24)
    gd = torch.randn(2, 4, 3)
    sl, ex = net(z, gd)
    assert sl.shape == (2, 4) and ex.shape == (2, 4)
    assert float(ex.detach().min()) >= 0.0

    class _DummyFields:
        def value(self, _field, pts):
            # Tape 1 backed up 1.5 m farther from goal than tape 0 (hold)
            return np.array([5.0, 6.5], dtype=float)
        def static(self, _target):
            return None

    p = object.__new__(Planner)
    p.fields = _DummyFields()
    p.arrive_m = 0.03
    p.walker_price = 80.0
    xy = np.zeros((2, 64, 2), dtype=float)
    yaw = np.zeros((2, 64), dtype=float)
    walls = np.full((2, 64), 0.5, dtype=float)
    pb = np.full((2, 64), 0.02, dtype=float)
    ps = np.full((2, 64), 0.10, dtype=float)
    gp = np.full((2, 64), 1.0, dtype=float)
    # Tape 0 (hold): sealed (p_sealed=0.90); Tape 1 (side-cell backup): unsealed (p_sealed=0.05)
    p_sealed = np.array([0.90, 0.05])
    excess_m = np.array([6.0, 0.2])
    total, terms = p.expected_risk_costs({}, np.array([5.0, 0.0]), xy, yaw, walls, pb, ps, gp,
                                         p_sealed=p_sealed, excess_m=excess_m)
    assert total[1] + 80.0 < total[0]
    assert bool(terms['sealed'][0]) and not bool(terms['sealed'][1])


def test_l1_grad_isolation_and_circular_motion_sharpening():
    torch.manual_seed(7)
    # 1. Exact stop-gradient (l1_grad_scale=0.0) blocks L2/L3 gradients from E1; 0.2 scales them by 0.2x
    x = torch.randn(2, 2, 12, 44)
    tgt_dir = torch.randn(2, 2, 12, 24)
    grads = {}
    for gs in (0.0, 0.2, 1.0):
        torch.manual_seed(11)
        cfg = SpatialHJEPAConfig(
            lidar_sectors=12, lidar_dim=44, z_dim=24,
            l1_pred_dim=32, l1_depth=1, l1_heads=2, l1_head_dim=16, l1_mlp_dim=64,
            l2_pred_dim=32, l2_depth=1, l2_heads=2, l2_head_dim=16, l2_mlp_dim=64,
            l3_pred_dim=32, l3_depth=1, l3_heads=2, l3_head_dim=16, l3_mlp_dim=64,
            rel_rank=8, use_l3=True, l1_grad_scale=gs,
        )
        m = SpatialHJEPA(cfg)
        loss = (m.encode_l3(x) * tgt_dir).mean()
        loss.backward()
        g = m.l1.encoder.lid_enc.net[0].weight.grad
        grads[gs] = 0.0 if g is None else float(g.norm())
    assert grads[0.0] == 0.0
    assert grads[1.0] > 1e-4
    assert abs(grads[0.2] / grads[1.0] - 0.2) < 1e-4

    # 2. CircularLiDAREncoder exact 360-deg shift equivariance + single-frame/multi-frame consistency
    cfg_m = SpatialHJEPAConfig(
        lidar_sectors=12, lidar_dim=44, z_dim=24,
        l1_pred_dim=32, l1_depth=2, l1_heads=2, l1_head_dim=16, l1_mlp_dim=64,
        l2_pred_dim=32, l2_depth=2, l2_heads=2, l2_head_dim=16, l2_mlp_dim=64,
        l3_pred_dim=32, l3_depth=2, l3_heads=2, l3_head_dim=16, l3_mlp_dim=64,
        rel_rank=8, use_l3=True, l1_grad_scale=0.0,
        lidar_circ_conv=True, l1_innov_weight=2.0, l1_vel_weight=0.5,
    )
    mm = SpatialHJEPA(cfg_m)
    z_a = mm.encode_l1(x)
    z_rolled = mm.encode_l1(torch.roll(x, shifts=3, dims=-2))
    assert torch.allclose(z_rolled, torch.roll(z_a, shifts=3, dims=-2), atol=1e-5)
    # Single-frame (T=1, as in planner observe()) matches slice of multi-frame encoding
    assert torch.allclose(mm.encode_l1(x[:, :1]), z_a[:, :1], atol=1e-5)

    # 3. Combined Avenue 2 + Avenue 3 full 3-level step loss & backward pass
    b, k = 2, 3
    terms = hjepa_joint_step_losses(
        mm,
        torch.randn(b, 8, 12, 44), torch.randn(b, 7, 3) * 0.1,
        torch.randn(b, 6, 12, 44), torch.randn(b, 20, 3) * 0.1,
        torch.randn(b, 4, 12, 44), torch.randn(b, k, 4, 12, 44), torch.randn(b, k, 7, 3) * 0.1,
        torch.randn(b, 2, 12, 44), torch.randn(b, k, 4, 12, 44), torch.randn(b, k, 20, 3) * 0.1,
        r_xl_l3=torch.randn(b, 4, 12, 44), r_a_l3=torch.randn(b, 48, 3) * 0.1,
        cf_hist_l3=torch.randn(b, 2, 12, 44), cf_fut_l3=torch.randn(b, k, 2, 12, 44),
        cf_a_l3=torch.randn(b, k, 48, 3) * 0.1,
        l1_steps=4, l2_steps=4, l3_steps=2,
    )
    assert torch.isfinite(terms['world']).item() and float(terms['l1_vel'].detach()) > 0.0
    terms['world'].backward()
    mm.update_ema()

"""Unit tests for `SpatialJEPA` (learned encoder, EMA, SIGReg, action-relative bias, global pool)."""
import torch

from go2nav.models.spatial_jepa import SpatialJEPA, SpatialJEPAConfig, cf_branch_losses, episode_losses


def test_spatial_jepa_learned_ema_and_cf_branch():
    cfg = SpatialJEPAConfig(
        feature_dim=32, grid=4, latent_dim=24, pred_dim=32, history=4, depth=2, heads=2,
        head_dim=16, mlp_dim=64, rel_rank=8, action_dim=3, use_learned_encoder=True,
        use_ema=True, sigreg_weight=0.05, use_action_rel_bias=True, cf_loss_weight=2.0,
    )
    m = SpatialJEPA(cfg)
    m.set_action_stats([0.0, 0.0, 0.0], [1.5, 1.5, 0.15])
    x = torch.randn(2, 8, 16, 32)
    a = torch.randn(2, 7, 3)

    terms = episode_losses(m, x, a, rollout_steps=4)
    assert torch.isfinite(terms['world']).item()
    assert terms['sigreg'].item() > 0.0
    terms['world'].backward()
    m.update_ema()

    m.zero_grad()
    bx = torch.randn(2, 2, 4, 16, 32)
    ba = torch.randn(2, 2, 4, 3)
    bt = cf_branch_losses(m, x[:, :4], a[:, :3], bx, ba, steps=4)
    bt['branch_total'].backward()
    assert torch.isfinite(bt['branch_total']).item()

    ro = m.rollout(x[:, :4], a, 4)
    assert ro.shape == (2, 4, 16, 24)


def test_global_jepa_baseline_mode():
    cfg = SpatialJEPAConfig(
        feature_dim=32, grid=4, latent_dim=24, pred_dim=32, history=4, depth=2, heads=2,
        head_dim=16, mlp_dim=64, action_dim=3, use_learned_encoder=True, use_ema=True,
        sigreg_weight=0.05, global_pool=True,
    )
    m = SpatialJEPA(cfg)
    x = torch.randn(2, 8, 16, 32)
    a = torch.randn(2, 7, 3)
    terms = episode_losses(m, x, a, rollout_steps=4)
    terms['world'].backward()
    assert m.rollout(x[:, :4], a, 4).shape == (2, 4, 1, 24)


def test_spatial_jepa_yaw_geom_and_rms_norm():
    import math
    from go2nav.models.spatial_jepa import _cam_azimuths, _yaw_warp_1d

    cam_az = _cam_azimuths(8, 78.323, 1.0)
    z = torch.zeros(1, 1, 4 * 8, 8)
    z[0, 0, 2 * 8 + 5, 0] = 1.0  # impulse at row=2, col=5 (right of center)
    # Turning RIGHT (+20 deg) moves static obstacle LEFT in camera view (col < 5)
    w = _yaw_warp_1d(z, torch.tensor([[math.radians(20.0)]]), cam_az, 78.323, 1.0).reshape(1, 1, 4, 8, 8)
    assert int(w[0, 0, 2, :, 0].argmax()) < 5

    cfg = SpatialJEPAConfig(
        feature_dim=32, grid=4, latent_dim=24, pred_dim=32, history=4, depth=2, heads=2,
        head_dim=16, mlp_dim=64, rel_rank=8, action_dim=3, use_learned_encoder=True,
        use_ema=True, sigreg_weight=0.05, use_action_rel_bias=True, cf_loss_weight=1.0,
        on_manifold_norm=True, cos_loss_weight=0.5, detach_after=3, use_yaw_geom=True,
    )
    torch.manual_seed(0)
    m = SpatialJEPA(cfg)
    x = torch.randn(2, 8, 16, 32)
    a = torch.randn(2, 7, 3) * 0.1
    terms = episode_losses(m, x, a, rollout_steps=4)
    terms['world'].backward()
    m.zero_grad()
    bt = cf_branch_losses(m, x[:, :4], a[:, :3], torch.randn(2, 2, 4, 16, 32), torch.randn(2, 2, 4, 3) * 0.1, steps=4)
    bt['branch_total'].backward()
    with torch.no_grad():
        m.out.weight.normal_(0.0, 0.05)
    ro = m.rollout(x[:, :4], a, 4).detach()
    assert ro.shape == (2, 4, 16, 24)
    assert abs(float(ro.square().mean()) - 1.0) < 0.05

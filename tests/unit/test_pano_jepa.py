"""Unit tests for `PanoJEPA` SO(2) panoramic write/read equivariance, rollout, and losses."""
import math
import torch

from go2nav.models.pano_jepa import PanoJEPA, PanoJEPAConfig, cf_branch_losses, episode_losses


def test_pano_so2_write_read_equivariance():
    """Writing a camera feature grid at heading theta=0 and reading at theta=+delta shifts columns cleanly."""
    cfg = PanoJEPAConfig(feature_dim=16, cam_h=4, cam_w=8, pano_w=32, latent_dim=16, pred_dim=32,
                         depth=2, heads=2, head_dim=16, mlp_dim=64, rel_rank=8, on_manifold_norm=False)
    m = PanoJEPA(cfg)
    z = torch.zeros(1, 4 * 8, 16)
    # Place distinct impulse at row=2, col=5 (right of center)
    z[0, 2 * 8 + 5, 0] = 1.0
    m_pano, vis = m.write_cam_to_pano(z, torch.tensor([0.0]))
    assert vis.sum().item() > 5.0

    # Reading back at theta=0 recovers peak at col=5
    rec0 = m.read_pano_to_cam(m_pano, torch.tensor([0.0])).reshape(1, 4, 8, 16)
    assert int(rec0[0, 2, :, 0].argmax()) == 5

    # Turning camera RIGHT (+wz = +20 deg) shifts the static object LEFT in the camera view (col < 5)
    rec_right = m.read_pano_to_cam(m_pano, torch.tensor([math.radians(20.0)])).reshape(1, 4, 8, 16)
    assert int(rec_right[0, 2, :, 0].argmax()) < 5


def test_pano_jepa_losses_and_rollout():
    cfg = PanoJEPAConfig(feature_dim=32, cam_h=4, cam_w=4, pano_w=16, latent_dim=24, pred_dim=32,
                         history=4, depth=2, heads=2, head_dim=16, mlp_dim=64, rel_rank=8,
                         cf_loss_weight=1.0, branch_weight=0.5)
    m = PanoJEPA(cfg)
    x = torch.randn(2, 8, 16, 32)
    a = torch.randn(2, 7, 3) * 0.1
    terms = episode_losses(m, x, a, rollout_steps=4)
    assert torch.isfinite(terms['world']).item()
    terms['world'].backward()
    m.update_ema()

    m.zero_grad()
    bx = torch.randn(2, 2, 4, 16, 32)
    ba = torch.randn(2, 2, 4, 3) * 0.1
    bt = cf_branch_losses(m, x[:, :4], a[:, :3], bx, ba, steps=4)
    bt['branch_total'].backward()
    assert torch.isfinite(bt['branch_total']).item()

    ro = m.rollout(x[:, :4], a, 4)
    assert ro.shape == (2, 4, 16, 24)
    # Unit-RMS manifold norm preserved across rollout
    assert abs(float(ro.square().mean()) - 1.0) < 0.05


def test_pano_step_so2_equivariance():
    """Verify exact SO(2) rotational equivariance of `_step_ring` with non-zero weights."""
    torch.manual_seed(0)
    cfg = PanoJEPAConfig(feature_dim=16, cam_h=4, cam_w=4, pano_w=16, latent_dim=16, pred_dim=32,
                         depth=2, heads=2, head_dim=16, mlp_dim=64, rel_rank=8)
    m = PanoJEPA(cfg).eval()
    # Initialize out_delta & flow biases non-zero so the full Transformer path is exercised
    with torch.no_grad():
        m.out_delta.weight.normal_(0.0, 0.1)
        for blk in m.blocks:
            blk.ada[-1].weight.normal_(0.0, 0.1)
            blk.rel_rad[-1].weight.normal_(0.0, 0.1)
            blk.rel_tang[-1].weight.normal_(0.0, 0.1)

    m_cur = torch.randn(2, 4, 16, 16)
    v_cur = torch.randn(2, 4, 16, 16)
    seen = (torch.rand(2, 1, 16, 1) > 0.5).float()
    theta = torch.tensor([0.2, -0.7])
    act = torch.tensor([[1.5, -0.4, 0.25], [-0.8, 0.9, -0.15]])

    shift = 4  # exact 90-deg circular shift (4 / 16 * 2*pi)
    d_alpha = shift * (2.0 * math.pi / 16.0)
    with torch.no_grad():
        m_next, _, _ = m._step_ring(m_cur, v_cur, seen, theta, act)
        m_next_rot, _, _ = m._step_ring(
            torch.roll(m_cur, shifts=shift, dims=2),
            torch.roll(v_cur, shifts=shift, dims=2),
            torch.roll(seen, shifts=shift, dims=2),
            theta + d_alpha,
            act,
        )
    diff = (torch.roll(m_next, shifts=shift, dims=2) - m_next_rot).abs().max().item()
    assert diff < 1e-5, f'SO(2) equivariance violated: max diff={diff}'

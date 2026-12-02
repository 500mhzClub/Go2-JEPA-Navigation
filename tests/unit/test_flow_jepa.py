"""Unit tests for `FlowJEPA` spatial transport, surprise weighting, and rollout contract."""
import torch

from go2nav.models.flow_jepa import FlowJEPA, FlowJEPAConfig, _make_base_grid, cf_branch_losses, episode_losses, warp_patches


def test_warp_patches_identity_and_shift():
    h, w, d = 8, 8, 16
    base = _make_base_grid(h, w)
    z = torch.zeros(1, 1, h * w, d)
    # Place impulse at row=3, col=4
    z[0, 0, 3 * w + 4] = 1.0
    # Zero flow = exact identity
    w0, ib0 = warp_patches(z, torch.zeros(1, 1, h, w, 2), base, h, w)
    assert torch.allclose(w0, z, atol=1e-6)
    assert ib0[0, 0, 3 * w + 4].item() == 1.0

    # Positive dx = 2/(w-1) samples 1 column to the right -> impulse shifts 1 column LEFT (to col=3)
    flow = torch.zeros(1, 1, h, w, 2)
    flow[..., 0] = 2.0 / (w - 1)
    w1, _ = warp_patches(z, flow, base, h, w)
    assert w1[0, 0, 3 * w + 3, 0].item() > 0.99


def test_flow_jepa_forward_rollout_and_losses():
    cfg = FlowJEPAConfig(feature_dim=32, grid=8, latent=32, history=4, depth=2, heads=2, head_dim=16,
                         mlp=64, action_dim=3, surprise_alpha=8.0, cf_loss_weight=2.0)
    m = FlowJEPA(cfg)
    z = torch.randn(2, 8, 64, 32)
    a = torch.randn(2, 7, 3)
    # Contract match: rollout(hist, actions, steps)
    ro = m.rollout(z[:, :4], a, 4, detach_feedback=True)
    assert ro.shape == (2, 4, 64, 32)
    terms = episode_losses(m, z, a, rollout_steps=4)
    terms['world'].backward()
    assert torch.isfinite(terms['world']).item()

    # Pure latent counterfactual branch loss
    m.zero_grad()
    hz = torch.randn(2, 4, 64, 32)
    ha = torch.randn(2, 3, 3)
    bz = torch.randn(2, 2, 4, 64, 32)
    ba = torch.randn(2, 2, 4, 3)
    bt = cf_branch_losses(m, hz, ha, bz, ba, steps=4)
    bt['branch_total'].backward()
    assert torch.isfinite(bt['branch_total']).item()

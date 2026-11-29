"""P116 (Option A): unit tests for `models.lifted_world`: SE(2) moment-local round-trip, zero action response beyond the
24-px cutoff, action-blindness of passive dynamics, zero-at-birth residual, `use_vectors=False` ablation, and gradient
flow through both episode and counterfactual branch losses."""
import math

import torch

from go2nav.models.lifted_world import (LiftedWorldConfig, LiftedWorldModel, from_local, lifted_branch_losses,
                                        lifted_world_losses, to_local)


def test_local_frame_round_trips():
    g = torch.Generator().manual_seed(0)
    pts = torch.randn(4, 3, 6, 2, generator=g)*20
    origin = torch.randn(4, 2, generator=g)*20
    heading = torch.randn(4, generator=g)*math.pi
    loc = to_local(pts, origin[:, None, None], heading[:, None, None])
    back = from_local(loc, origin[:, None, None], heading[:, None, None])
    assert torch.allclose(back, pts, atol=1e-4)
    # Origin maps to (0, 0)
    z = to_local(origin, origin, heading)
    assert torch.allclose(z, torch.zeros_like(z), atol=1e-5)


def test_zero_at_birth_and_zero_false_response_beyond_cutoff():
    torch.manual_seed(0)
    model = LiftedWorldModel(LiftedWorldConfig(slot_dim=8, slots=4, history=3, latent=32, depth=2, mlp=64))
    g = torch.Generator().manual_seed(1)
    v = torch.randn(2, 3, 4, 8, generator=g)
    p = torch.randn(2, 3, 4, 2, generator=g)*5
    rp = torch.zeros(2, 6, 2)
    with torch.no_grad():
        rv, rpos = model.rollout(v, p, rp, 3)
        assert torch.allclose(rv[:, -1], v[:, -1], atol=1e-6)
        assert torch.allclose(rpos[:, -1], p[:, -1], atol=1e-6)

    # Now give interaction head non-zero weights and place obstacles beyond cutoff_far (24 px):
    # Changing robot_poses must produce IDENTICALLY zero difference in predictions!
    torch.nn.init.normal_(model.interaction[-1].weight, std=.2)
    torch.nn.init.normal_(model.state_out.weight, std=.1)
    p_far = torch.full((2, 3, 4, 2), 40.)
    rp_a = torch.zeros(2, 6, 2)
    rp_b = torch.zeros(2, 6, 2)
    rp_b[:, 3:, 0] = 5.                                         # robot moves 5 px, still > 35 px away
    with torch.no_grad():
        va, pa = model.rollout(v, p_far, rp_a, 3)
        vb, pb = model.rollout(v, p_far, rp_b, 3)
    assert torch.allclose(pa, pb, atol=1e-6) and torch.allclose(va, vb, atol=1e-6)

    # Inside cutoff (< 16 px), changing robot_poses changes obstacle prediction; 'mean' averages across candidates
    p_near = torch.full((2, 3, 4, 2), 6.)
    with torch.no_grad():
        _, pa_n = model.rollout(v, p_near, rp_a, 3)
        _, pb_n = model.rollout(v, p_near, rp_b, 3)
    assert not torch.allclose(pa_n, pb_n, atol=1e-4)
    model.interaction_mode = 'mean'
    model.response_group = 2
    with torch.no_grad():
        _, pm = model.rollout(v[:1].repeat(2, 1, 1, 1), p_near[:1].repeat(2, 1, 1, 1),
                              torch.cat((rp_a[:1], rp_b[:1]), 0), 3)
    assert torch.allclose(pm[0], pm[1], atol=1e-5)


def test_episode_and_branch_losses_both_vector_modes():
    for use_vec in (True, False):
        torch.manual_seed(0)
        cfg = LiftedWorldConfig(slot_dim=8, use_vectors=use_vec, slots=4, history=3, latent=32, depth=2, mlp=64)
        model = LiftedWorldModel(cfg)
        torch.nn.init.normal_(model.state_out.weight, std=.05)
        torch.nn.init.normal_(model.interaction[-1].weight, std=.05)
        g = torch.Generator().manual_seed(3)
        v = torch.randn(2, 7, 4, 8, generator=g)
        p = torch.randn(2, 7, 4, 2, generator=g)*5
        w = torch.ones(2, 7, 4)
        rp = torch.randn(2, 7, 2, generator=g)*2
        terms = lifted_world_losses(model, v, p, w, rp, 4)
        bv = torch.randn(2, 3, 4, 4, 8, generator=g)
        bp = torch.randn(2, 3, 4, 4, 2, generator=g)*5
        bw = torch.ones(2, 3, 4, 4)
        brp = torch.randn(2, 3, 7, 2, generator=g)*2
        bl = lifted_branch_losses(model, v[:, :3], p[:, :3], bv, bp, bw, brp, 4)
        loss = terms['world']+bl
        loss.backward()
        assert math.isfinite(float(loss))
        assert model.state_out.weight.grad.abs().max() > 0
        assert model.interaction[-1].weight.grad.abs().max() > 0


def test_valid_mask_and_position_only_branches():
    torch.manual_seed(3)
    cfg = LiftedWorldConfig(slot_dim=16, slots=4, history=4, latent=32, depth=2, heads=2, head_dim=16, mlp=64,
                            scale_px=4., step_px=.15, reach_px=1.2, cutoff_near=1.6, cutoff_far=2.2)
    model = LiftedWorldModel(cfg)
    torch.nn.init.normal_(model.interaction[-1].weight, std=.1)
    torch.nn.init.normal_(model.state_out.weight, std=.05)
    v = torch.randn(2, 7, 4, 16)
    p = torch.randn(2, 7, 4, 2)
    valid = torch.ones(2, 7, 4, dtype=torch.bool)
    valid[:, :, 3] = False                                          # permanently unobserved slot
    valid[0, 1, 0] = False                                          # single occluded frame
    p[:, :, 3] = 999.                                               # garbage position must be ignored
    w = valid.float()
    rp = torch.randn(2, 7, 2)*.5
    _, next_p = model.predict(v[:, :4], p[:, :4], rp[:, :4], rp[:, 1:5], valid=valid[:, :4])
    assert torch.allclose(next_p[:, :, 3], torch.zeros_like(next_p[:, :, 3]))
    terms = lifted_world_losses(model, v, p, w, rp, rollout_steps=3, valid=valid)
    bp = torch.randn(2, 4, 3, 4, 2)
    bw = torch.ones(2, 4, 3, 4)
    bw[:, :, :, 3] = 0.
    brp = torch.randn(2, 4, 7, 2)*.5
    bl = lifted_branch_losses(model, v[:, :4], p[:, :4], None, bp, bw, brp, rollout_steps=3,
                              hist_valid=valid[:, :4], use_branch_vectors=False)
    total = terms['world']+bl
    assert math.isfinite(float(total))
    total.backward()


def test_interaction_geom_only_is_appearance_invariant():
    torch.manual_seed(5)
    cfg = LiftedWorldConfig(slot_dim=16, use_vectors=True, interaction_geom_only=True, geom_latent=24, geom_depth=2,
                            geom_mlp=48, slots=4, history=4, latent=32, depth=2, heads=2, head_dim=16, mlp=64,
                            scale_px=4., step_px=.15, reach_px=1.2, cutoff_near=1.6, cutoff_far=2.2)
    model = LiftedWorldModel(cfg).eval()
    torch.nn.init.normal_(model.interaction[-1].weight, std=.1)
    torch.nn.init.normal_(model.state_out.weight, std=.05)
    g = torch.Generator().manual_seed(11)
    v1 = torch.randn(2, 4, 4, 16, generator=g)
    v2 = torch.randn(2, 4, 4, 16, generator=g)*3.                  # completely different visual appearance
    p = torch.randn(2, 4, 4, 2, generator=g)*.6
    rp_a = torch.zeros(2, 5, 2)
    rp_b = torch.zeros(2, 5, 2)
    rp_b[:, 4:, 0] = -.3                                           # retreat contrast
    with torch.no_grad():
        _, p1a, o1a = model.predict(v1, p, rp_a[:, :4], rp_a[:, 1:5], return_own=True)
        _, p1b, o1b = model.predict(v1, p, rp_b[:, :4], rp_b[:, 1:5], return_own=True)
        _, p2a, o2a = model.predict(v2, p, rp_a[:, :4], rp_a[:, 1:5], return_own=True)
        _, p2b, o2b = model.predict(v2, p, rp_b[:, :4], rp_b[:, 1:5], return_own=True)
    # Passive prediction uses visual vectors (differs between v1 and v2),
    # while interaction reaction (next - own) is IDENTICALLY invariant to visual appearance!
    assert not torch.allclose(o1a, o2a, atol=1e-4)
    assert torch.allclose(p1a-o1a, p2a-o2a, atol=1e-6)
    assert torch.allclose(p1b-o1b, p2b-o2b, atol=1e-6)
    assert not torch.allclose(p1a-o1a, p1b-o1b, atol=1e-5)

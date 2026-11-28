"""P108: `heading_frame` predicts in a heading-fixed frame: the conversion round-trips, at birth a turn moves every slot
exactly as a level camera's turn does (a still world, not a still view), no turn leaves the view still, and the loss
trains through it."""
import math

import pytest
import torch

from go2nav.models.slot_world import (SlotWorldConfig, SlotWorldModel, from_heading, heading_offsets, predict_state,
                                      raw_world_losses, rollout_state, to_heading)


def model(**kw):
    torch.manual_seed(0)
    return SlotWorldModel(SlotWorldConfig(**(dict(slot_dim=8, slots=4, raw_slots=True, loss='l1', relative=True,
                                                   position_fourier=True, slot_identity=True, step_scale=True, action_dim=3,
                                                   history=3, heading_frame=True, rollout_detach=True) | kw)))


def states_in_view():
    g = torch.Generator().manual_seed(1)
    s = torch.rand(2, 3, 4, 10, generator=g)
    s[..., -2] = .2+.6*s[..., -2]                         # columns 13-51 of 64, inside the view
    return s


def test_offsets_and_round_trip():
    acts = torch.zeros(1, 3, 3)
    acts[0, :, 2] = torch.tensor([.1, .2, .3])
    psi, nxt = heading_offsets(acts)
    assert torch.allclose(psi, torch.tensor([[-.3, -.2, 0.]])) and torch.allclose(nxt, torch.tensor([[-.2, 0., .3]]))
    world, s = model(), states_in_view()
    psi = torch.randn(2, 3)*.3
    assert torch.allclose(from_heading(world, to_heading(world, s, psi), psi), s, atol=1e-5)


def test_at_birth_a_turn_moves_the_view_as_a_camera_turn():
    world, s = model(), states_in_view()
    acts = torch.zeros(2, 3, 3)
    with torch.no_grad():
        assert torch.allclose(predict_state(world, s, acts), s, atol=1e-6)           # no turn: the view holds
        acts[..., 2] = .2                                                            # turning right 0.2 rad a step
        out = predict_state(world, s, acts)
    f, x = world.config.camera_focal, s[..., -2]*64-32
    expect = (32+f*torch.tan(torch.atan(x/f)-.2))/64
    assert torch.allclose(out[..., -2], expect, atol=1e-5)
    assert torch.allclose(out[..., -1], s[..., -1]) and torch.allclose(out[..., :-2], s[..., :-2])
    with torch.no_grad():
        rolled = rollout_state(world, s, torch.full((2, 2+3, 3), .1), 3)             # three steps of 0.1 rad
    k = torch.atan(x[:, -1]/f)
    assert torch.allclose(rolled[:, -1, :, -2], (32+f*torch.tan(k-.3))/64, atol=1e-5)


def test_trains_and_checks_the_config():
    world = model()
    torch.nn.init.normal_(world.state_out.weight, std=.1)
    g = torch.Generator().manual_seed(2)
    terms = raw_world_losses(world, torch.randn(2, 7, 4, 8, generator=g), 13+torch.rand(2, 7, 4, 2, generator=g)*38,
                             torch.rand(2, 7, 4, generator=g)*10, torch.randn(2, 6, 3, generator=g)*.1, 4)
    terms['world'].backward()
    assert world.state_in.weight.grad.abs().max() > 0 and math.isfinite(float(terms['world']))
    with pytest.raises(ValueError):
        model(action_dim=2)


def test_heading_gate_scales_each_slot_s_turn():
    """P109: g = 0.88 at birth; g = 0 holds a slot in the view under a turn, g = 1 turns it as the world does."""
    world, s = model(heading_gate=True), states_in_view()
    acts = torch.zeros(2, 3, 3)
    acts[..., 2] = .2
    f, x = world.config.camera_focal, s[..., -2]*64-32
    turned = (32+f*torch.tan(torch.atan(x/f)-.2))/64
    with torch.no_grad():
        g = torch.sigmoid(world.heading_gate(s[:, -1, :, :8]))
        assert torch.allclose(g, torch.full_like(g, float(torch.sigmoid(torch.tensor(2.)))))
        world.heading_gate[-1].bias.fill_(-50.)
        assert torch.allclose(predict_state(world, s, acts)[..., -2], s[..., -2], atol=1e-5)
        world.heading_gate[-1].bias.fill_(50.)
        assert torch.allclose(predict_state(world, s, acts)[..., -2], turned, atol=1e-5)
    with pytest.raises(ValueError):
        model(heading_frame=False, heading_gate=True)

"""P102: `scene_tokens` puts the scene stream's tokens beside the slots in one predictor; it starts holding still, the
scene reaches the slots' forecast, and the losses add the scene's own terms."""
import pytest
import torch

from go2nav.models.slot_world import SlotWorldConfig, SlotWorldModel, predict_state, raw_world_losses, rollout_state

S, F = 9, 12                                       # a 3 x 3 scene grid of 12 features


def model(scene=S, **kw):
    torch.manual_seed(0)
    config = SlotWorldConfig(**(dict(slot_dim=8, slots=4, raw_slots=True, loss='l1', relative=True, position_fourier=True,
                                     slot_identity=True, step_scale=True, action_dim=3, history=3, scene_tokens=scene,
                                     scene_dim=F) | kw))
    return SlotWorldModel(config)


def inputs(t=3):
    g = torch.Generator().manual_seed(1)
    return torch.rand(2, t, 4, 10, generator=g), torch.randn(2, t, 3, generator=g), torch.randn(2, t, S, F, generator=g)


def opened(world):
    """Outputs made non-trivial: the out layers and the AdaLN-zero blocks opened."""
    torch.nn.init.normal_(world.state_out.weight, std=.1)
    if world.config.scene_tokens:
        torch.nn.init.normal_(world.scene_out.weight, std=.1)
    for blk in world.predictor.layers:
        for p in blk.parameters():
            p.data.add_(.05*torch.randn_like(p))
    return world


def test_starts_holding_still():
    world = model()
    states, actions, scene = inputs()
    with torch.no_grad():
        nxt, view = predict_state(world, states, actions, scene=scene)
        assert torch.equal(nxt, states) and torch.equal(view, scene)
        rolled, seen = rollout_state(world, states, torch.randn(2, 2+4, 3), 4, scene=scene, return_scene=True)
    assert rolled.shape == (2, 4, 4, 10) and seen.shape == (2, 4, S, F)
    assert torch.equal(rolled, states[:, -1:].expand(-1, 4, -1, -1)) and torch.equal(seen, scene[:, -1:].expand(-1, 4, -1, -1))


def test_the_scene_reaches_the_slots():
    world = opened(model())
    states, actions, scene = inputs()
    with torch.no_grad():
        a, _ = predict_state(world, states, actions, scene=scene)
        b, _ = predict_state(world, states, actions, scene=scene+1.)
        rolled = rollout_state(world, states, torch.randn(2, 6, 3), 4, scene=scene)
    assert (a-b).abs().max() > 1e-4
    assert rolled.shape == (2, 4, 4, 10)


def test_needs_the_scene():
    world = model()
    states, actions, _ = inputs()
    with pytest.raises(ValueError):
        predict_state(world, states, actions)
    with pytest.raises(ValueError):
        model(raw_slots=False)
    with pytest.raises(ValueError):
        model(slot_identity=False)


def test_losses_add_the_scene_terms():
    world = opened(model())
    g = torch.Generator().manual_seed(2)
    slots, pos = torch.randn(2, 3+4, 4, 8, generator=g), torch.rand(2, 3+4, 4, 2, generator=g)*64
    mass = torch.rand(2, 3+4, 4, generator=g)*10
    terms = raw_world_losses(world, slots, pos, mass, torch.randn(2, 6, 3, generator=g), 4,
                             scene=torch.randn(2, 3+4, S, F, generator=g))
    assert torch.allclose(terms['world'], terms['pred']+terms['rollout']+terms['scene_pred']+terms['scene_rollout'])
    terms['world'].backward()
    assert world.scene_in.weight.grad.abs().max() > 0 and world.scene_out.weight.grad.abs().max() > 0
    assert world.state_in.weight.grad.abs().max() > 0


def test_without_scene_tokens_nothing_changes():
    world = model(scene=0)
    states, actions, _ = inputs()
    with torch.no_grad():
        out = predict_state(world, states, actions)
    assert torch.is_tensor(out) and out.shape == states.shape
    assert world.predictor.space_embedding.shape[2] == 4
    assert model().predictor.space_embedding.shape[2] == 4+S


def test_rollout_off_trains_the_teacher_forced_term_alone():
    """P103: rollout_steps = 0 gives the teacher-forced term alone, the same as with a rollout, and its gradient."""
    world = opened(model(scene=0))
    g = torch.Generator().manual_seed(3)
    slots, pos = torch.randn(2, 3+4, 4, 8, generator=g), torch.rand(2, 3+4, 4, 2, generator=g)*64
    mass, acts = torch.rand(2, 3+4, 4, generator=g)*10, torch.randn(2, 6, 3, generator=g)
    off = raw_world_losses(world, slots, pos, mass, acts, 0)         # the same window: the spreads are the window's
    on = raw_world_losses(world, slots, pos, mass, acts, 4)
    assert float(off['rollout']) == 0. and torch.equal(off['world'], off['pred'])
    assert torch.allclose(off['pred'], on['pred'])
    off['world'].backward()
    assert world.state_in.weight.grad.abs().max() > 0


def test_rollout_detach_cuts_the_gradient_between_steps_only():
    """P103b: with `rollout_detach` the rolled-out values are unchanged, but step k's loss sends no gradient through
    the predictions fed back before it: only into its own step."""
    torch.manual_seed(0)
    on, off = opened(model(scene=0, rollout_detach=True)), opened(model(scene=0))
    off.load_state_dict(on.state_dict())
    states, _, _ = inputs()
    acts = torch.randn(2, 2+4, 3)
    a = rollout_state(on, states, acts, 4, detach=True)
    b = rollout_state(off, states, acts, 4)
    assert torch.allclose(a, b)
    probe = states.clone().requires_grad_(True)              # the history: step 4 still depends on it directly
    rollout_state(on, probe, acts, 4, detach=True)[:, -1].sum().backward()
    direct = probe.grad.clone()
    probe.grad = None
    rollout_state(off, probe, acts, 4)[:, -1].sum().backward()
    assert not torch.allclose(direct, probe.grad)             # without detach, gradient also flows through steps 1-3

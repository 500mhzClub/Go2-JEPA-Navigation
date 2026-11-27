"""P105: `command_head` adds each slot's response to the command, h(x, a) - h(x, 0), to its position step: none at
birth, none with no command, the command's effect per slot once trained, and a gradient into the head."""
import pytest
import torch

from go2nav.models.slot_world import SlotWorldConfig, SlotWorldModel, command_response, predict_state, raw_world_losses


def model(**kw):
    torch.manual_seed(0)
    return SlotWorldModel(SlotWorldConfig(**(dict(slot_dim=8, slots=4, raw_slots=True, loss='l1', relative=True,
                                                   position_fourier=True, slot_identity=True, step_scale=True, action_dim=3,
                                                   history=3, command_head=True) | kw)))


def inputs():
    g = torch.Generator().manual_seed(1)
    return torch.rand(2, 3, 4, 10, generator=g), torch.randn(2, 3, 3, generator=g)


def opened(world):
    torch.nn.init.normal_(world.command_head[-1].weight, std=.1)
    return world


def test_no_response_at_birth_or_without_a_command():
    states, actions = inputs()
    with torch.no_grad():
        assert torch.equal(command_response(model(), states, actions), torch.zeros(2, 3, 4, 2))
        assert torch.equal(command_response(opened(model()), states, torch.zeros_like(actions)), torch.zeros(2, 3, 4, 2))


def test_the_response_moves_only_the_position_in_px():
    world = opened(model())
    states, actions = inputs()
    plain = model(command_head=False)
    state = {k: v for k, v in world.state_dict().items() if not k.startswith('command_head')}
    plain.load_state_dict(state)
    torch.nn.init.normal_(plain.state_out.weight, std=.1)
    world.state_out.weight.data.copy_(plain.state_out.weight.data)
    with torch.no_grad():
        a, b = predict_state(world, states, actions), predict_state(plain, states, actions)
        r = command_response(world, states, actions)
    assert torch.allclose(a[..., :-2], b[..., :-2])                       # the vector is the predictor's alone
    assert torch.allclose((a[..., -2:]-b[..., -2:])*64, r, atol=1e-5)      # the position gains the response, in px
    assert r.abs().max() > 1e-4


def test_gradient_reaches_the_head_and_the_config_is_checked():
    world = opened(model())
    g = torch.Generator().manual_seed(2)
    terms = raw_world_losses(world, torch.randn(2, 7, 4, 8, generator=g), torch.rand(2, 7, 4, 2, generator=g)*64,
                             torch.rand(2, 7, 4, generator=g)*10, torch.randn(2, 6, 3, generator=g), 4)
    terms['world'].backward()
    assert world.command_head[0].weight.grad.abs().max() > 0
    with pytest.raises(ValueError):
        model(relative=False)
    with pytest.raises(ValueError):
        model(command_scale=(3., 3.))

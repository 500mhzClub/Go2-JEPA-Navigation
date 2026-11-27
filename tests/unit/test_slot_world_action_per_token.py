"""P99c: `action_per_token` gives every slot's token its frame's action; with the new inputs' weights at zero it is the
model without the option."""
import pytest
import torch

from go2nav.models.slot_world import SlotWorldConfig, SlotWorldModel, predict_state, rollout_state


def model(on):
    torch.manual_seed(0)
    config = SlotWorldConfig(slot_dim=8, slots=4, raw_slots=True, loss='l1', relative=True, position_fourier=True,
                             slot_identity=True, action_dim=3, action_per_token=on)
    return SlotWorldModel(config)


def inputs():
    g = torch.Generator().manual_seed(1)
    return torch.rand(2, 3, 4, 10, generator=g), torch.randn(2, 3, 3, generator=g)


def paired():
    """The model without the option, its outputs made non-trivial, and the model with it holding the same weights and
    zero weight on the action's new inputs."""
    off, on = model(False), model(True)
    torch.nn.init.normal_(off.state_out.weight, std=.1)
    state = off.state_dict()
    w = state['state_in.weight']
    state['state_in.weight'] = torch.cat((w, torch.zeros(w.shape[0], 3)), 1)
    on.load_state_dict(state)
    return off, on


def test_adds_the_action_to_every_token_input():
    assert model(True).state_in.in_features == model(False).state_in.in_features+3


def test_with_zero_weights_it_is_the_model_without():
    off, on = paired()
    states, actions = inputs()
    with torch.no_grad():
        assert torch.allclose(predict_state(off, states, actions), predict_state(on, states, actions), atol=1e-6)


def test_the_tokens_read_the_action():
    off, on = paired()
    with torch.no_grad():
        on.state_in.weight[:, -3:].normal_()
    states, actions = inputs()
    with torch.no_grad():
        moved = (predict_state(on, states, actions)-predict_state(off, states, actions)).abs().max()
    assert moved > 1e-3


def test_rollout_runs():
    states, _ = inputs()
    assert rollout_state(model(True), states, torch.randn(2, 10, 3), 8).shape == (2, 8, 4, 10)


def test_needs_raw_slots():
    with pytest.raises(ValueError):
        SlotWorldModel(SlotWorldConfig(slot_dim=8, slots=4, action_dim=3, action_per_token=True))

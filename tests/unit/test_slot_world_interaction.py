"""P71: the world model's interaction head responds only to the robot's action, only on slots that are not the robot."""
import torch

from go2nav.models.slot_world import SlotWorldConfig, SlotWorldModel, interaction_response, rollout_state


def model():
    torch.manual_seed(0)
    config = SlotWorldConfig(slot_dim=8, slots=4, raw_slots=True, loss='l1', relative=True, position_fourier=True,
                             self_flag=True, interaction=True, slot_identity=True)
    return SlotWorldModel(config)


def inputs():
    states, actions = torch.rand(2, 3, 4, 10), torch.randn(2, 3, 2)
    flag = torch.zeros(2, 4, dtype=torch.bool)
    flag[:, 0] = True
    return states, actions, flag


def test_starts_with_no_response():
    states, actions, flag = inputs()
    assert interaction_response(model(), states, actions, flag).abs().max() == 0


def test_responds_only_off_the_robot_and_only_to_an_action():
    world = model()
    torch.nn.init.normal_(world.response[-1].weight)
    states, actions, flag = inputs()
    r = interaction_response(world, states, actions, flag)
    assert r[:, :, 0].abs().max() == 0
    assert r[:, :, 1:].abs().max() > 0
    assert interaction_response(world, states, torch.zeros_like(actions), flag).abs().max() == 0
    assert interaction_response(world, states, actions, torch.zeros_like(flag)).abs().max() == 0


def test_rollout_runs_with_the_head():
    states, _, flag = inputs()
    assert rollout_state(model(), states, torch.randn(2, 10, 2), 8, flag).shape == (2, 8, 4, 10)


def mixture(modes=3):
    torch.manual_seed(0)
    config = SlotWorldConfig(slot_dim=8, slots=4, raw_slots=True, loss='l1', relative=True, position_fourier=True,
                             self_flag=True, interaction=True, slot_identity=True, interaction_modes=modes)
    world = SlotWorldModel(config)
    torch.nn.init.normal_(world.response[-1].weight)
    torch.nn.init.normal_(world.mode_logits[-1].weight)
    return world


def test_mixture_expected_response_is_the_probability_weighted_mean():
    world = mixture()
    states, actions, flag = inputs()
    each = []
    for m in range(3):
        world.mode = m
        each.append(interaction_response(world, states, actions, flag))
    world.mode = None
    expected = interaction_response(world, states, actions, flag)
    p = world.last_mode_logits.softmax(-1)
    assert torch.allclose(expected, (p[..., None]*torch.stack(each, -2)).sum(-2), atol=1e-6)
    assert torch.stack(each)[:, :, :, 0].abs().max() == 0                                  # never on the robot


def test_mixture_losses_train_the_modes_and_their_probabilities():
    from go2nav.models.slot_world import mixture_world_losses
    world = mixture()
    v, p, m, a = torch.randn(2, 11, 4, 8), torch.rand(2, 11, 4, 2)*64, torch.full((2, 11, 4), 20.), torch.randn(2, 10, 2)
    flag = torch.zeros(2, 4, dtype=torch.bool)
    flag[:, 0] = True
    terms = mixture_world_losses(world, v, p, m, a, 8, flag)
    terms['world'].backward()
    assert world.response[-1].weight.grad.abs().sum() > 0
    assert world.mode_logits[-1].weight.grad.abs().sum() > 0
    assert getattr(world, 'mode', None) is None                                              # left as forecasts use it

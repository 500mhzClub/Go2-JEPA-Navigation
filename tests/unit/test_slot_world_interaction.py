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


def blind(on=True):
    torch.manual_seed(0)
    config = SlotWorldConfig(slot_dim=8, slots=4, raw_slots=True, loss='l1', relative=True, position_fourier=True,
                             self_flag=True, interaction=True, slot_identity=True, action_blind=on)
    world = SlotWorldModel(config)
    for block in world.predictor.layers:                   # open the AdaLN gates and the output, so an action path would show
        torch.nn.init.normal_(block.adaLN_modulation[-1].weight)
    torch.nn.init.normal_(world.state_out.weight)
    return world


def test_action_blind_predictor_ignores_the_action_without_the_head():
    from go2nav.models.slot_world import predict_state
    world = blind()
    states, actions, flag = inputs()
    a = predict_state(world, states, actions, flag=flag)
    b = predict_state(world, states, -actions, flag=flag)
    assert torch.allclose(a, b)                            # the head starts at zero: no action path at all
    seeing = blind(False)                                  # the check can fail: without P79 the action shows
    assert not torch.allclose(predict_state(seeing, states, actions, flag=flag), predict_state(seeing, states, -actions, flag=flag))


def test_action_blind_head_moves_the_robot_too():
    world = blind()
    torch.nn.init.normal_(world.response[-1].weight)
    states, actions, flag = inputs()
    r = interaction_response(world, states, actions, flag)
    assert r[:, :, 0].abs().max() > 0 and r[:, :, 1:].abs().max() > 0
    assert interaction_response(world, states, torch.zeros_like(actions), flag).abs().max() == 0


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


def test_mixture_with_action_blind_moves_the_robot_alike_in_every_mode():
    torch.manual_seed(0)
    config = SlotWorldConfig(slot_dim=8, slots=4, raw_slots=True, loss='l1', relative=True, position_fourier=True,
                             self_flag=True, interaction=True, slot_identity=True, interaction_modes=3, action_blind=True)
    world = SlotWorldModel(config)
    torch.nn.init.normal_(world.response[-1].weight)
    torch.nn.init.normal_(world.mode_logits[-1].weight)
    states, actions, flag = inputs()
    each = []
    for m in range(3):
        world.mode = m
        each.append(interaction_response(world, states, actions, flag))
    world.mode = None
    expected = interaction_response(world, states, actions, flag)
    each = torch.stack(each)
    assert each[:, :, :, 0].abs().max() > 0                                                # the head moves the robot
    assert torch.allclose(each[0, :, :, 0], each[1, :, :, 0]) and torch.allclose(each[0, :, :, 0], each[2, :, :, 0])
    assert torch.allclose(expected[:, :, 0], each[0, :, :, 0], atol=1e-6)
    assert not torch.allclose(each[0, :, :, 1:], each[1, :, :, 1:])                         # obstacles still split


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


def test_ablation_zeroes_the_obstacles_response_and_keeps_the_robots():
    from go2nav.models.slot_world import predict_state
    world = blind()
    torch.nn.init.normal_(world.response[-1].weight)
    states, actions, flag = inputs()
    full = predict_state(world, states, actions, flag=flag)
    world.obstacle_response = False
    cut = predict_state(world, states, actions, flag=flag)
    assert torch.allclose(full[:, :, 0], cut[:, :, 0])                                      # the robot as before
    assert not torch.allclose(full[:, :, 1:], cut[:, :, 1:])
    assert torch.allclose(cut[:, :, 1:], predict_state(world, states, -actions, flag=flag)[:, :, 1:])   # no action path left


def test_mean_ablation_gives_each_task_one_obstacle_response_and_keeps_the_robots():
    from go2nav.models.slot_world import predict_state
    world = blind()
    torch.nn.init.normal_(world.response[-1].weight)
    states, _, flag = inputs()                                                              # 2 tasks
    states, flag = states.repeat_interleave(3, 0), flag.repeat_interleave(3, 0)            # 3 candidates each
    actions = torch.randn(6, 3, 2)
    out = {}
    for mode in (True, False, 'mean'):
        world.obstacle_response, world.response_group = mode, 3
        out[mode] = predict_state(world, states, actions, flag=flag)
    assert torch.allclose(out['mean'][:, :, 0], out[True][:, :, 0])                         # the robot's per candidate
    full, mean = (out[k][:, :, 1:]-out[False][:, :, 1:] for k in (True, 'mean'))            # the obstacles' response
    assert not torch.allclose(full, full.unflatten(0, (2, 3))[:, :1].expand(-1, 3, -1, -1, -1).flatten(0, 1))
    assert torch.allclose(mean, full.unflatten(0, (2, 3)).mean(1, keepdim=True).expand(-1, 3, -1, -1, -1).flatten(0, 1),
                          atol=1e-6)
    same = actions.unflatten(0, (2, 3))[:, :1].expand(-1, 3, -1, -1).flatten(0, 1)          # identical candidates
    world.obstacle_response = 'mean'
    cut = predict_state(world, states, same, flag=flag)
    world.obstacle_response = True
    assert torch.allclose(cut, predict_state(world, states, same, flag=flag), atol=1e-6)

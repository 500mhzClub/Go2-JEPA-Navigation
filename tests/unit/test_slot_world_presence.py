"""P87: obstacles respond to where the robot will be (its predicted next position), not to its action."""
import pytest
import torch

from go2nav.models.slot_world import (SlotWorldConfig, SlotWorldModel, interaction_response, predict_state,
                                      presence_response, rollout_state)


def world(phi=True):
    torch.manual_seed(0)
    config = SlotWorldConfig(slot_dim=8, slots=4, raw_slots=True, loss='l1', relative=True, position_fourier=True,
                             self_flag=True, interaction=True, slot_identity=True, action_blind=True, presence=True)
    w = SlotWorldModel(config)
    torch.nn.init.normal_(w.response[-1].weight)
    if phi:
        torch.nn.init.normal_(w.presence[-1].weight)
    return w


def inputs():
    states, actions = torch.rand(2, 3, 4, 10), torch.randn(2, 3, 2)
    flag = torch.zeros(2, 4, dtype=torch.bool)
    flag[:, 0] = True
    return states, actions, flag


def test_starts_with_no_obstacle_response_and_keeps_the_robots():
    w = world(phi=False)
    states, actions, flag = inputs()
    head = interaction_response(w, states, actions, flag)
    r = presence_response(w, states, torch.randn(2, 3, 4, 2), head, flag)
    assert r[:, :, 1:].abs().max() == 0
    assert torch.equal(r[:, :, 0], head[:, :, 0]) and r[:, :, 0].abs().max() > 0


def test_obstacles_follow_the_robots_next_position_not_how_it_got_there():
    w = world()
    states, actions, flag = inputs()
    step, head = torch.randn(2, 3, 4, 2), interaction_response(w, states, actions, flag)
    d = torch.zeros_like(step)
    d[:, :, 0] = torch.randn(2, 3, 2)
    same = presence_response(w, states, step+d, head-d, flag)          # another split, the same next position
    moved = presence_response(w, states, step+d, head, flag)           # the robot ends elsewhere
    base = presence_response(w, states, step, head, flag)
    assert torch.allclose(same[:, :, 1:], base[:, :, 1:], atol=1e-6)
    assert not torch.allclose(moved[:, :, 1:], base[:, :, 1:])


def test_standing_beside_an_obstacle_is_a_reason_for_it_to_move():
    w = world()
    states, actions, flag = inputs()
    still = torch.zeros_like(actions)
    p79 = interaction_response(w, states, still, flag)                 # P79's form: no action, no response
    assert p79[:, :, 1:].abs().max() == 0
    r = presence_response(w, states, torch.zeros(2, 3, 4, 2), p79, flag)
    assert r[:, :, 1:].abs().max() > 0


def test_no_response_without_the_robot_found():
    w = world()
    states, actions, flag = inputs()
    none = torch.zeros_like(flag)
    r = presence_response(w, states, torch.randn(2, 3, 4, 2), interaction_response(w, states, actions, none), none)
    assert r.abs().max() == 0


def test_obstacle_errors_train_phi_and_do_not_move_the_robots_forecast():
    w = world()
    states, actions, flag = inputs()
    step = torch.randn(2, 3, 4, 2, requires_grad=True)
    head = interaction_response(w, states, actions, flag)
    presence_response(w, states, step, head, flag)[:, :, 1:].square().sum().backward()
    assert w.presence[-1].weight.grad.abs().sum() > 0
    assert step.grad is None and w.response[-1].weight.grad.abs().max() == 0


def test_predict_and_rollout_use_it_and_the_tape_reaches_obstacles():
    w = world()
    for block in w.predictor.layers:
        torch.nn.init.normal_(block.adaLN_modulation[-1].weight)
    torch.nn.init.normal_(w.state_out.weight)
    states, actions, flag = inputs()
    a = predict_state(w, states, actions, flag=flag)
    b = predict_state(w, states, -actions, flag=flag)
    assert not torch.allclose(a[..., 1:, -2:], b[..., 1:, -2:])        # through the robot's next position
    assert rollout_state(w, states, torch.randn(2, 10, 2), 8, flag).shape == (2, 8, 4, 10)


def test_presence_needs_the_action_blind_relative_setting():
    with pytest.raises(ValueError):
        SlotWorldModel(SlotWorldConfig(slot_dim=8, slots=4, raw_slots=True, relative=True, self_flag=True,
                                       interaction=True, presence=True))

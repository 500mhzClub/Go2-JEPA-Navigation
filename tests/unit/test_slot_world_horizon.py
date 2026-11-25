"""P94: the obstacles' response predicted at each horizon from the whole plan, added to the rollout and never fed back."""
import torch

from go2nav.models.slot_world import (SlotWorldConfig, SlotWorldModel, horizon_response_of, predict_state, rollout_state,
                                      slot_state)

N, S, K, D = 3, 6, 4, 8


def model(on=True, open_head=True, past=False):
    torch.manual_seed(0)
    config = SlotWorldConfig(slot_dim=D, slots=K, raw_slots=True, loss='l1', relative=True, position_fourier=True,
                             self_flag=True, interaction=True, slot_identity=True, action_blind=True, history=N,
                             horizon_response=on, horizon_history=past)
    world = SlotWorldModel(config)
    if open_head:                                          # off the zero start, so a response would show
        torch.nn.init.normal_(world.response[-1].weight, std=.1)
        torch.nn.init.normal_(world.state_out.weight, std=.01)
        if on:
            torch.nn.init.normal_(world.horizon_out.weight)
            torch.nn.init.normal_(world.horizon_out.bias)
    return world


def scene(gap=5.):
    """The robot (slot 0) at the centre; obstacles `gap` px away and beyond; a history of N frames, at rest."""
    pos = torch.tensor([[32., 32.], [32.+gap, 32.], [32., 32.-gap], [60., 60.]])
    p = pos[None, None].expand(2, N, K, 2).clone()
    v = torch.randn(2, N, K, D)
    flag = torch.zeros(2, K, dtype=torch.bool)
    flag[:, 0] = True
    return p, v, flag


def test_starts_as_the_model_without_an_obstacle_response():
    world = model(open_head=False)
    p, v, flag = scene()
    torch.nn.init.normal_(world.response[-1].weight, std=.1)
    acts = torch.randn(2, N-1+S, 2)
    off = model(on=False, open_head=False)
    off.load_state_dict({k: x for k, x in world.state_dict().items() if not k.startswith('horizon_')})
    off.obstacle_response = False
    assert torch.allclose(rollout_state(world, slot_state(world, v, p), acts, S, flag),
                          rollout_state(off, slot_state(off, v, p), acts, S, flag), atol=1e-6)


def test_a_plan_beyond_24_px_gives_exactly_no_response():
    world = model()
    p, v, flag = scene(gap=26.)
    p[:, :, 3] = torch.tensor([60., 60.])
    acts = torch.zeros(2, N-1+S, 2)                        # the robot stays put, every obstacle beyond 24 px
    states = slot_state(world, v, p)
    rolled = rollout_state(world, states, acts, S, flag)
    world.obstacle_response = False
    bare = rollout_state(world, states, acts, S, flag)
    assert torch.equal(rolled, bare)


def test_a_near_plan_moves_the_obstacles_and_never_the_robot():
    world = model()
    p, v, flag = scene()
    acts = torch.randn(2, N-1+S, 2)
    states = slot_state(world, v, p)
    rolled = rollout_state(world, states, acts, S, flag)
    world.obstacle_response = False
    bare = rollout_state(world, states, acts, S, flag)
    moved = (rolled-bare)[..., -2:].abs()
    assert moved[:, :, 0].max() == 0                       # the robot's slot is untouched
    assert moved[:, :, 1:3].max() > 0                      # the near obstacles respond
    assert torch.equal(rolled[..., :-2], bare[..., :-2])   # only positions change
    no_robot = rollout_state(model(), states, acts, S, torch.zeros_like(flag))
    world.obstacle_response = True
    assert torch.equal(no_robot, rollout_state(world, states, acts, S, torch.zeros_like(flag)) * 1)


def test_the_response_at_horizon_k_reads_only_plan_steps_up_to_k():
    world = model()
    p, v, flag = scene()
    states = slot_state(world, v, p)
    acts = torch.randn(2, N-1+S, 2)
    later = acts.clone()
    later[:, N-1+3:] += 2.                                 # plan steps 4.. changed
    a, b = rollout_state(world, states, acts, S, flag), rollout_state(world, states, later, S, flag)
    assert torch.allclose(a[:, :3], b[:, :3])              # horizons 1-3 unchanged
    assert not torch.allclose(a[:, 3:], b[:, 3:])


def test_one_step_predictions_carry_no_obstacle_response():
    world = model()
    p, v, flag = scene()
    states, acts = slot_state(world, v, p), torch.randn(2, N, 2)
    a = predict_state(world, states, acts, flag=flag)
    b = predict_state(world, states, torch.zeros_like(acts), flag=flag)
    assert torch.allclose(a[:, :, 1:], b[:, :, 1:])        # the action reaches no obstacle in one step
    assert not torch.allclose(a[:, :, 0], b[:, :, 0])      # the robot's own head still moves it


def test_gradients_reach_the_recurrence_and_not_through_its_inputs():
    world = model()
    p, v, flag = scene()
    states = slot_state(world, v, p)
    rolled = rollout_state(world, states, torch.randn(2, N-1+S, 2), S, flag)
    hist = states.clone().requires_grad_(True)
    d = horizon_response_of(world, hist, rolled.detach(), torch.randn(2, S, 2), flag)
    d.abs().sum().backward()
    assert world.horizon_gates.weight.grad.abs().sum() > 0 and world.horizon_out.weight.grad.abs().sum() > 0
    assert hist.grad is None or hist.grad.abs().sum() == 0


def test_mean_ablation_gives_each_task_one_obstacle_response():
    world = model()
    p, v, flag = scene()
    states = slot_state(world, v, p).repeat(2, 1, 1, 1)                         # 2 tasks x 2 candidates
    flag = flag.repeat(2, 1)
    acts = torch.randn(4, N-1+S, 2)
    rolled = rollout_state(world, states, acts, S, flag)
    world.obstacle_response, world.response_group = False, 2
    bare = rollout_state(world, states, acts, S, flag)
    world.obstacle_response = 'mean'
    mean = rollout_state(world, states, acts, S, flag)
    d, dm = (rolled-bare)[..., -2:], (mean-bare)[..., -2:]
    assert torch.allclose(dm[0], dm[1]) and torch.allclose(dm[0], (d[0]+d[1])/2, atol=1e-6)


def test_needs_the_action_blind_setting():
    import pytest
    with pytest.raises(ValueError):
        SlotWorldModel(SlotWorldConfig(slot_dim=D, slots=K, raw_slots=True, relative=True, self_flag=True, interaction=True,
                                       horizon_response=True))


def test_the_one_step_term_sees_the_rollouts_first_step():
    """P94c: with `horizon_first` the one-step prediction carries the recurrence's first step, exactly the rollout's."""
    world = model()
    p, v, flag = scene()
    states, acts = slot_state(world, v, p), torch.randn(2, N, 2)
    one = predict_state(world, states, acts, flag=flag, horizon_first=True)[:, -1]
    roll = rollout_state(world, states, acts, 1, flag)[:, 0]
    assert torch.allclose(one, roll, atol=1e-6)
    plain = predict_state(world, states, acts, flag=flag)[:, -1]
    assert not torch.allclose(one[:, 1:3], plain[:, 1:3])  # the near obstacles respond in one step
    assert torch.equal(one[:, 0], plain[:, 0])              # the robot's slot is the same


def moving(gap=5.):
    """`scene` with each slot having moved over the history, so its last two steps are not zero."""
    p, v, flag = scene(gap)
    drift = torch.randn(2, 1, K, 2)
    return p+drift*torch.arange(N).float()[None, :, None, None]-drift*(N-1), v, flag


def test_with_history_a_plan_beyond_24_px_still_gives_exactly_no_response():
    world = model(past=True)
    p, v, flag = moving(gap=30.)
    p[:, :, 3] = p[:, :, 3].clamp(max=63.)
    acts = torch.zeros(2, N-1+S, 2)
    states = slot_state(world, v, p)
    rolled = rollout_state(world, states, acts, S, flag)
    world.obstacle_response = False
    assert torch.equal(rolled, rollout_state(world, states, acts, S, flag))


def test_with_history_the_one_step_term_sees_the_rollouts_first_step():
    world = model(past=True)
    p, v, flag = moving()
    states, acts = slot_state(world, v, p), torch.randn(2, N, 2)
    one = predict_state(world, states, acts, flag=flag, horizon_first=True)[:, -1]
    assert torch.allclose(one, rollout_state(world, states, acts, 1, flag)[:, 0], atol=1e-6)


def test_the_history_changes_the_response():
    world = model(past=True)
    p, v, flag = moving()
    still, _, _ = scene()
    still[:, -1] = p[:, -1]                                  # the same moment, a history at rest
    acts = torch.randn(2, N-1+S, 2)
    a = rollout_state(world, slot_state(world, v, p), acts, S, flag)
    b = rollout_state(world, slot_state(world, v, still), acts, S, flag)
    world.obstacle_response = False
    da = a-rollout_state(world, slot_state(world, v, p), acts, S, flag)
    db = b-rollout_state(world, slot_state(world, v, still), acts, S, flag)
    assert not torch.allclose(da[:, :, 1:3], db[:, :, 1:3])

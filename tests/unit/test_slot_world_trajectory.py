"""P106: `trajectory_head` gives every rollout's positions open loop from the history's last frame and the plan:
holding still at birth, independent of the predictor's own rolled-out positions, causal in the plan, and trained."""
import torch

from go2nav.models.slot_world import SlotWorldConfig, SlotWorldModel, raw_world_losses, rollout_state, trajectory_of


def model(**kw):
    torch.manual_seed(0)
    return SlotWorldModel(SlotWorldConfig(**(dict(slot_dim=8, slots=4, raw_slots=True, loss='l1', relative=True,
                                                   position_fourier=True, slot_identity=True, step_scale=True, action_dim=3,
                                                   history=3, trajectory_head=True, rollout_detach=True) | kw)))


def inputs():
    g = torch.Generator().manual_seed(1)
    return torch.rand(2, 3, 4, 10, generator=g), torch.randn(2, 2+5, 3, generator=g)


def opened(world):
    torch.nn.init.normal_(world.trajectory_out.weight, std=.1)
    torch.nn.init.normal_(world.state_out.weight, std=.1)
    return world


def test_holds_still_at_birth():
    states, acts = inputs()
    with torch.no_grad():
        rolled = rollout_state(model(), states, acts, 5)
    assert torch.equal(rolled[..., -2:], states[:, -1:, :, -2:].expand(-1, 5, -1, -1))


def test_positions_are_open_loop_and_causal():
    world = opened(model())
    states, acts = inputs()
    with torch.no_grad():
        a = rollout_state(world, states, acts, 5)
        for blk in world.predictor.layers:                       # the predictor changed: the positions do not
            for p in blk.parameters():
                p.add_(.1)
        b = rollout_state(world, states, acts, 5)
        assert torch.allclose(a[..., -2:], b[..., -2:]) and not torch.allclose(a[..., :-2], b[..., :-2])
        later = acts.clone()
        later[:, -1] += 1.                                       # the last horizon's command
        d0, d1 = trajectory_of(world, states, acts[:, 2:]), trajectory_of(world, states, later[:, 2:])
    assert torch.allclose(d0[:, :-1], d1[:, :-1]) and (d0[:, -1]-d1[:, -1]).abs().max() > 1e-4


def test_the_rollout_term_trains_the_head():
    world = opened(model())
    g = torch.Generator().manual_seed(2)
    terms = raw_world_losses(world, torch.randn(2, 8, 4, 8, generator=g), torch.rand(2, 8, 4, 2, generator=g)*64,
                             torch.rand(2, 8, 4, generator=g)*10, torch.randn(2, 7, 3, generator=g), 5)
    terms['world'].backward()
    assert world.trajectory_cell.weight_ih.grad.abs().max() > 0 and world.trajectory_in[0].weight.grad.abs().max() > 0


def test_trajectory_detach_trains_each_horizon_s_own_increment_only():
    """P107: horizon h's displacement is the sum of h increments, but its gradient reaches only the last one."""
    states, acts = inputs()
    for cut, times in ((False, 5), (True, 1)):
        world = opened(model(trajectory_detach=cut))
        d = trajectory_of(world, states, acts[:, 2:])            # 5 horizons
        d[:, -1].sum().backward()
        assert torch.allclose(world.trajectory_out.bias.grad, torch.full((2,), float(times*2*4)))
        assert world.trajectory_in[0].weight.grad.abs().max() > 0
    with torch.no_grad():
        assert torch.equal(rollout_state(model(trajectory_detach=True), states, acts, 5)[..., -2:],
                           states[:, -1:, :, -2:].expand(-1, 5, -1, -1))

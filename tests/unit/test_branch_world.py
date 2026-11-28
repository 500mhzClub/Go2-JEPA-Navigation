"""P110: `branch_world_losses` trains the world loss on a moment's history followed by one of its tapes, as an episode
window: the same value as `raw_world_losses` on that window, and a gradient."""
import torch

from go2nav.models.slot_world import SlotWorldConfig, SlotWorldModel, raw_world_losses
from go2nav.training.world_cached import branch_world_losses


def test_branch_window_is_history_then_tape():
    torch.manual_seed(0)
    world = SlotWorldModel(SlotWorldConfig(slot_dim=8, slots=4, raw_slots=True, loss='l1', relative=True,
                                           position_fourier=True, slot_identity=True, step_scale=True, action_dim=3,
                                           history=3))
    torch.nn.init.normal_(world.state_out.weight, std=.1)
    g = torch.Generator().manual_seed(1)
    b = dict(hist_vectors=torch.randn(1, 1, 3, 4, 8, generator=g), hist_positions=torch.rand(1, 1, 3, 4, 2, generator=g)*64,
             hist_masses=torch.rand(1, 1, 3, 4, generator=g)*5, hist_actions=torch.randn(1, 1, 2, 3, generator=g)*.1,
             branch_vectors=torch.randn(1, 1, 1, 16, 4, 8, generator=g), branch_positions=torch.rand(1, 1, 1, 16, 4, 2, generator=g)*64,
             branch_masses=(torch.rand(1, 1, 1, 16, 4, generator=g) > .3).float(), branch_actions=torch.randn(1, 1, 1, 16, 3, generator=g)*.1)
    got = branch_world_losses(world, b, 2, 4, torch.Generator().manual_seed(2), True)
    v = torch.cat((b['hist_vectors'][0, 0], b['branch_vectors'][0, 0, 0, :4]))[None].expand(2, -1, -1, -1)
    p = torch.cat((b['hist_positions'][0, 0], b['branch_positions'][0, 0, 0, :4]))[None].expand(2, -1, -1, -1)
    w = torch.cat(((b['hist_masses'][0, 0] >= 1.).float(), b['branch_masses'][0, 0, 0, :4]))[None].expand(2, -1, -1)
    a = torch.cat((b['hist_actions'][0, 0], b['branch_actions'][0, 0, 0, :4]))[None].expand(2, -1, -1)
    assert torch.allclose(got, raw_world_losses(world, v, p, w, a, 4)['world'])
    got.backward()
    assert world.state_in.weight.grad.abs().max() > 0


def test_input_noise_moves_the_inputs_not_the_targets():
    """P111: with noise the loss changes (the inputs move) but noise 0 gives the plain loss, and the targets stay true:
    a model that copies its input frame errs more when its inputs are noisy."""
    torch.manual_seed(0)
    world = SlotWorldModel(SlotWorldConfig(slot_dim=8, slots=4, raw_slots=True, loss='l1', relative=True,
                                           position_fourier=True, slot_identity=True, step_scale=True, action_dim=3,
                                           history=3))
    g = torch.Generator().manual_seed(3)
    v = torch.randn(2, 3+4, 4, 8, generator=g).cumsum(1)*.01
    p = 32+torch.randn(2, 3+4, 4, 2, generator=g).cumsum(1)
    w, a = torch.ones(2, 3+4, 4), torch.zeros(2, 6, 3)
    plain = raw_world_losses(world, v, p, w, a, 4)['world']
    assert torch.allclose(raw_world_losses(world, v, p, w, a, 4, noise=0.)['world'], plain)
    torch.manual_seed(1)
    noisy = raw_world_losses(world, v, p, w, a, 4, noise=3.)['world']
    assert noisy > plain

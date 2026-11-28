"""P114a: `size_channel` gives the vector's last channel (the slot's log size) its own term in the world loss: without
it the loss is unchanged, and a size error alone costs as much as it would in a channel of its own."""
import torch

from go2nav.models.slot_world import SlotWorldConfig, SlotWorldModel, raw_world_losses


def model(sized):
    torch.manual_seed(0)
    world = SlotWorldModel(SlotWorldConfig(slot_dim=9, slots=4, raw_slots=True, loss='l1', relative=True,
                                           position_fourier=True, slot_identity=True, step_scale=True, action_dim=3,
                                           history=3, size_channel=sized))
    torch.nn.init.normal_(world.state_out.weight, std=.1)
    return world


def test_the_size_channel_has_its_own_term():
    g = torch.Generator().manual_seed(1)
    v = torch.randn(2, 7, 4, 9, generator=g)
    v[..., -1] = 3.+.5*torch.randn(2, 7, 4, generator=g)             # a log size
    p = 32+torch.randn(2, 7, 4, 2, generator=g).cumsum(1)
    w, a = torch.ones(2, 7, 4), torch.randn(2, 6, 3, generator=g)*.1
    plain, sized = model(False), model(True)
    sized.load_state_dict(plain.state_dict())
    lp, ls = raw_world_losses(plain, v, p, w, a, 4), raw_world_losses(sized, v, p, w, a, 4)
    assert ls['world'] > lp['world']                                   # the size now weighs as a part of its own
    ls['world'].backward()
    assert sized.state_out.weight.grad[8].abs().max() > 0             # the size channel's output row learns

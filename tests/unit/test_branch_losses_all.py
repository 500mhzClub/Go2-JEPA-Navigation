"""P95: the counterfactual term over every tape of a moment, each about the tapes' mean."""
import torch

from go2nav.models.slot_world import SlotWorldConfig, SlotWorldModel
from go2nav.training.world_cached import branch_losses_all

E, M, T, S, K, D, N = 3, 2, 4, 8, 4, 8, 3


def setup(same=False):
    torch.manual_seed(0)
    world = SlotWorldModel(SlotWorldConfig(slot_dim=D, slots=K, raw_slots=True, loss='l1', relative=True,
                                           position_fourier=True, self_flag=True, interaction=True, slot_identity=True,
                                           action_blind=True, history=N))
    torch.nn.init.normal_(world.response[-1].weight, std=.1)
    pos = 20+10*torch.rand(E, M, N, K, 2)
    acts = torch.randn(E, M, T, S, 2)
    out = pos[:, :, -1:, None]+torch.randn(E, M, T, S, K, 2).cumsum(3)
    if same:
        acts, out = acts[:, :, :1].expand_as(acts).clone(), out[:, :, :1].expand_as(out).clone()
    me = torch.zeros(E, M, K, dtype=torch.bool)
    me[..., 0] = True
    b = dict(hist_vectors=torch.randn(E, M, N, K, D), hist_positions=pos, hist_masses=torch.full((E, M, N, K), 20.),
             hist_actions=torch.randn(E, M, N-1, 2), branch_actions=acts, branch_positions=out,
             branch_vectors=torch.randn(E, M, 1, S, K, D).expand(E, M, T, S, K, D).clone(),
             branch_masses=torch.full((E, M, T, S, K), 20.), me=me, not_self=(~me).float())
    return world, b, (torch.arange(E), torch.zeros(E, dtype=torch.long))


def test_identical_tapes_give_no_loss():
    world, b, idx = setup(same=True)
    assert float(branch_losses_all(world, b, idx, S)) < 1e-6


def test_the_order_of_the_tapes_does_not_matter():
    world, b, idx = setup()
    a = branch_losses_all(world, b, idx, S)
    perm = torch.tensor([2, 0, 3, 1])
    c = {k: (x[:, :, perm] if k.startswith('branch_') else x) for k, x in b.items()}
    assert torch.allclose(a, branch_losses_all(world, c, idx, S), atol=1e-5)


def test_it_trains_the_response_head():
    world, b, idx = setup()
    branch_losses_all(world, b, idx, S).backward()
    assert world.response[-1].weight.grad.abs().sum() > 0

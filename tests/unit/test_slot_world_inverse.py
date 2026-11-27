"""P99e: inverse dynamics on the forecast. The head reads slot positions and predicted steps only, ignores slot order
and empty slots, and its gradient reaches the predictor."""
import pytest
import torch

from go2nav.models.slot_world import SlotWorldConfig, SlotWorldModel, inverse_actions, raw_world_losses


def model(weight=1.):
    torch.manual_seed(0)
    config = SlotWorldConfig(slot_dim=8, slots=4, raw_slots=True, loss='l1', relative=True, position_fourier=True,
                             slot_identity=True, action_dim=3, history=3, inverse_weight=weight)
    return SlotWorldModel(config)


def window(t=5):
    g = torch.Generator().manual_seed(1)
    slots, positions = torch.randn(2, t, 4, 8, generator=g), torch.rand(2, t, 4, 2, generator=g)*64
    mass = torch.ones(2, t, 4)
    return slots, positions, mass, torch.randn(2, t-1, 3, generator=g)


def test_adds_the_term_at_its_weight():
    terms = raw_world_losses(model(2.), *window(), 2)
    assert 'inverse' in terms
    assert torch.allclose(terms['world'], terms['pred']+terms['rollout']+2.*terms['inverse'])
    assert 'inverse' not in raw_world_losses(model(0.), *window(), 2)


def test_ignores_slot_order_and_empty_slots():
    world = model()
    g = torch.Generator().manual_seed(2)
    pos, steps = torch.rand(2, 3, 4, 2, generator=g), torch.randn(2, 3, 4, 2, generator=g)
    held = torch.ones(2, 3, 4, dtype=torch.bool)
    held[:, :, 3] = False
    with torch.no_grad():
        base = inverse_actions(world, pos, steps, held)
        order = torch.tensor([2, 0, 1, 3])
        assert torch.allclose(base, inverse_actions(world, pos[:, :, order], steps[:, :, order], held[:, :, order]), atol=1e-6)
        moved = steps.clone()
        moved[:, :, 3] += 5.
        assert torch.allclose(base, inverse_actions(world, pos, moved, held), atol=1e-6)


def test_the_gradient_reaches_the_predictor():
    world = model()
    terms = raw_world_losses(world, *window(), 2)
    terms['inverse'].backward()
    assert world.state_out.weight.grad.abs().max() > 0
    assert world.inverse_rho[-1].weight.grad.abs().max() > 0


def test_needs_raw_slots():
    with pytest.raises(ValueError):
        SlotWorldModel(SlotWorldConfig(slot_dim=8, slots=4, action_dim=3, inverse_weight=1.))

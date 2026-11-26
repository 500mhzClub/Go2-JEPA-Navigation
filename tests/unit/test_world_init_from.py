"""P95/P96: starting from a trained world model (`init_from`), with a new head beside it, and training only some modules
(`train_only`)."""
import pytest
import torch

from go2nav.models.slot_world import SlotWorldConfig, SlotWorldModel
from go2nav.training.world_cached import branch_losses_all, init_from, train_only
from test_branch_losses_all import setup, S

BASE = dict(slot_dim=8, slots=4, raw_slots=True, loss='l1', relative=True, position_fourier=True, self_flag=True,
            interaction=True, slot_identity=True, action_blind=True, history=3)


def trained(**extra):
    torch.manual_seed(1)
    world = SlotWorldModel(SlotWorldConfig(**BASE, **extra))
    for q in world.parameters():
        q.data.add_(torch.randn_like(q))
    return {'config': world.config.to_dict(), 'model': world.state_dict()}


def test_same_configuration_loads_everything():
    start = trained()
    torch.manual_seed(2)
    world = SlotWorldModel(SlotWorldConfig(**BASE))
    assert init_from(world, start) == []
    assert all(torch.equal(q, start['model'][k]) for k, q in world.state_dict().items())


def test_a_new_horizon_head_keeps_its_fresh_start_and_the_rest_loads():
    start = trained()
    torch.manual_seed(2)
    world = SlotWorldModel(SlotWorldConfig(**BASE, horizon_response=True))
    fresh = {k: q.clone() for k, q in world.state_dict().items() if k.startswith('horizon_')}
    missing = init_from(world, start)
    assert missing == sorted(fresh) and missing
    for k, q in world.state_dict().items():
        assert torch.equal(q, fresh[k] if k.startswith('horizon_') else start['model'][k])
    assert not world.horizon_out.weight.any()                                  # still the zero start


def test_any_other_difference_is_refused():
    start = trained()
    for extra in (dict(history=4), dict(relative=False, action_blind=False)):
        with pytest.raises(AssertionError, match='init'):
            init_from(SlotWorldModel(SlotWorldConfig(**(BASE | extra))), start)
    with pytest.raises(AssertionError, match='init'):                         # a head in the start, not in the model
        init_from(SlotWorldModel(SlotWorldConfig(**BASE)), trained(horizon_response=True))


def test_train_only_a_list_of_modules():
    world = SlotWorldModel(SlotWorldConfig(**BASE, horizon_response=True))
    train_only(world, 'horizon_gates,horizon_cand,horizon_out')
    on = {k for k, q in world.named_parameters() if q.requires_grad}
    assert on and all(k.startswith('horizon_') for k in on)
    assert on == {k for k, _ in world.named_parameters() if k.startswith('horizon_')}
    train_only(world, 'response')
    assert {k.split('.')[0] for k, q in world.named_parameters() if q.requires_grad} == {'response'}
    with pytest.raises(AssertionError, match='no module'):
        train_only(world, 'horizon')


def test_the_horizon_head_alone_trains_from_the_all_tapes_term():
    world, b, idx = setup()
    start = {'config': world.config.to_dict(), 'model': world.state_dict()}
    new = SlotWorldModel(SlotWorldConfig(**(world.config.to_dict() | {'horizon_response': True})))
    init_from(new, start)
    train_only(new, 'horizon_gates,horizon_cand,horizon_out')
    branch_losses_all(new, b, idx, S).backward()
    grads = {k: q.grad for k, q in new.named_parameters() if q.grad is not None}
    assert grads and all(k.startswith('horizon_') for k in grads)                # nothing else trains
    assert grads['horizon_out.weight'].abs().sum() > 0                           # the zero start still gets a gradient

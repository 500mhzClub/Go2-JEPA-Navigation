"""P97e: AdaSlot's keep-or-drop gate in the slot model (`keep_gate`), on MESH's assignment with moving layers."""
from dataclasses import replace

import torch

from go2nav.models.object_slots import ObjectSlots, SlotConfig, gate_masks
from go2nav.training.object_slots import losses

SMALL = SlotConfig(slots=3, dim=16, width=8, features=8, hidden=16, first_iterations=2, iterations=1, reach=8.,
                   knots=9, heads=2, mlp=32, size=16, masks='attention', decoder_kernel=1, scale_locality=True,
                   assignment='mesh', rebuild='move', mesh_noise=0.)


def window(b=2, t=4, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.rand(b, t, 3, 16, 16, generator=g)*2-1, torch.zeros(b, t-1, 2)


def pair(keep_init):
    torch.manual_seed(0)
    plain = ObjectSlots(SMALL)
    gated = ObjectSlots(replace(SMALL, keep_gate=True, keep_init=keep_init))
    missing, unexpected = gated.load_state_dict(plain.state_dict(), strict=False)
    assert not unexpected and all(k.startswith('keep.') for k in missing)
    return plain.eval(), gated.eval()


def test_gate_masks_renormalises_and_all_kept_changes_nothing():
    masks = torch.rand(2, 3, 4, 10).softmax(2)
    assert torch.allclose(gate_masks(masks, torch.ones(2, 3, 3)), masks, atol=1e-6)
    keep = torch.ones(2, 3, 3)
    keep[:, :, 1] = 0
    gated = gate_masks(masks, keep)
    assert not gated[:, :, 2].any() and torch.allclose(gated.sum(2), torch.ones(2, 3, 10), atol=1e-6)


def test_every_slot_kept_is_the_model_without_a_gate():
    plain, gated = pair(10.)
    pixels, actions = window()
    a = plain(pixels, actions, torch.Generator().manual_seed(1))
    b = gated(pixels, actions, torch.Generator().manual_seed(1))
    assert (gated.last_keep == 1).all()
    for x, y in zip(a, b):
        assert torch.allclose(x, y, atol=1e-4)
    assert torch.allclose(plain.masks(*a[:3]), gated.masks(*b[:3]), atol=1e-4)


def test_every_slot_dropped_leaves_only_the_nothing():
    plain, gated = pair(-10.)
    pixels, actions = window()
    slots, positions, attention, mass = gated(pixels, actions, torch.Generator().manual_seed(1))
    assert (gated.last_keep == 0).all()
    masks = gated.masks(slots, positions, attention)
    assert float(masks[:, :, 1:].max()) < 1e-6                                   # the masks: the nothing's alone
    kept_mass = plain(pixels, actions, torch.Generator().manual_seed(1))[3]
    assert float(mass.sum()) < .25*float(kept_mass.sum())                        # the plan: DROPPED_CAPACITY's share


def test_the_cost_reaches_the_gate_and_counts_the_slots_kept():
    torch.manual_seed(0)
    model = ObjectSlots(replace(SMALL, keep_gate=True)).train()
    model.gate_noise = False
    pixels, actions = window()
    loss, terms = losses(model, pixels, actions, .02, torch.Generator().manual_seed(1), both_ways=True, keep_weight=.1)
    assert abs(float(terms['kept'])-3.) < 1e-6                                   # keep_init 2: every slot kept
    loss.backward()
    assert model.keep[-1].bias.grad is not None and float(model.keep[-1].bias.grad) > 0   # the cost pushes towards drop


def test_the_gate_samples_while_training_and_is_fixed_in_evaluation():
    torch.manual_seed(0)
    model = ObjectSlots(replace(SMALL, keep_gate=True, keep_init=0.))
    slots = torch.randn(4, 3, 16)
    model.train()
    draws = torch.stack([model.gate(slots, torch.Generator().manual_seed(i))[0] for i in range(40)])
    assert 0 < float(draws.mean()) < 1                                          # p = 1/2: both outcomes occur
    model.eval()
    a, b = model.gate(slots)[0], model.gate(slots)[0]
    assert torch.equal(a, b)


def test_gradients_stay_bounded_with_slots_dropped():
    torch.manual_seed(0)
    model = ObjectSlots(replace(SMALL, keep_gate=True)).train()
    model.gate_noise = False
    with torch.no_grad():                                                   # half the slots dropped, half kept
        model.keep[-1].weight.normal_(0, 1.)
        model.keep[-1].bias.zero_()
    pixels, actions = window(b=4)
    loss, terms = losses(model, pixels, actions, .02, torch.Generator().manual_seed(1), both_ways=True, keep_weight=1e-3)
    assert 0 < float(terms['kept']) < 3
    loss.backward()
    norm = torch.sqrt(sum((q.grad**2).sum() for q in model.parameters() if q.grad is not None))
    assert torch.isfinite(norm) and float(norm) < 100                       # the first run's capacity gate gave 1e5

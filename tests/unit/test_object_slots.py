"""P38's slots (`models.object_slots`): positions are centres of mass, masks are at most 1, every parameter learns
once woken, scoring repeats with a fixed seed, and the carry starts as the identity."""
import torch

from go2nav.models.object_slots import ObjectSlots, PositionalSlotAttention, SlotConfig, grid
from go2nav.training.object_slots import losses

SMALL = SlotConfig(slots=3, dim=16, width=8, features=8, hidden=16, first_iterations=2, iterations=1, reach=8.,
                   knots=9, heads=2, mlp=32, size=16)


def window(b=2, t=4, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.rand(b, t, 3, 16, 16, generator=g)*2-1, torch.randn(b, t-1, 2, generator=g)


def test_positions_are_the_attention_centres_of_mass():
    torch.manual_seed(0)
    model = ObjectSlots(SMALL)
    pixels, actions = window()
    _, positions, attention, mass = model(pixels, actions, torch.Generator().manual_seed(1))
    own = attention[:, :, 1:]
    centres = grid(16, pixels.device)
    expected = torch.einsum('btkn,nc->btkc', own, centres)/own.sum(-1, keepdim=True)
    assert torch.allclose(positions, expected, atol=1e-3)
    assert torch.allclose(mass, own.sum(-1))


def test_attention_sums_to_one_and_masks_stay_in_range():
    torch.manual_seed(0)
    model = ObjectSlots(SMALL)
    pixels, actions = window()
    _, _, attention, _ = model(pixels, actions)
    assert torch.allclose(attention.sum(2), torch.ones_like(attention[:, :, 0]), atol=1e-5)
    rebuilt, m = model.rebuild(pixels, attention)
    assert rebuilt.shape == pixels[:, 1:].shape
    assert float(m.min()) >= 0 and float(m.max()) <= 1


def test_every_parameter_learns_once_woken():
    torch.manual_seed(0)
    model = ObjectSlots(SMALL)
    optimiser = torch.optim.Adam(model.parameters(), lr=1e-2)
    for step in range(4):                    # AdaLN-zero and the zero-initialised carry heads wake after a step
        pixels, actions = window(seed=step)
        loss, _ = losses(model, pixels, actions, .02, torch.Generator().manual_seed(step))
        optimiser.zero_grad()
        loss.backward()
        if step < 3:
            optimiser.step()
    dead = [n for n, p in model.named_parameters() if p.grad is None or not torch.isfinite(p.grad).all()
            or float(p.grad.abs().max()) == 0]
    assert not dead, dead


def test_scoring_repeats_with_a_fixed_seed():
    torch.manual_seed(0)
    model = ObjectSlots(SMALL).eval()
    pixels, actions = window()
    with torch.no_grad():
        a = model(pixels, actions, torch.Generator().manual_seed(7))
        b = model(pixels, actions, torch.Generator().manual_seed(7))
    assert all(torch.equal(x, y) for x, y in zip(a, b))


def test_the_carry_starts_as_the_identity():
    torch.manual_seed(0)
    model = ObjectSlots(SMALL)
    slots, positions = torch.randn(2, 3, 16), torch.rand(2, 3, 2)*16
    new_slots, new_positions = model.carry(slots, positions, torch.randn(2, 2))
    assert torch.equal(new_slots, slots) and torch.equal(new_positions, positions)


def test_the_distance_profile_interpolates():
    attention = PositionalSlotAttention(SMALL)
    with torch.no_grad():
        attention.profile.copy_(torch.arange(9.))                 # one a knot: 1 px a knot over 0-8 px
    d = torch.tensor([0., .5, 3.25, 8., 20.])
    assert torch.allclose(attention.locality(d), torch.tensor([0., .5, 3.25, 8., 8.]))


def test_the_measures_score_the_truth_as_perfect():
    import numpy as np
    from go2nav.eval import slot_bench as sb
    from go2nav.sim import reactive_balls as world
    ep, _ = world.episodes(np.random.default_rng(3), 6, 40, hard=True, obstacles=5, counts=(1, 5))
    e, t0 = sb.moments(6, 40)
    truth = sb.truth_of(ep, e, sb.window_frames(t0))
    obstacles = np.where(truth[1][:, None, :, None], truth[0], np.nan)
    as_slots = np.concatenate((truth[3][:, :, None], obstacles), 2)
    perfect = sb.measure(as_slots, np.isfinite(as_slots[..., 0]), as_slots, *truth)
    for key in ('found', 'identity', 'held_8', 'agent_found', 'count_right', 'obstacle_count_right'):
        assert perfect[key] == 1., (key, perfect[key])
    tracker = sb.measure(obstacles, np.isfinite(obstacles[..., 0]), obstacles, *truth,
                         agent_found=np.ones(truth[3].shape[:2], bool))
    assert tracker['found'] == 1. and tracker['count_right'] == 1. and tracker['in_use_a_frame'] == perfect['in_use_a_frame']
    assert tracker['obstacle_count_right'] == 1.
    blind = sb.measure(as_slots+200., np.isfinite(as_slots[..., 0]), as_slots+200., *truth)   # off the frame
    assert blind['found'] == 0. and blind['agent_found'] == 0.


def test_linear_layers_in_row_blocks_match_one_call():
    from go2nav.models.object_slots import by_rows
    torch.manual_seed(0)
    layer = torch.nn.Sequential(torch.nn.Linear(8, 16), torch.nn.ReLU(), torch.nn.Linear(16, 4))
    x = torch.randn(10, 7, 8)
    assert torch.allclose(by_rows(layer, x, rows=20), layer(x)) and by_rows(layer, x, rows=20).shape == (10, 7, 4)
    assert torch.equal(by_rows(layer, x[:1], rows=3), layer(x[:1]))           # a block is never under one leading row


def test_decoded_masks_are_at_most_one_and_blocks_match_one_call():
    import go2nav.models.object_slots as m
    torch.manual_seed(0)
    model = ObjectSlots(SMALL)
    pixels, actions = window()
    slots, positions, attention, _ = model(pixels, actions, torch.Generator().manual_seed(1))
    masks = model.masks(slots, positions, attention)
    assert masks.shape == attention.shape and torch.allclose(masks.sum(2), torch.ones_like(masks[:, :, 0]), atol=1e-5)
    rows, m.ROWS = m.ROWS, SMALL.slots*16*16                  # one frame a block
    try:
        blocked = model.masks(slots, positions, attention)
    finally:
        m.ROWS = rows
    assert torch.allclose(blocked, masks, atol=1e-6)


def test_all_or_nothing_masks_round_the_rebuilding_but_pass_gradients():
    from dataclasses import replace
    torch.manual_seed(0)
    hard = ObjectSlots(replace(SMALL, masks='attention', hard_masks=True))
    pixels, actions = window()
    slots, positions, attention, _ = hard(pixels, actions, torch.Generator().manual_seed(1))
    seen = {}
    hook = hard.decoder[0].register_forward_hook(lambda mod, inp, out: seen.update(mixed=inp[0].detach()))
    rebuilt, m = hard.rebuild(pixels, hard.masks(slots, positions, attention))
    hook.remove()
    f = hard.features(pixels.flatten(0, 1)).unflatten(0, pixels.shape[:2])
    used = (m > .5).float()
    expected = ((1-used[:, :1])*(1-used[:, 1:])*f[:, :1]+used[:, 1:]*f[:, 1:]).flatten(0, 1)
    assert torch.allclose(seen['mixed'], expected, atol=1e-6)                   # the decoder sees rounded masks
    rebuilt.square().mean().backward()
    assert hard.attention.q.weight.grad is not None and float(hard.attention.q.weight.grad.abs().sum()) > 0


def test_the_per_pixel_decoder_rebuilds_each_pixel_from_its_own_features():
    from dataclasses import replace
    torch.manual_seed(0)
    model = ObjectSlots(replace(SMALL, masks='attention', hard_masks=True, decoder_kernel=1))
    mixed = torch.randn(2, SMALL.features, 16, 16, requires_grad=True)
    out = model.decoder(mixed)
    out[0, :, 5, 7].sum().backward()
    reach = mixed.grad[0].abs().sum(0)
    assert float(reach[5, 7]) > 0 and float(reach.sum()-reach[5, 7]) == 0 and float(mixed.grad[1].abs().sum()) == 0


def test_the_boundary_charges_a_split_disc_and_not_a_shared_pair():
    from go2nav.training.object_slots import boundary
    c = torch.arange(16.)+.5
    def disc(x, y, half=None):
        m = (((c[None, :]-x)**2+(c[:, None]-y)**2) < 9).float()
        if half == 'left':
            m = m*(c[None, :] < x)
        if half == 'right':
            m = m*(c[None, :] >= x)
        return m
    def masks(*slots):                                 # (1, 1, 1 + K, 256): the nothing first
        a = torch.stack(slots)
        return torch.cat(((1-a.sum(0, keepdim=True)).clamp(0, 1), a))[None, None].flatten(-2)
    empty = torch.zeros(16, 16)
    whole = boundary(masks(disc(5, 5), empty), 16)
    split = boundary(masks(disc(5, 5, 'left'), disc(5, 5, 'right')), 16)
    one_each = boundary(masks(disc(4, 4), disc(11, 11)), 16)
    both_in_one = boundary(masks(disc(4, 4)+disc(11, 11), empty), 16)
    assert split > whole and torch.isclose(one_each, both_in_one)


def test_the_sharing_cost_charges_soft_sharing_only():
    import math
    from go2nav.training.object_slots import sharing
    disc, other, none = torch.zeros(64), torch.zeros(64), torch.zeros(64)
    disc[:10], other[30:40] = 1., 1.
    def masks(*slots):
        a = torch.stack(slots)
        return torch.cat(((1-a.sum(0, keepdim=True)).clamp(0, 1), a))[None, None]
    whole = sharing(masks(disc, none))
    halves = sharing(masks(disc*.5, disc*.5))
    merged = sharing(masks(disc+other, none, none))
    separate = sharing(masks(disc, other, none))
    assert float(whole) < 1e-6 and float(merged) < 1e-6 and float(separate) < 1e-6
    assert math.isclose(float(halves), math.log(2)*10/64, rel_tol=1e-4)


def test_scale_relative_locality_keeps_each_slot_s_spread_and_continues():
    from dataclasses import replace
    torch.manual_seed(0)
    config = replace(SMALL, masks='attention', decoder_kernel=1, scale_locality=True, scale_init_px=4., scale_reach=8.)
    model = ObjectSlots(config)
    pixels, actions = window()
    _, positions, attention, _ = model(pixels, actions, torch.Generator().manual_seed(1))
    own = attention[:, -1, 1:]
    w = (own+1e-8)/(own.sum(-1, keepdim=True)+own.shape[-1]*1e-8)
    centres = grid(16, pixels.device)
    spread = (w*(centres[None, None]-positions[:, -1, :, None]).square().sum(-1)).sum(-1)
    expected = (spread/2).sqrt().clamp(.5, 8.)
    assert torch.allclose(model.last_scales, expected, atol=1e-4)
    assert float(model.attention.profile[0]) == 0. and float(model.attention.profile[-1]) == -32.   # -u^2 / 2 over 0-8
    state = (torch.randn(2, 3, 16), torch.rand(2, 3, 2)*16, torch.full((2, 3), 2.))
    out = model(pixels, torch.randn(2, 4, 2), state=state)
    assert out[1].shape == (2, 4, 3, 2)


def test_rebuilding_both_ways_pastes_each_frame_from_its_own_masks():
    from dataclasses import replace
    torch.manual_seed(0)
    model = ObjectSlots(replace(SMALL, masks='attention', decoder_kernel=1))
    pixels, actions = window()
    slots, positions, attention, _ = model(pixels, actions, torch.Generator().manual_seed(1))
    masks = model.masks(slots, positions, attention)
    one, m = model.rebuild(pixels, masks)
    two, m2, back = model.rebuild(pixels, masks, reverse=True)
    assert torch.equal(one, two) and torch.equal(m, m2) and back.shape == one.shape
    f = model.features(pixels.flatten(0, 1)).unflatten(0, pixels.shape[:2])
    expected = model.decoder(((1-m[:, 1:])*(1-m[:, :1])*f[:, 1:]+m[:, :1]*f[:, :1]).flatten(0, 1)).unflatten(0, back.shape[:2])
    assert torch.allclose(back, expected, atol=1e-6)


def test_sinkhorn_meets_its_marginals():
    from go2nav.models.object_slots import sinkhorn
    g = torch.Generator().manual_seed(0)
    scores = torch.randn(2, 30, 4, generator=g)*3
    log_a = torch.randn(2, 30, generator=g).log_softmax(1)+torch.log(torch.tensor(4.))
    log_b = torch.randn(2, 4, generator=g).log_softmax(1)+torch.log(torch.tensor(4.))
    u, v = sinkhorn(scores, log_a, log_b, 200)
    plan = (scores+u[..., None]+v[:, None]).exp()
    assert torch.allclose(plan.sum(1), log_b.exp(), atol=1e-5)
    assert torch.allclose(plan.sum(2), log_a.exp(), atol=1e-5)


def test_mesh_lowers_the_entropy_and_noise_parts_identical_slots():
    from go2nav.models.object_slots import minimise_entropy, sinkhorn
    g = torch.Generator().manual_seed(0)
    column = torch.randn(1, 50, 1, generator=g)
    scores = torch.cat((torch.randn(1, 50, 1, generator=g), column, column), 2)        # slots 1 and 2 identical
    log_a = torch.full((1, 50), torch.log(torch.tensor(3/50)).item())
    log_b = torch.zeros(1, 3)
    def entropy_and_gap(noise, steps):
        shift, v = minimise_entropy(scores, log_a, log_b, noise, 8., steps, 5)
        u, v = sinkhorn(scores+shift, log_a, log_b, 5, v)
        plan = (scores+shift+u[..., None]+v[:, None]).exp()
        return float(torch.special.entr(plan).mean()), float((plan[..., 1]-plan[..., 2]).abs().max())
    plain, _ = entropy_and_gap(torch.zeros_like(scores), 1)
    u, v = sinkhorn(scores, log_a, log_b, 5)
    before = float(torch.special.entr((scores+u[..., None]+v[:, None]).exp()).mean())
    after, tied = entropy_and_gap(torch.zeros_like(scores), 4)
    _, parted = entropy_and_gap(torch.randn(1, 50, 3, generator=g)*1e-3, 4)
    assert after < before
    assert tied == 0. and parted > 0.


def test_mesh_attention_sums_to_one_learns_everywhere_and_repeats():
    from dataclasses import replace
    torch.manual_seed(0)
    config = replace(SMALL, masks='attention', decoder_kernel=1, scale_locality=True, scale_init_px=4.,
                     assignment='mesh')
    model = ObjectSlots(config)
    pixels, actions = window()
    _, positions, attention, mass = model(pixels, actions, torch.Generator().manual_seed(1))
    assert torch.allclose(attention.sum(2), torch.ones_like(attention[:, :, 0]), atol=1e-5)
    own = attention[:, :, 1:]
    w = (own+1e-8)/(own.sum(-1, keepdim=True)+own.shape[-1]*1e-8)
    assert torch.allclose(positions, torch.einsum('btkn,nc->btkc', w, grid(16, pixels.device)), atol=1e-3)
    optimiser = torch.optim.Adam(model.parameters(), lr=1e-2)
    for step in range(4):
        pixels, actions = window(seed=step)
        loss, _ = losses(model, pixels, actions, .02, torch.Generator().manual_seed(step), both_ways=True)
        optimiser.zero_grad()
        loss.backward()
        if step < 3:
            optimiser.step()
    dead = [n for n, p in model.named_parameters() if p.grad is None or not torch.isfinite(p.grad).all()
            or float(p.grad.abs().max()) == 0]
    assert not dead, dead
    model.eval()
    with torch.no_grad():
        a = model(pixels, actions, torch.Generator().manual_seed(7))
        b = model(pixels, actions, torch.Generator().manual_seed(7))
    assert all(torch.equal(x, y) for x, y in zip(a, b))


def _moving_discs(shifts, size=16, owners=None):
    """Two frames of uniform background with discs moved by `shifts`, identity features and decoder, and masks with
    each disc owned by the slot in `owners` (default one each)."""
    from dataclasses import replace
    model = ObjectSlots(replace(SMALL, masks='attention', decoder_kernel=1, rebuild='move'))
    model.features, model.decoder = torch.nn.Identity(), torch.nn.Identity()
    centres = grid(size, 'cpu')
    starts = torch.tensor([[5., 8.], [11., 8.]])
    owners = owners or [0, 1]
    pixels = torch.full((1, 2, 3, size, size), -.5)
    masks = torch.zeros(1, 2, 4, size*size)
    positions = torch.zeros(1, 2, 3, 2)
    for frame in range(2):
        for disc, (start, shift) in enumerate(zip(starts, torch.tensor(shifts))):
            centre = start+frame*shift
            inside = (centres-centre).norm(dim=-1) < 2
            pixels[0, frame, :, inside.view(size, size)] = .8
            masks[0, frame, 1+owners[disc], inside] = 1.
        for slot in set(owners):
            held = [i for i, o in enumerate(owners) if o == slot]
            positions[0, frame, slot] = torch.stack([starts[i]+frame*torch.tensor(shifts[i]) for i in held]).mean(0)
    masks[:, :, 0] = 1-masks[:, :, 1:].sum(2)
    return model, pixels, masks, positions


def test_moving_layers_rebuild_a_translated_disc_exactly_both_ways():
    model, pixels, masks, positions = _moving_discs([[3., 0.], [0., 2.]])
    rebuilt, m, back = model.move(pixels, masks, positions, reverse=True)
    assert torch.allclose(rebuilt[:, 0], pixels[:, 1], atol=1e-6)
    assert torch.allclose(back[:, 0], pixels[:, 0], atol=1e-6)
    assert torch.equal(m[:, :, 0], (1-masks[:, :, 0]).view(1, 2, 16, 16))
    wrong = model.move(pixels, masks, torch.zeros_like(positions)+positions[:, :1])[0]   # no motion: wrong
    assert float((wrong-pixels[:, 1:]).abs().max()) > .5


def test_a_slot_over_two_discs_moving_apart_cannot_rebuild_them():
    model, pixels, masks, positions = _moving_discs([[-2., 0.], [2., 0.]], owners=[0, 0])
    merged = float((model.move(pixels, masks, positions)[0]-pixels[:, 1:]).square().mean())
    model, pixels, masks, positions = _moving_discs([[-2., 0.], [2., 0.]])
    apart = float((model.move(pixels, masks, positions)[0]-pixels[:, 1:]).square().mean())
    assert apart < 1e-10 and merged > 1e-2


def test_moving_layers_pass_the_gradient_to_positions_and_learn_everywhere():
    from dataclasses import replace
    model, pixels, masks, positions = _moving_discs([[1.5, 0.], [0., -.5]])
    positions = positions.clone().requires_grad_(True)
    (model.move(pixels, masks, positions)[0]-pixels[:, 1:]).square().mean().backward()
    assert float(positions.grad[0, 1].abs().sum()) > 0
    torch.manual_seed(0)
    model = ObjectSlots(replace(SMALL, masks='attention', decoder_kernel=1, scale_locality=True, scale_init_px=4.,
                                assignment='mesh', rebuild='move'))
    optimiser = torch.optim.Adam(model.parameters(), lr=1e-2)
    for step in range(4):
        pixels, actions = window(seed=step)
        loss, _ = losses(model, pixels, actions, .02, torch.Generator().manual_seed(step), both_ways=True)
        optimiser.zero_grad()
        loss.backward()
        if step < 3:
            optimiser.step()
    dead = [n for n, p in model.named_parameters() if p.grad is None or not torch.isfinite(p.grad).all()
            or float(p.grad.abs().max()) == 0]
    assert not dead, dead


def test_a_sweep_walks_an_episode_in_whole_windows_from_frame_0():
    from go2nav.training.object_slots import sweep
    assert sweep(100, 9) == list(range(0, 91, 9)) and sweep(9, 9) == [0] and sweep(20, 9) == [0, 9]


def test_carried_windows_continue_the_last_slots_and_cut_the_gradient():
    from dataclasses import replace
    torch.manual_seed(0)
    model = ObjectSlots(replace(SMALL, masks='attention', decoder_kernel=1, scale_locality=True, scale_init_px=4.,
                                assignment='mesh', rebuild='move'))
    pixels, actions = window(t=8)
    first, second = (pixels[:, :4], actions[:, :3]), (pixels[:, 4:], actions[:, 3:])        # actions: 3 + 4
    _, terms = losses(model, *first, .02, torch.Generator().manual_seed(0), both_ways=True)
    carry = terms['carry']
    assert all(x is not None and not x.requires_grad for x in carry)
    loss, terms2 = losses(model, *second, .02, torch.Generator().manual_seed(1), both_ways=True, state=carry)
    loss.backward()
    whole = model(pixels, actions, torch.Generator().manual_seed(0))[1]
    assert terms2['positions'].shape == (2, 4, 3, 2) and torch.isfinite(loss)
    assert not torch.allclose(terms2['positions'][:, 0], whole[:, 0])       # continued, not started fresh


def test_the_slot_cost_charges_a_split_disc_and_not_an_empty_slot():
    from go2nav.training.object_slots import slot_cost
    whole = torch.tensor([[[38., 0., 0.]]])
    halves = torch.tensor([[[19., 19., 0.]]])
    assert float(slot_cost(torch.zeros(1, 1, 3))) == 0.
    assert float(slot_cost(halves)) > float(slot_cost(whole))
    mass = halves.clone().requires_grad_(True)
    slot_cost(mass).backward()
    assert float(mass.grad[0, 0, 0]) > 0 and float(mass.grad[0, 0, 2]) > float(mass.grad[0, 0, 0])   # empty: steepest


def test_start_from_loads_a_trained_run_with_the_same_settings_only(tmp_path):
    from dataclasses import replace
    import pytest
    from go2nav.training.object_slots import start_from
    torch.manual_seed(0)
    trained = ObjectSlots(SMALL)
    torch.save(dict(config=SMALL.to_dict(), model=trained.state_dict(), step=7), tmp_path/'slots.pt')
    fresh = ObjectSlots(SMALL)
    assert start_from(fresh, tmp_path/'slots.pt') == 7
    assert all(torch.equal(a, b) for a, b in zip(fresh.state_dict().values(), trained.state_dict().values()))
    with pytest.raises(ValueError):
        start_from(ObjectSlots(replace(SMALL, iterations=2)), tmp_path/'slots.pt')
    assert start_from(ObjectSlots(replace(SMALL, cma_alpha=.5)), tmp_path/'slots.pt', allow=('cma_alpha',)) == 7
    with pytest.raises(ValueError):
        start_from(ObjectSlots(replace(SMALL, cma_alpha=.5)), tmp_path/'slots.pt')


def test_competition_lets_a_whole_holder_move_fully_and_a_weak_slot_barely():
    from go2nav.models.object_slots import competition
    centres = grid(16, 'cpu')
    n = len(centres)
    own = torch.zeros(1, 2, n)
    disc = (centres-torch.tensor([10., 10.])).norm(dim=-1) < 2
    own[0, 0, disc] = 1.                                          # slot 0 holds the disc whole
    own[0, 1, disc] = 1e-4                                        # slot 1 holds a sliver of it
    mass = own.sum(-1)
    weights = (own+1e-8)/(mass[..., None]+n*1e-8)
    step = competition(weights, own, .5)
    positions = torch.tensor([[[3., 3.], [3., 3.]]])
    moved = positions*(1-step.sum(-1, keepdim=True))+torch.einsum('bkn,nc->bkc', step, centres)
    centre = torch.einsum('bkn,nc->bkc', weights, centres)
    assert torch.allclose(moved[0, 0], centre[0, 0], atol=1e-3)           # the whole holder: its centre of mass
    assert float((moved[0, 1]-positions[0, 1]).norm()) < .02*float((centre[0, 1]-positions[0, 1]).norm())


def test_cma_attention_runs_and_learns_everywhere():
    from dataclasses import replace
    torch.manual_seed(0)
    model = ObjectSlots(replace(SMALL, masks='attention', decoder_kernel=1, scale_locality=True, scale_init_px=4.,
                                assignment='mesh', rebuild='move', cma_alpha=.5))
    optimiser = torch.optim.Adam(model.parameters(), lr=1e-2)
    for step in range(4):
        pixels, actions = window(seed=step)
        loss, _ = losses(model, pixels, actions, .02, torch.Generator().manual_seed(step), both_ways=True)
        optimiser.zero_grad()
        loss.backward()
        if step < 3:
            optimiser.step()
    dead = [n for n, p in model.named_parameters() if p.grad is None or not torch.isfinite(p.grad).all()
            or float(p.grad.abs().max()) == 0]
    assert not dead, dead


def test_cma_in_frame_keeps_positions_in_the_image_and_scales_about_the_centre_of_mass():
    from dataclasses import replace
    torch.manual_seed(0)
    config = replace(SMALL, masks='attention', decoder_kernel=1, scale_locality=True, scale_init_px=4.,
                     assignment='mesh', rebuild='move', cma_alpha=.5, cma_in_frame=True)
    model = ObjectSlots(config)
    pixels, actions = window()
    state = (torch.randn(2, 3, 16), torch.tensor([[[200., -50.], [8., 8.], [3., 12.]]]*2), torch.full((2, 3), 2.))
    _, positions, attention, _ = model(pixels, torch.randn(2, 4, 2), torch.Generator().manual_seed(1), state=state)
    assert float(positions.min()) >= 0 and float(positions.max()) <= 16
    own = attention[:, -1, 1:]
    w = (own+1e-8)/(own.sum(-1, keepdim=True)+own.shape[-1]*1e-8)
    centres = grid(16, pixels.device)
    centre = torch.einsum('bkn,nc->bkc', w, centres)
    spread = (w*(centres[None, None]-centre[:, :, None]).square().sum(-1)).sum(-1)
    assert torch.allclose(model.last_scales, (spread/2).sqrt().clamp(.5, 8.), atol=1e-4)


def test_the_latent_loss_is_zero_for_exact_forecasts_ignores_empty_slots_and_trains_only_the_forecast():
    from go2nav.training.object_slots import latent_loss
    g = torch.Generator().manual_seed(0)
    slots, positions = torch.randn(2, 3, 4, 8, generator=g), torch.rand(2, 3, 4, 2, generator=g)*16
    mass = torch.tensor([10., 10., 0., 0.]).expand(2, 3, 4)
    has = torch.tensor([False, True, True])
    exact = (slots.clone(), positions.clone(), has)
    assert float(latent_loss(exact, slots, positions, mass)) < 1e-10
    off_empty = (slots.clone(), positions.clone(), has)
    off_empty[0][:, :, 2:] += 5.                                   # only the empty slots wrong
    assert float(latent_loss(off_empty, slots, positions, mass)) < 1e-10
    fs = slots.clone().requires_grad_(True)
    target = slots.clone().requires_grad_(True)
    loss = latent_loss((fs+1., positions, has), target, positions, mass)
    loss.backward()
    assert float(loss) > 0 and fs.grad.abs().sum() > 0 and target.grad is None


def test_forward_returns_each_carried_frames_forecast_and_the_latent_loss_trains_everything():
    from dataclasses import replace
    torch.manual_seed(0)
    model = ObjectSlots(replace(SMALL, masks='attention', decoder_kernel=1, scale_locality=True, scale_init_px=4.,
                                assignment='mesh', rebuild='move', iterations=2))
    pixels, actions = window()
    out = model(pixels, actions, torch.Generator().manual_seed(1), predictions=True)
    fs, fp, has = out[4]
    assert has.tolist() == [False, True, True, True] and fs.shape == out[0].shape and fp.shape == out[1].shape
    optimiser = torch.optim.Adam(model.parameters(), lr=1e-2)
    for step in range(4):
        pixels, actions = window(seed=step)
        loss, terms = losses(model, pixels, actions, .02, torch.Generator().manual_seed(step), both_ways=True,
                             latent_weight=1.)
        optimiser.zero_grad()
        loss.backward()
        if step < 3:
            optimiser.step()
    assert 'latent' in terms and float(terms['latent']) > 0
    dead = [n for n, p in model.named_parameters() if p.grad is None or not torch.isfinite(p.grad).all()
            or float(p.grad.abs().max()) == 0]
    assert not dead, dead


def test_bounded_keeps_each_slots_direction_at_a_fixed_size():
    from go2nav.models.object_slots import bounded
    g = torch.Generator().manual_seed(0)
    slots = torch.randn(2, 3, 16, generator=g)*torch.tensor([1., 50., 1e6])[None, :, None]
    out = bounded(slots, 3.)
    assert torch.allclose(out.square().mean(-1).sqrt(), torch.full((2, 3), 3.), atol=1e-4)
    assert torch.allclose(torch.nn.functional.normalize(out, dim=-1), torch.nn.functional.normalize(slots, dim=-1), atol=1e-5)
    assert torch.equal(bounded(slots, 0.), slots)


def test_the_slot_world_model_starts_as_a_copy_and_trains_jointly_with_the_slots():
    from dataclasses import replace
    from go2nav.models.lewm import SIGReg
    from go2nav.models.slot_world import SlotWorldConfig, SlotWorldModel, world_losses
    torch.manual_seed(0)
    model = ObjectSlots(replace(SMALL, masks='attention', decoder_kernel=1, scale_locality=True, scale_init_px=4.,
                                assignment='mesh', rebuild='move', state_size=1.))
    world = SlotWorldModel(SlotWorldConfig(slot_dim=16, slots=3, size=16, width=32, latent=16, hidden=32, history=3,
                                           depth=1, heads=2, head_dim=8, mlp=32))
    pixels, actions = window(t=6)                                   # history 3 + rollout 3
    slots, positions, _, mass = model(pixels, actions, torch.Generator().manual_seed(1))
    z = world.tokens(slots, positions, mass)
    assert z.shape == (2, 6, 3, 16)
    rolled = world.rollout(z[:, :3], actions, 3)                     # residual, zero-initialised: a copy
    assert torch.allclose(rolled, z[:, 2:3].expand(-1, 3, -1, -1), atol=1e-6)
    sigreg = SIGReg(num_proj=8)
    loss, terms = losses(model, pixels, actions, .02, torch.Generator().manual_seed(2), both_ways=True, world=world,
                         world_weight=1., sigreg=sigreg, world_rollout=3)
    loss.backward()
    assert all(k in terms for k in ('world', 'pred', 'rollout', 'sigreg', 'head'))
    assert model.encoder_mlp[1].weight.grad.abs().sum() > 0                     # joint: the world loss reaches the slots
    assert world.pred_proj.net[-1].weight.grad.abs().sum() > 0 and world.head[0].weight.grad.abs().sum() > 0
    assert world.predictor.space_embedding.grad is None                          # slots are a set


def test_the_position_term_reads_own_and_future_positions_and_trains_the_predictor():
    from dataclasses import replace
    from go2nav.models.lewm import SIGReg
    from go2nav.models.slot_world import SlotWorldConfig, SlotWorldModel, world_losses
    torch.manual_seed(0)
    model = ObjectSlots(replace(SMALL, masks='attention', decoder_kernel=1, scale_locality=True, scale_init_px=4.,
                                assignment='mesh', rebuild='move', state_size=1.))
    world = SlotWorldModel(SlotWorldConfig(slot_dim=16, slots=3, size=16, width=32, latent=16, hidden=32, history=3,
                                           depth=1, heads=2, head_dim=8, mlp=32))
    pixels, actions = window(t=6)
    slots, positions, _, mass = model(pixels, actions, torch.Generator().manual_seed(1))
    off = world_losses(world, slots, positions, mass, actions, SIGReg(num_proj=8), .09, 3)
    on = world_losses(world, slots, positions, mass, actions, SIGReg(num_proj=8), .09, 3, position_weight=1.)
    assert 'position' not in off and float(on['position']) > 0
    on['position'].backward()
    assert world.place[0].weight.grad.abs().sum() > 0 and world.predictor.layers[0].adaLN_modulation[-1].weight.grad is not None


def test_a_detached_world_loss_trains_the_world_model_and_not_the_slots():
    from dataclasses import replace
    from go2nav.models.lewm import SIGReg
    from go2nav.models.slot_world import SlotWorldConfig, SlotWorldModel
    torch.manual_seed(0)
    model = ObjectSlots(replace(SMALL, masks='attention', decoder_kernel=1, scale_locality=True, scale_init_px=4.,
                                assignment='mesh', rebuild='move', state_size=1.))
    world = SlotWorldModel(SlotWorldConfig(slot_dim=16, slots=3, size=16, width=32, latent=16, hidden=32, history=3,
                                           depth=1, heads=2, head_dim=8, mlp=32))
    pixels, actions = window(t=6)
    _, terms = losses(model, pixels, actions, .02, torch.Generator().manual_seed(2), both_ways=True, world=world,
                      world_weight=1., sigreg=SIGReg(num_proj=8), world_rollout=3, position_weight=1., world_detach=True)
    terms['world'].backward()
    assert all(p.grad is None for p in model.parameters())
    assert world.place[0].weight.grad.abs().sum() > 0 and world.projector.net[0].weight.grad.abs().sum() > 0


def test_slot_identity_restores_q3s_learned_per_slot_embedding():
    from go2nav.models.slot_world import SlotWorldConfig, SlotWorldModel
    small = dict(slot_dim=16, slots=3, size=16, width=32, latent=16, hidden=32, history=3, depth=1, heads=2, head_dim=8, mlp=32)
    off, on = SlotWorldModel(SlotWorldConfig(**small)), SlotWorldModel(SlotWorldConfig(**small, slot_identity=True))
    assert not off.predictor.space_embedding.requires_grad and float(off.predictor.space_embedding.abs().sum()) == 0
    assert on.predictor.space_embedding.requires_grad and float(on.predictor.space_embedding.abs().sum()) > 0


def test_the_raw_slot_predictor_starts_as_a_copy_and_learns_from_slot_states():
    from dataclasses import replace
    from go2nav.models.slot_world import SlotWorldConfig, SlotWorldModel, raw_world_losses, rollout_state, slot_state
    torch.manual_seed(0)
    model = ObjectSlots(replace(SMALL, masks='attention', decoder_kernel=1, scale_locality=True, scale_init_px=4.,
                                assignment='mesh', rebuild='move', state_size=1.))
    world = SlotWorldModel(SlotWorldConfig(slot_dim=16, slots=3, size=16, width=32, latent=16, hidden=32, history=3,
                                           depth=1, heads=2, head_dim=8, mlp=32, raw_slots=True, slot_identity=True))
    pixels, actions = window(t=6)
    slots, positions, _, mass = model(pixels, actions, torch.Generator().manual_seed(1))
    s = slot_state(world, slots.detach(), positions.detach())
    rolled = rollout_state(world, s[:, :3], actions, 3)
    assert torch.allclose(rolled, s[:, 2:3].expand(-1, 3, -1, -1), atol=1e-6)
    terms = raw_world_losses(world, slots.detach(), positions.detach(), mass.detach(), actions, 3)
    terms['world'].backward()
    assert float(terms['world']) > 0 and world.state_out.weight.grad.abs().sum() > 0


def test_the_own_history_predictor_never_reads_another_slots_past():
    from go2nav.models.slot_world import SlotWorldConfig, SlotWorldModel, predict_state, raw_world_losses
    torch.manual_seed(0)
    world = SlotWorldModel(SlotWorldConfig(slot_dim=4, slots=3, width=16, latent=16, hidden=16, history=3, depth=1,
                                           heads=2, head_dim=8, mlp=16, raw_slots=True, own_history=True, loss='l1'))
    for prm in world.parameters():
        prm.data.add_(.1*torch.randn_like(prm))
    states, actions = torch.randn(2, 3, 3, 6), torch.randn(2, 3, 2)
    moved = states.clone()
    moved[:, 0, 1] += 5.                                   # slot 1's past
    a, b = predict_state(world, states, actions), predict_state(world, moved, actions)
    assert torch.allclose(a[:, 2, 0], b[:, 2, 0]) and torch.allclose(a[:, 2, 2], b[:, 2, 2])   # one block: unseen
    assert not torch.allclose(a[:, 2, 1], b[:, 2, 1])                                          # its own past: seen
    moved = states.clone()
    moved[:, 2, 1] += 5.                                   # slot 1 now, in the same frame: seen by the others
    assert not torch.allclose(a[:, 2, 0], predict_state(world, moved, actions)[:, 2, 0])
    terms = raw_world_losses(world, torch.randn(2, 6, 3, 4), torch.rand(2, 6, 3, 2)*64, torch.rand(2, 6, 3), torch.randn(2, 5, 2), 3)
    assert torch.isfinite(terms['world'])


def test_the_relative_world_model_reads_steps_in_px_and_starts_as_a_copy():
    from go2nav.models.slot_world import SlotWorldConfig, SlotWorldModel, predict_state, steps_px
    torch.manual_seed(0)
    world = SlotWorldModel(SlotWorldConfig(slot_dim=4, slots=2, width=16, latent=16, hidden=16, history=3, depth=1,
                                           heads=2, head_dim=8, mlp=16, raw_slots=True, relative=True, loss='l1'))
    states = torch.randn(1, 3, 2, 6)
    states[..., -2:] = torch.tensor([10., 20.])/64+torch.arange(3.)[None, :, None, None]*torch.tensor([1.5, -.5])/64
    d, has = steps_px(world, states)
    assert torch.allclose(d[0, 2, 0], torch.tensor([1.5, -.5, 1.5, -.5]), atol=1e-5)
    assert has[0, 0].sum() == 0 and has[0, 1, 0].tolist() == [1., 0.] and has[0, 2, 0].tolist() == [1., 1.]
    assert torch.allclose(predict_state(world, states, torch.randn(1, 3, 2)), states)       # zero start: a copy


def test_the_background_shift_is_found_and_a_still_scene_rebuilds_as_before():
    from torch.nn import functional as F
    from dataclasses import replace
    torch.manual_seed(0)
    model = ObjectSlots(replace(SMALL, masks='attention', decoder_kernel=1, scale_locality=True, scale_init_px=4.,
                                assignment='mesh', rebuild='move', background_motion=True, background_reach=4))
    # a smooth random image, translated by known sub-pixel shifts: the estimate within 0.15 px
    base = F.avg_pool2d(torch.rand(2, 3, 40, 40), 5, 1, 2)
    size = SMALL.size
    for d in (torch.tensor([1.3, -.7]), torch.tensor([-2.4, .45])):
        at = (grid(size, 'cpu')[None]-d)/size*2-1
        crop = base[:, :, 12:12+size, 12:12+size]
        moved = F.grid_sample(base[:, :, 12-0:12+size, 12:12+size], at.view(1, size, size, 2).expand(2, -1, -1, -1),
                              mode='bilinear', padding_mode='border', align_corners=False)
        est = model.background_shift(crop, moved)
        assert torch.allclose(est, d.expand(2, 2), atol=.15), (est, d)
    # with nothing moving, the background term reduces to today's
    pixels, actions = window(t=4)
    still = pixels[:, :1].expand(-1, 4, -1, -1, -1).contiguous()
    slots, positions, attention, mass = model(still, actions, torch.Generator().manual_seed(1))
    masks = model.masks(slots, positions, attention)
    rebuilt, m = model.move(still, masks, positions)
    assert model.last_background.abs().max() < 1e-4
    off = ObjectSlots(replace(model.config, background_motion=False))
    off.load_state_dict(model.state_dict())
    rebuilt_off, _ = off.move(still, masks, positions)
    assert torch.allclose(rebuilt, rebuilt_off, atol=1e-5)


def test_the_world_prior_replaces_only_the_forecast_position_and_keeps_saved_names():
    from dataclasses import replace
    from go2nav.models.slot_world import SlotWorldConfig, SlotWorldModel, WorldPrior
    torch.manual_seed(0)
    model = ObjectSlots(replace(SMALL, masks='attention', decoder_kernel=1, scale_locality=True, scale_init_px=4.,
                                assignment='mesh', rebuild='move', state_size=1.))
    names = set(model.state_dict())
    world = SlotWorldModel(SlotWorldConfig(slot_dim=16, slots=3, size=16, width=32, latent=16, hidden=32, history=3,
                                           depth=1, heads=2, head_dim=8, mlp=32, raw_slots=True, relative=True))
    for q in world.parameters():
        q.data.add_(.05*torch.randn_like(q))
    pixels, actions = window(t=6)
    plain = model(pixels, actions, torch.Generator().manual_seed(1))
    prior = WorldPrior(model.carry, world)
    assert set(model.state_dict()) == names and not any(q.requires_grad for q in world.parameters())
    with_prior = model(pixels, actions, torch.Generator().manual_seed(1))
    for a, b in zip(plain, with_prior):                     # frames 0-2: the Carry's own forecasts (3 states needed)
        assert torch.allclose(a[:, :3], b[:, :3], atol=1e-5)
    assert not torch.allclose(plain[1][:, 3:], with_prior[1][:, 3:])
    slots, positions, attention, mass = with_prior
    (positions.sum()+slots.sum()).backward()                # gradients still reach the slot model, not the world model
    assert model.carry.to_vector.weight.grad is not None and world.state_in.weight.grad is None
    prior.on = False
    again = model(pixels, actions, torch.Generator().manual_seed(1))
    assert torch.allclose(again[1], plain[1], atol=1e-5)


def test_the_background_shift_fitted_on_the_background_ignores_a_moving_object():
    from dataclasses import replace
    from torch.nn import functional as F
    torch.manual_seed(0)
    model = ObjectSlots(replace(SMALL, masks='attention', decoder_kernel=1, scale_locality=True, scale_init_px=4.,
                                assignment='mesh', rebuild='move', background_motion=True, background_reach=4,
                                background_own=True))
    size = SMALL.size
    base = F.avg_pool2d(torch.rand(1, 3, 40, 40), 5, 1, 2)*.3
    d = torch.tensor([1.3, -.7])
    at = (grid(size, 'cpu')[None]-d)/size*2-1
    source = base[:, :, 12:12+size, 12:12+size].clone()
    target = F.grid_sample(base[:, :, 12:12+size, 12:12+size], at.view(1, size, size, 2), mode='bilinear',
                           padding_mode='border', align_corners=False)
    obj_s, obj_t = torch.zeros(1, 1, size, size), torch.zeros(1, 1, size, size)
    obj_s[..., 3:9, 3:9], obj_t[..., 6:12, 2:8] = 1., 1.          # a bright square moving its own way
    source, target = source*(1-obj_s)+obj_s*3., target*(1-obj_t)+obj_t*3.
    biased = model.background_shift(source, target)
    fitted = model.background_shift(source, target, 1-obj_s, 1-obj_t)
    assert torch.allclose(fitted[0], d, atol=.15), fitted
    assert (biased[0]-d).norm() > (fitted[0]-d).norm()


def test_the_tracker_moves_its_forecasts_with_the_camera():
    from dataclasses import replace
    torch.manual_seed(0)
    model = ObjectSlots(replace(SMALL, masks='attention', decoder_kernel=1, scale_locality=True, scale_init_px=4.,
                                assignment='mesh', rebuild='move', track_ego=True, background_reach=4, mesh_noise=0.))
    pixels, actions = window(t=5)
    still = pixels[:, :1].expand(-1, 5, -1, -1, -1).contiguous()
    off = ObjectSlots(replace(model.config, track_ego=False))
    off.load_state_dict(model.state_dict())
    a = model(still, actions, torch.Generator().manual_seed(1))       # a still view: (almost) no shift, the same slots
    b = off(still, actions, torch.Generator().manual_seed(1))
    assert torch.allclose(a[1][:, :1], b[1][:, :1], atol=1e-4)      # frame 0: nothing to compensate yet
    assert (a[1]-b[1]).abs().max() < .3                               # the estimator's sub-pixel floor on 16 px frames
    # continuing from a state carries the last frame across calls
    first = model(still[:, :3], actions[:, :2], torch.Generator().manual_seed(1))
    state = (first[0][:, -1], first[1][:, -1], model.last_scales)
    assert model.last_track is not None and model.last_track[0].shape[0] == still.shape[0]
    model(still[:, 3:], actions[:, 2:4], torch.Generator().manual_seed(2), state=state)


def test_the_view_moves_by_minus_the_action():
    from dataclasses import replace
    torch.manual_seed(0)
    model = ObjectSlots(replace(SMALL, masks='attention', decoder_kernel=1, scale_locality=True, scale_init_px=4.,
                                assignment='mesh', rebuild='move', background_motion=True, ego_from_action=True,
                                mesh_noise=0.))
    off = ObjectSlots(replace(model.config, ego_from_action=False, background_motion=False))
    off.load_state_dict(model.state_dict())
    pixels, actions = window(t=4)
    a = model(pixels, actions, torch.Generator().manual_seed(1), predictions=True)
    b = off(pixels, actions, torch.Generator().manual_seed(1), predictions=True)
    assert torch.allclose(model.window_between, actions.float())
    # frame 1's forecast: the Carry's output moved by minus the action into frame 1 (frame 0 corrected the same way)
    assert torch.allclose(a[4][1][:, 1], b[4][1][:, 1]-actions[:, 0, None].float(), atol=1e-5)
    masks = model.masks(*a[:2], a[2])
    model.move(pixels, masks, a[1])
    assert torch.allclose(model.last_background, -actions.float().cumsum(1))


def test_the_entering_strip_is_dropped_not_filled():
    from dataclasses import replace
    torch.manual_seed(0)
    model = ObjectSlots(replace(SMALL, masks='attention', decoder_kernel=1, scale_locality=True, scale_init_px=4.,
                                assignment='mesh', rebuild='move', background_motion=True, ego_from_action=True,
                                drop_entering=True, mesh_noise=0.))
    pixels, actions = window(t=4)
    actions = torch.full_like(actions, 1.5)                               # the view moves 1.5 px a step in x and y
    slots, positions, att, mass = model(pixels, actions, torch.Generator().manual_seed(1))
    masks = model.masks(slots, positions, att)
    model.move(pixels, masks, positions, reverse=True)
    v = model.last_valid                                                  # (B, T - 1, 1, H, W)
    share = 1-v.mean((0, 2, 3, 4))
    assert share[0] > 0 and (share[1:] >= share[:-1]-1e-6).all()          # the strip grows with the gap
    loss, terms = losses(model, pixels, actions, .02, torch.Generator().manual_seed(1), both_ways=True)
    assert torch.isfinite(loss)


def test_the_registered_wrapper_converts_positions_and_carries_state():
    from dataclasses import replace
    from go2nav.models.registration import Registered, register, view_shifts
    torch.manual_seed(0)
    inner = ObjectSlots(replace(SMALL, masks='attention', decoder_kernel=1, scale_locality=True, scale_init_px=4.,
                                assignment='mesh', rebuild='move', mesh_noise=0.))
    model = Registered(inner)
    pixels, actions = window(t=4)
    a = model(pixels, actions, torch.Generator().manual_seed(1))
    reg, _ = register(pixels, view_shifts(actions.float()))
    b = inner(reg, actions, torch.Generator().manual_seed(1))
    assert torch.allclose(a[1], b[1]+view_shifts(actions.float())[:, :, None], atol=1e-5)
    state = (a[0][:, -1], a[1][:, -1], model.last_scales)
    more = torch.cat((actions[:, -1:], actions[:, :2]), 1)                  # the action into the next window, then 2
    out = model(pixels[:, :3], more, torch.Generator().manual_seed(2), state=state)
    assert out[1].shape == a[1][:, :3].shape


def test_ego_steps_are_zero_for_a_static_object_under_ego_motion():
    from go2nav.models.slot_world import SlotWorldConfig, SlotWorldModel, steps_px
    world = SlotWorldModel(SlotWorldConfig(slot_dim=4, slots=2, width=16, latent=16, hidden=16, history=3, depth=1,
                                           heads=2, head_dim=8, mlp=16, raw_slots=True, relative=True, ego_steps=True))
    actions = torch.tensor([[[1.5, -.5], [-2., 1.], [.5, .5]]])           # the robot's steps after frames 0, 1, 2
    view = torch.tensor([20., 30.])-torch.cat((torch.zeros(1, 2), actions[0, :2].cumsum(0)))   # a static object's view
    states = torch.zeros(1, 3, 2, 6)
    states[0, :, 0, -2:] = view/64
    d, has = steps_px(world, states, actions)
    assert torch.allclose(d[0, 2, 0], torch.zeros(4), atol=1e-5) and torch.allclose(d[0, 1, 0, :2], torch.zeros(2), atol=1e-5)


def test_branch_robot_reads_the_moment_not_an_early_frame():
    """P83: with a 12-frame history the robot's slot is found at the last frame (the moment), not at frame 2."""
    from go2nav.training.world_cached import branch_robot
    agent = torch.tensor([[[40., 30.]]])                                         # (E, M, 2): the robot at the moment
    walk = torch.linspace(0., 22., 12)                                             # the robot walked 22 px over the history
    positions = torch.zeros(1, 1, 12, 3, 2)
    positions[0, 0, :, 0] = torch.stack((18.+walk, torch.full_like(walk, 30.)), -1)  # slot 0 follows the robot
    positions[0, 0, :, 1] = torch.tensor([10., 10.])                               # an obstacle
    positions[0, 0, :, 2] = torch.tensor([22., 30.])                               # an empty slot parked where the robot was
    masses = torch.tensor([1., 1., .1]).expand(1, 1, 12, 3).clone()
    b = dict(hist_positions=positions, hist_masses=masses)
    branch_robot(b, agent, True, True)
    assert b['me'].tolist() == [[[True, False, False]]]
    assert b['not_self'].tolist() == [[[0., 1., 1.]]]


def test_the_ground_frame_holds_static_things_still_and_the_rollout_runs():
    from go2nav.models.slot_world import SlotWorldConfig, SlotWorldModel, slot_state
    from go2nav.training.world_cached import ground_frame, ground_losses, ground_rollout
    actions = torch.tensor([[[1.5, -.5], [-2., 1.], [.5, .5], [1., 0.]]])
    view = torch.tensor([20., 30.])-torch.cat((torch.zeros(1, 2), actions[0].cumsum(0)))     # a static object, 5 frames
    positions = view[None, :, None].expand(1, 5, 2, 2).clone()
    ground, robot = ground_frame(positions, actions)
    assert torch.allclose(ground, torch.tensor([20., 30.]).expand_as(ground), atol=1e-5)
    assert torch.allclose(robot[0, -1], torch.tensor(32.)+actions[0].sum(0))
    world = SlotWorldModel(SlotWorldConfig(slot_dim=4, slots=2, width=16, latent=16, hidden=16, history=3, depth=1, heads=2,
                                           head_dim=8, mlp=16, raw_slots=True, relative=True, robot_relative=True, loss='l1'))
    slots = torch.randn(1, 5, 2, 4)
    out = ground_rollout(world, slot_state(world, slots[:, :3], ground[:, :3]), robot, actions, 2)
    assert out.shape == (1, 2, 2, 6) and torch.allclose(out[..., -2:]*64, ground[:, 3:5], atol=1e-4)   # a copy at the start
    terms = ground_losses(world, slots, positions, torch.ones(1, 5, 2), actions, 2)
    assert torch.isfinite(terms['world'])

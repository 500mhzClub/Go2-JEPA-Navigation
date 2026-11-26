"""P97f: each slot's moving layer zoomed about its position by its spread's ratio (`layer_scale`, `layer_spreads`)."""
from dataclasses import replace

import torch

from go2nav.models.object_slots import ObjectSlots, SlotConfig, grid, layer_spreads
from go2nav.training.object_slots import losses

SMALL = SlotConfig(slots=3, dim=16, width=8, features=8, hidden=16, first_iterations=2, iterations=1, reach=8.,
                   knots=9, heads=2, mlp=32, size=16, masks='attention', decoder_kernel=1, scale_locality=True,
                   assignment='mesh', rebuild='move', mesh_noise=0.)


def disc(centre, radius, size=16):
    d = (grid(size, 'cpu')-torch.tensor(centre)).norm(dim=-1)
    return (radius+.5-d).clamp(0, 1).view(size, size)


def test_a_zoom_of_one_is_the_plain_move():
    model = ObjectSlots(replace(SMALL, layer_scale=True))
    layers = torch.rand(2, 3, 4, 16, 16)
    shift = torch.randn(2, 5, 3, 2)
    plain = model.warp(layers, shift)
    zoomed = model.warp(layers, shift, torch.ones(2, 5, 3), torch.rand(2, 5, 3, 2)*16)
    assert torch.allclose(plain, zoomed, atol=1e-5)


def test_a_zoom_of_two_quadruples_a_disc_about_its_centre():
    model = ObjectSlots(replace(SMALL, layer_scale=True))
    layer = disc((8., 8.), 2.)[None, None, None]                                      # (1, 1, 1, 16, 16)
    out = model.warp(layer, torch.zeros(1, 1, 1, 2), torch.full((1, 1, 1), 2.), torch.full((1, 1, 1, 2), 8.))
    assert abs(float(out.sum())/float(layer.sum())-4.) < .5
    centre = (out[0, 0, 0]*grid(16, 'cpu').T.reshape(2, 16, 16)).sum((1, 2))/out.sum()
    assert torch.allclose(centre, torch.tensor([8., 8.]), atol=.1)


def test_zooming_a_growing_disc_rebuilds_it_better_than_moving_it():
    model = ObjectSlots(replace(SMALL, layer_scale=True))
    s, t = disc((7., 8.), 2.), disc((9., 8.), 3.)
    masks = torch.stack((s, t)).view(1, 2, 1, 256)
    positions = torch.tensor([[[[7., 8.]], [[9., 8.]]]])                              # (1, T, K, 2)
    spread = layer_spreads(masks, positions, 16)
    zoom = spread[:, 1:]/spread[:, :1]
    assert 1.3 < float(zoom) < 1.7                                                    # the radius grew 1.5 times
    shift = positions[:, 1:]-positions[:, :1]
    layer = s[None, None, None]
    moved = model.warp(layer, shift)[0, 0, 0]
    zoomed = model.warp(layer, shift, zoom, positions[:, :1])[0, 0, 0]
    assert float((zoomed-t).abs().sum()) < .5*float((moved-t).abs().sum())


def test_the_losses_run_with_finite_gradients():
    torch.manual_seed(0)
    model = ObjectSlots(replace(SMALL, layer_scale=True)).train()
    g = torch.Generator().manual_seed(0)
    pixels = torch.rand(2, 4, 3, 16, 16, generator=g)*2-1
    loss, terms = losses(model, pixels, torch.zeros(2, 3, 2), .02, torch.Generator().manual_seed(1), both_ways=True)
    loss.backward()
    norm = torch.sqrt(sum((q.grad**2).sum() for q in model.parameters() if q.grad is not None))
    assert torch.isfinite(loss) and torch.isfinite(norm) and float(norm) < 100


def test_the_fill_is_p38hs_without_a_zoom_and_never_copies_more_of_the_target_with_one():
    from go2nav.models.object_slots import uncovered_fill
    g = torch.Generator().manual_seed(0)
    cover, plain, m = torch.rand(2, 3, 1, 8, 8, generator=g), torch.rand(2, 3, 1, 8, 8, generator=g), torch.rand(2, 1, 1, 8, 8, generator=g)
    from_s, from_t = uncovered_fill(cover, cover, m)
    assert torch.allclose(from_s, cover*(1-m), atol=1e-6) and torch.allclose(from_t, cover*m, atol=1e-6)
    from_s, from_t = uncovered_fill(cover, plain, m)
    assert (from_t <= plain*m+1e-7).all() and (from_t <= cover*m+1e-7).all()
    assert torch.allclose(from_s+from_t, cover, atol=1e-6) and (from_s >= -1e-7).all()


def test_the_zoom_is_held_fixed():
    torch.manual_seed(0)
    model = ObjectSlots(replace(SMALL, layer_scale=True)).train()
    pixels = torch.rand(2, 4, 3, 16, 16, generator=torch.Generator().manual_seed(0))*2-1
    losses(model, pixels, torch.zeros(2, 3, 2), .02, torch.Generator().manual_seed(1), both_ways=True)
    assert not model.last_zoom.requires_grad

"""P100a: the scene stream over patch features, and its bench's matching."""
import numpy as np
import torch

from go2nav.eval.patch_view_shift import descriptor, locate, pooled_cover
from go2nav.models.patch_world import PatchWorldConfig, PatchWorldModel, losses, pool


def model():
    torch.manual_seed(0)
    return PatchWorldModel(PatchWorldConfig(feature_dim=12, grid=4, latent=32, history=3, depth=2, heads=2, head_dim=8,
                                            mlp=32, action_dim=3))


def test_pool_averages_blocks_row_major():
    patches = np.arange(16*16, dtype=np.float32).reshape(1, 256, 1)      # patch r * 16 + c holds its own index
    out = pool(patches, 8)
    assert out.shape == (1, 64, 1)
    r, c = 2, 5                                                           # token (2, 5) pools patches rows 4-5, cols 10-11
    assert out[0, r*8+c, 0] == np.mean([4*16+10, 4*16+11, 5*16+10, 5*16+11])
    assert torch.allclose(pool(torch.from_numpy(patches), 8), torch.from_numpy(out))


def test_starts_as_holding_still():
    world = model()
    z, a = torch.randn(2, 3, 16, 12), torch.randn(2, 10, 3)
    with torch.no_grad():
        assert torch.equal(world.predict(z, a[:, :3]), z)
        rolled = world.rollout(z, a, 8)
    assert rolled.shape == (2, 8, 16, 12)
    assert torch.equal(rolled, z[:, -1:].expand(-1, 8, -1, -1))


def test_the_action_reaches_the_forecast():
    world = model()
    torch.nn.init.normal_(world.out.weight, std=.1)
    for blk in world.predictor.layers:                                    # AdaLN-zero starts closed: open it
        for p in blk.parameters():
            p.data.add_(.05*torch.randn_like(p))
    z = torch.randn(2, 3, 16, 12)
    with torch.no_grad():
        moved = (world.predict(z, torch.randn(2, 3, 3))-world.predict(z, torch.zeros(2, 3, 3))).abs().max()
    assert moved > 1e-4


def test_losses():
    world = model()
    terms = losses(world, torch.randn(2, 3+4, 16, 12), torch.randn(2, 6, 3), 4)
    assert torch.allclose(terms['world'], terms['pred']+terms['rollout'])
    terms['world'].backward()
    assert world.out.weight.grad.abs().max() > 0


def test_locate_places_the_matching_region_at_its_centre():
    g = torch.Generator().manual_seed(0)
    grid = torch.randn(1, 64, 16, generator=g)*.1
    grid[..., 0] = 0.                                                     # the background shares nothing with the target
    target = torch.zeros(16)
    target[0] = 5.
    grid[0, 3*8+6] = target                                               # token row 3, column 6: centre (52, 28)
    assert torch.allclose(locate(target[None], grid), torch.tensor([[52., 28.]]), atol=.01)
    both = grid.clone()
    both[0, 3*8+5] = target                                               # and its left neighbour: the region's centre
    x, y = locate(target[None], both)[0].tolist()
    assert abs(x-48.) < .01 and abs(y-28.) < .01
    apart = grid.clone()
    apart[0, 6*8+1] = .9*target                                           # a second, unconnected match does not count
    assert torch.allclose(locate(target[None], apart), torch.tensor([[52., 28.]]), atol=.01)


def test_descriptor_and_cover():
    cover = np.zeros((16, 16), np.float32)
    cover[0:2, 0:2] = 1.                                                  # one token's four patches
    w = pooled_cover(cover, 8)
    assert w.shape == (64,) and w[0] == 1. and w[1:].sum() == 0
    grid = torch.arange(64*2, dtype=torch.float32).reshape(1, 64, 2)
    assert torch.equal(descriptor(grid, torch.from_numpy(w)[None]), grid[:, 0])

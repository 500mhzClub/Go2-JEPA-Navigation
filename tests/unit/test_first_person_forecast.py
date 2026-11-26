"""P98c: the feature slots' states for the world model (`training.world_cached.feature_slot_states`) and the forecast
bench's binding (`eval.first_person_forecast.bound_slots`)."""
import numpy as np
import torch

from go2nav.eval.first_person_forecast import bound_slots
from go2nav.training.world_cached import FEATURE_CHUNK, feature_slot_states

GRID, K, D = 4, 3, 5


class Fake:
    """Slot k's mask is wholly on patch `where[t, k]`; the slot vector is the frame index, and the carried slots seen
    at each chunk are recorded."""

    def __init__(self, where):
        self.where, self.t, self.seen = where, 0, []

    def __call__(self, x, slots=None, generator=None):
        self.seen.append(None if slots is None else slots.clone())
        t = x.shape[1]
        z = torch.arange(self.t, self.t+t, dtype=torch.float32)[None, :, None, None].expand(1, t, K, D).clone()
        self.chunk, self.t = (self.t, self.t+t), self.t+t
        return z, None

    def decode(self, z):
        a, b = self.chunk
        masks = torch.zeros(1, b-a, K, GRID*GRID)
        for i, t in enumerate(range(a, b)):
            masks[0, i, torch.arange(K), torch.from_numpy(self.where[t])] = 1.
        return None, None, masks


def test_positions_masses_and_assignments_follow_the_masks():
    T = 2*FEATURE_CHUNK+3
    rng = np.random.default_rng(0)
    where = np.stack([rng.choice(GRID*GRID, K, replace=False) for _ in range(T)])
    model = Fake(where)
    v, p, m, assign = feature_slot_states(model, np.zeros((T, GRID*GRID, 7), np.float32), 'cpu')
    cell = 64/GRID
    assert v.shape == (T, K, D) and p.shape == (T, K, 2) and m.shape == (T, K) and assign.shape == (T, GRID*GRID)
    np.testing.assert_allclose(p[..., 0], (where % GRID+.5)*cell)              # x: the column; y: the row
    np.testing.assert_allclose(p[..., 1], (where//GRID+.5)*cell)
    np.testing.assert_allclose(m, cell**2)                                    # one patch is cell x cell 64-px pixels
    for t in range(T):
        assert all(assign[t, where[t, k]] == k for k in range(K))
    np.testing.assert_allclose(v[:, 0, 0], np.arange(T))


def test_slots_carry_from_each_chunk_to_the_next():
    T = 2*FEATURE_CHUNK+3
    where = np.tile(np.arange(K), (T, 1))
    model = Fake(where)
    feature_slot_states(model, np.zeros((T, GRID*GRID, 7), np.float32), 'cpu')
    assert model.seen[0] is None and len(model.seen) == 3
    for i, s in enumerate(model.seen[1:], 1):                                 # the last frame of the chunk before
        assert torch.all(s == i*FEATURE_CHUNK-1)


def test_bound_slots():
    n = GRID*GRID
    assign = np.zeros((3, n), int)
    assign[:, :4] = 1                                                         # slot 1 holds patches 0-3
    cover = np.zeros((3, 2, n))
    cover[0, 0, :3] = 1.                                                      # 3 of slot 1's 4: IoU 0.75, bound
    cover[1, 0, :1] = 1.                                                      # 1 of 4: IoU 0.25, not bound
    cover[2, 0, :4] = .4                                                      # under half of every patch: no patch
    cover[:, 1, 8:16] = 1.                                                    # slot 0's patches 4-15: 8 of 12, bound
    got = bound_slots(assign, cover, 2)
    np.testing.assert_array_equal(got, [[1, 0], [-1, 0], [-1, 0]])

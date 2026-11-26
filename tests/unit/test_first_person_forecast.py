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


def test_mask_states_matches_feature_slot_states():
    from go2nav.training.world_cached import mask_states
    T = FEATURE_CHUNK+2
    rng = np.random.default_rng(1)
    where = np.stack([rng.choice(GRID*GRID, K, replace=False) for _ in range(T)])
    _, p, m, _ = feature_slot_states(Fake(where), np.zeros((T, GRID*GRID, 7), np.float32), 'cpu')
    masks = torch.rand(T, K, GRID*GRID)
    masks = masks/masks.sum(1, keepdim=True)                                  # soft, summing to 1 over slots
    pos, mass = mask_states(masks)
    cell = 64/GRID
    centre = (np.arange(GRID)+.5)*cell
    xy = np.stack((np.tile(centre, GRID), np.repeat(centre, GRID)), -1)
    np.testing.assert_allclose(pos.numpy(), masks.numpy()@xy/masks.numpy().sum(-1, keepdims=True), rtol=1e-5)
    np.testing.assert_allclose(mass.sum(-1).numpy(), 64.**2, rtol=1e-5)    # the masses cover the frame
    one_hot = torch.zeros(T, K, GRID*GRID)
    one_hot[torch.arange(T)[:, None], torch.arange(K)[None], torch.from_numpy(where)] = 1.
    pos, mass = mask_states(one_hot)
    np.testing.assert_allclose(pos.numpy(), p, rtol=1e-6)
    np.testing.assert_allclose(mass.numpy(), m, rtol=1e-6)


def test_explained():
    from go2nav.eval.first_person_response import explained
    rng = np.random.default_rng(0)
    ref = rng.uniform(1, 3, 40)
    episode = np.repeat(np.arange(8), 5)
    sel = np.ones(40, bool)
    assert explained(np.zeros(40), ref, episode, sel, rng)['value'] == 1.
    assert abs(explained(ref, ref, episode, sel, rng)['value']) < 1e-12        # no better than predicting nothing
    half = explained(ref/2, ref, episode, sel, rng)
    assert abs(half['value']-.75) < 1e-12 and half['low'] <= .75 <= half['high']
    assert explained(ref, ref, episode, np.zeros(40, bool), rng)['n'] == 0


def test_branch_labels_cross_views():
    """A tape's own labels on the diagonal; tape b's obstacles from tape a's poses off it, equal to the diagonal where
    the obstacles' paths agree."""
    from go2nav.training.world_cached import branch_labels
    rng = np.random.default_rng(2)
    A, S, O = 2, 3, 2
    agent = np.stack([np.stack([[20.+2*a+s, 30.] for s in range(S)]) for a in range(A)])[None, None]   # (1,1,A,S,2)
    heading = np.zeros((1, 1, A, S+1))
    obstacle = np.tile(np.array([[40., 30.], [48., 20.]]), (1, 1, A, S, 1, 1))     # 1 clear of 0's line of sight
    obstacle[0, 0, 1, :, 0] += np.arange(1, S+1)[:, None]*np.array([0., 1.5])   # obstacle 0 sidesteps on tape 1
    br = dict(agent=agent, heading=heading, obstacle=obstacle)
    lab = dict(active=np.ones((1, O), bool), bars=np.zeros((1, 0, 4), np.float32),
               specks=rng.uniform(0, 64, (1, 40, 2)).astype(np.float32))
    cen, vis = branch_labels(lab, br, 0, 0, 'cpu')
    assert cen.shape == (A, A, S, O, 2) and vis.shape == (A, A, S, O)
    np.testing.assert_allclose(cen[0, 1, :, 1], cen[0, 0, :, 1], atol=1e-5)    # obstacle 1's path is the same on both
    assert np.all(np.abs(cen[0, 1, :, 0, 0]-cen[0, 0, :, 0, 0]) > .5)          # obstacle 0's sidestep moves it in view
    assert np.all(vis[0, 0] > .5)

"""P43's egocentric toy: the data's bars (PLAN P43), checked before any model sees it."""
import numpy as np

from go2nav.sim import reactive_balls as w

FAR = np.array([[[-300., -300., -296., -280.], [-300., -300., -296., -280.]]])    # bars out of every view


def centre_of_mass(frame, xy, half=4, floor=0.):
    x0, y0 = int(xy[0])-half, int(xy[1])-half
    patch = frame[y0:y0+2*half+1, x0:x0+2*half+1].astype(float).mean(-1)-floor
    ys, xs = np.mgrid[y0:y0+2*half+1, x0:x0+2*half+1]+.5
    return np.array(((patch*xs).sum()/patch.sum(), (patch*ys).sum()/patch.sum()))


def test_a_static_speck_moves_by_minus_the_agents_step():
    specks = np.array([[[20.3, 40.6], [45.1, 12.7]]])
    none = np.zeros((1, 1), bool)
    a0 = np.array([[32., 32.]])                                   # an integer step: the view shifts exactly
    f0 = w.render_ego(a0, np.zeros((1, 1, 2)), none, FAR, specks)[0]
    f1 = w.render_ego(a0+np.array([2., -1.]), np.zeros((1, 1, 2)), none, FAR, specks)[0]
    assert (f1[4:-4, 4:-4] == f0[3:-5, 6:-2]).all()
    # sub-pixel steps: the centre of mass follows to within the radius-1 discs' anti-aliasing bias (under 0.1 px)
    for step in (np.array([1.3, -.7]), np.array([-2.4, .45])):
        a0, a1 = np.array([[32., 32.]]), np.array([[32., 32.]])+step
        f0 = w.render_ego(a0, np.zeros((1, 1, 2)), none, FAR, specks)[0]
        f1 = w.render_ego(a1, np.zeros((1, 1, 2)), none, FAR, specks)[0]
        p0 = centre_of_mass(f0, specks[0, 0]+w.view_shift(a0[0]))
        p1 = centre_of_mass(f1, specks[0, 0]+w.view_shift(a1[0]))
        assert np.allclose(p1-p0, -step, atol=.1), (p1-p0, step)


def test_the_agent_is_not_drawn_and_labels_match_the_obstacles():
    rng = np.random.default_rng(0)
    episode, _ = w.episodes(rng, 8, 30, hard=True, ego=True)
    frames = episode['frames']
    assert not ((frames[..., 0].astype(int)-frames[..., 1]) > 50).any()          # no red anywhere
    assert np.allclose(episode['agent'], w.SIZE/2)
    checked = 0
    for b in range(8):
        for t in range(30):
            for k in np.flatnonzero(episode['active'][b]):
                xy = episode['obstacle'][b, t, k]
                specks = episode['specks'][b]+w.view_shift(episode['agent_world'][b, t])
                clear = np.linalg.norm(specks-xy, axis=-1).min() > 7
                others = [j for j in np.flatnonzero(episode['active'][b]) if j != k]
                alone = all(np.linalg.norm(episode['obstacle'][b, t, j]-xy) > 10 for j in others)
                if episode['visible'][b, t, k] > .999 and clear and alone and (xy > 6).all() and (xy < w.SIZE-6).all():
                    without = episode['active'][b:b+1].copy()
                    without[0, k] = False
                    background = w.render_ego(episode['agent_world'][b:b+1, t].astype(float),
                                              episode['obstacle_world'][b:b+1, t].astype(float), without,
                                              episode['bars'][b:b+1].astype(float), episode['specks'][b:b+1].astype(float))[0]
                    com = centre_of_mass(frames[b, t].astype(float)-background, xy, half=5)
                    assert np.allclose(com, xy, atol=.05), (com, xy)
                    checked += 1
    assert checked > 20


def test_visible_is_zero_outside_the_view():
    agent = np.array([[32., 32.]])
    obstacle = np.array([[[32.-40., 30.], [32., 32.+45.], [40., 40.]]])
    v = w.visible_ego(obstacle, FAR, agent)
    assert v[0, 0] == 0 and v[0, 1] == 0 and v[0, 2] > .999


def test_with_the_agent_still_only_the_obstacles_change():
    rng = np.random.default_rng(1)
    state = w.reset(rng, 2)
    bars = w.harden(rng, state)
    specks = rng.uniform(0, w.SIZE, (2, w.SPECKS, 2))
    f0 = w.render_ego(state.agent, state.obstacle, state.active, bars, specks)
    before = state.obstacle+w.view_shift(state.agent)[:, None]
    state = w.step(state, np.zeros((2, 2)))
    agent_moved = np.linalg.norm(state.agent-w.reset(np.random.default_rng(1), 2).agent, axis=-1)
    f1 = w.render_ego(state.agent, state.obstacle, state.active, bars, specks)
    after = state.obstacle+w.view_shift(state.agent)[:, None]
    ys, xs = np.mgrid[0:w.SIZE, 0:w.SIZE]+.5
    for b in range(2):
        if agent_moved[b] > 1e-9:                                   # pushed back by a contact: skip
            continue
        changed = (f0[b] != f1[b]).any(-1)
        near = np.zeros_like(changed)
        for xy in np.concatenate((before[b], after[b])):
            near |= np.hypot(xs-xy[0], ys-xy[1]) < 5
        assert not (changed & ~near).any()


def test_the_speck_variants():
    rng = np.random.default_rng(3)
    still, _ = w.episodes(rng, 3, 5, hard=True, specks=40)              # P52 A: top-down with specks
    plain, _ = w.episodes(np.random.default_rng(3), 3, 5, hard=True, ego=True, specks=0)   # P52 B: egocentric, plain floor
    grey70 = lambda f: (np.abs(f.astype(int)-70).max(-1) < 3).sum()
    assert grey70(still['frames']) > 100 and 'specks' not in still
    speckled, _ = w.episodes(np.random.default_rng(3), 3, 5, hard=True, ego=True, specks=40)
    assert plain['specks'].shape == (3, 0, 2) and grey70(plain['frames'])*5 < grey70(speckled['frames'])
    assert (still['frames'][..., 0].astype(int)-still['frames'][..., 1] > 50).any()      # the agent is drawn top-down


def test_registration_holds_static_content_still_and_returns_view_positions():
    import torch
    from go2nav.models.registration import register, view_shifts
    rng = np.random.default_rng(5)
    agent = np.array([[30., 31.]])
    steps = np.array([[[1.4, -.6], [-2.1, .9], [.7, 1.8]]])                  # the agent's steps between 4 frames
    path = np.concatenate((agent[:, None], agent[:, None]+np.cumsum(steps, 1)), 1)
    specks = rng.uniform(0, w.SIZE, (1, w.SPECKS, 2))
    far = np.full((1, 2, 4), -300.)
    frames = np.stack([w.render_ego(path[:, t], np.zeros((1, 1, 2)), np.zeros((1, 1), bool), far, specks) for t in range(4)], 1)
    px = torch.from_numpy(frames).permute(0, 1, 4, 2, 3).float()/127.5-1
    shifts = view_shifts(torch.from_numpy(steps).float())
    reg, valid = register(px, shifts)
    both = (valid[:, 0]*valid[:, 3])[:, 0] > 0
    # static content lines up with the anchor wherever both frames are covered (bilinear: within the renderer's AA)
    assert ((reg[:, 3]-reg[:, 0]).abs().mean(1)[both]).mean() < .02
    assert ((px[:, 3]-px[:, 0]).abs().mean(1)[both]).mean() > .02          # unregistered, they do not
    assert torch.allclose(shifts[0, 3], -torch.from_numpy(steps).float().sum(1)[0])


def test_the_pausing_policy_stands_still_in_stretches():
    rng = np.random.default_rng(7)
    episode, _ = w.episodes(rng, 20, 100, policy='pausing', hard=True, ego=True)
    still = np.linalg.norm(episode['actions'], axis=-1) < 1e-9
    assert .3 < still.mean() < .7
    runs = [len(r) for row in still for r in ''.join('1' if x else '0' for x in row).split('0') if r]
    assert max(runs) >= 12
    moving = ~still
    assert np.allclose(np.diff(episode['agent_world'], axis=1)[still], 0)    # still means the view does not move

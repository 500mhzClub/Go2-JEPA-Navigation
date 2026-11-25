"""P90: the planner's kind of tape appended to the hard toy's branches, the episodes and old tapes unchanged."""
import numpy as np

from go2nav.data import cem_branches as pb
from go2nav.sim import reactive_balls as world
from go2nav.sim.balls import MAX_ACTION


def hard_state(seed, n=6):
    rng = np.random.default_rng(seed)
    state = world.reset(rng, n)
    world.harden(rng, state)
    return state


def test_tapes_share_a_heading_that_passes_within_the_reaction_radius():
    state = hard_state(0)
    actions, _ = pb.planner_tapes(np.random.default_rng(1), state, steps=5, jitter=0.)
    assert actions.shape == (6, pb.PLANNER_TAPES, 5, 2)
    assert np.allclose(actions, actions[:, :1, :1])                                  # no jitter: one heading per moment
    assert np.allclose(np.linalg.norm(actions, axis=-1), MAX_ACTION)
    unit = actions[:, 0, 0]/MAX_ACTION
    gap = np.where(state.active[..., None], state.obstacle-state.agent[:, None], np.inf)
    nearest = state.obstacle[np.arange(6), np.linalg.norm(gap, axis=-1).argmin(-1)]-state.agent
    across = np.abs(nearest[:, 0]*unit[:, 1]-nearest[:, 1]*unit[:, 0])               # the heading line's miss distance
    assert (across <= world.REACT+1e-9).all()


def test_jitter_differs_per_step_and_tape_and_stays_within_the_action_limit():
    actions, _ = pb.planner_tapes(np.random.default_rng(2), hard_state(3), steps=8)
    assert (np.linalg.norm(actions, axis=-1) <= MAX_ACTION+1e-9).all()
    assert np.abs(np.diff(actions, axis=2)).max() > .5 and np.abs(actions[:, 0]-actions[:, 1]).max() > .5


def test_states_are_the_simulators_under_each_tape():
    state = hard_state(4)
    actions, rows = pb.planner_tapes(np.random.default_rng(5), state, steps=4)
    s = state.take(slice(None))
    for k in range(4):
        s = world.step(s, actions[:, 2, k])
    assert np.array_equal(rows['agent'][:, 2, -1], s.agent) and np.array_equal(rows['obstacle'][:, 2, -1], s.obstacle)


def test_appending_keeps_the_episodes_and_the_old_tapes():
    key = (7, 8)
    ep, br = world.episodes(np.random.default_rng(key), 4, 30, 'interactive', 2, False, hard=True)
    world.branches = pb.with_planner_tapes(np.random.default_rng(9))
    try:
        ep2, br2 = world.episodes(np.random.default_rng(key), 4, 30, 'interactive', 2, False, hard=True)
    finally:
        world.branches = pb.ORIGINAL_BRANCHES
    for k in ('agent', 'obstacle', 'actions', 'frames'):
        assert np.array_equal(ep[k], ep2[k])
    assert br2['actions'].shape[2] == len(world.TAPES)+pb.PLANNER_TAPES
    for k in pb.CHECKED:
        old = br2[k] if k in ('t0', 'target') else br2[k][:, :, :len(world.TAPES)]
        assert np.array_equal(old, br[k])


def test_the_chunk_matches_the_stored_data_builder():
    from go2nav.data import reactive_balls as data
    _, (ep, br) = data.chunk(('interactive', 'val', 0, 3, True))
    _, ep2, br2 = pb.chunk(('val', 0, 3))
    for k in ('agent', 'obstacle', 'actions'):
        assert np.array_equal(ep[k], ep2[k])
    assert np.array_equal(br['actions'], br2['actions'][:, :, :len(world.TAPES)])

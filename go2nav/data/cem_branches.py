"""P90 (docs/dynamic/PLAN.md P90): the hard toy's branch moments with 4 more tapes, drawn as the CEM's first round draws
its candidates: a common heading at MAX_ACTION a step plus 2 px of independent noise at each step, clipped to
MAX_ACTION. The heading points at a spot beside the nearest existing obstacle, offset sideways uniformly within REACT,
so the candidates pass at distances either side of the reaction radius. Open loop: the heading is fixed at the moment.

The episodes and the 4 old tapes are regenerated exactly (the old tapes on the episode's own stream, the new on a
stream of their own) and checked against the stored data. OUT/interactive/<split>/ links the frames and labels of
DATA and holds the new branches.npz (8 tapes: the 4 of `sim.reactive_balls.TAPES`, then 4 'planner').

    python -m go2nav.data.cem_branches --data outputs/data/reactive_balls_hard --out outputs/data/reactive_balls_hard_p90
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path

import numpy as np

from go2nav.data import reactive_balls as data
from go2nav.sim import reactive_balls as world
from go2nav.sim.balls import MAX_ACTION, clip_actions

PLANNER_TAPES, JITTER_PX = 4, 2.
ORIGINAL_BRANCHES = world.branches
CHECKED = ('t0', 'target', 'actions', 'agent', 'obstacle', 'velocity', 'timer', 'contact', 'bounce', 'near')


def planner_tapes(rng, state, steps=world.BRANCH_STEPS, count=PLANNER_TAPES, jitter=JITTER_PX):
    """`count` open-loop tapes from `state` (B), each simulated on its own copy. Returns the actions (B, count, steps,
    2) and the states after each step, each (B, count, steps, ...)."""
    n = len(state.agent)
    live = np.ones(state.obstacle.shape[:2], bool) if state.active is None else state.active
    gap = np.where(live[..., None], state.obstacle-state.agent[:, None], np.inf)
    nearest = state.obstacle[np.arange(n), np.linalg.norm(gap, axis=-1).argmin(-1)]
    to = nearest-state.agent
    unit = to/np.maximum(np.linalg.norm(to, axis=-1, keepdims=True), 1e-9)
    side = np.stack((-unit[:, 1], unit[:, 0]), -1)
    head = nearest+rng.uniform(-world.REACT, world.REACT, (n, 1))*side-state.agent
    mean = MAX_ACTION*head/np.maximum(np.linalg.norm(head, axis=-1, keepdims=True), 1e-9)
    actions = clip_actions(mean[:, None, None]+jitter*rng.normal(size=(n, count, steps, 2)))
    rows = []
    for c in range(count):
        s, tape = state.take(slice(None)), []
        for k in range(steps):
            s = world.step(s, actions[:, c, k])
            tape.append(world.record(s))
        rows.append(world.stack(tape))
    return actions, {k: np.stack([r[k] for r in rows], 1) for k in rows[0]}


def with_planner_tapes(own):
    """`sim.reactive_balls.branches` with the planner's tapes appended, drawn from the generator `own`."""
    def branches(rng, state, steps=world.BRANCH_STEPS):
        actions, target, out = ORIGINAL_BRANCHES(rng, state, steps)
        more, rows = planner_tapes(own, state, steps)
        return np.concatenate((actions, more), 1), target, {k: np.concatenate((out[k], rows[k]), 1) for k in out}
    return branches


def chunk(args):
    """One chunk of the hard toy's interactive episodes, regenerated as `data.reactive_balls.chunk` draws it."""
    split, index, count = args
    rng = np.random.default_rng((data.SEED, data.INDEX['interactive'], data.INDEX[split], index, 33))
    world.branches = with_planner_tapes(np.random.default_rng((data.SEED, 90, data.INDEX[split], index)))
    try:
        episode, branch = world.episodes(rng, count, data.FRAMES, 'interactive', data.MOMENTS[split], False, hard=True)
    finally:
        world.branches = ORIGINAL_BRANCHES
    return index, {k: episode[k] for k in ('agent', 'obstacle', 'actions')}, branch


def redraw(root, out, splits=('train', 'val'), workers=16):
    for split in splits:
        src, dst = Path(root)/'interactive'/split, Path(out)/'interactive'/split
        meta = json.loads((src/'meta.json').read_text())
        assert meta['hard'] and not meta.get('ego') and not meta.get('specks') and not meta.get('counts'), meta
        dst.mkdir(parents=True, exist_ok=True)
        labels, stored = np.load(src/'labels.npz'), np.load(src/'branches.npz')
        episodes = data.SPLITS[split]
        jobs = [(split, i, min(data.CHUNK, episodes-i*data.CHUNK)) for i in range((episodes+data.CHUNK-1)//data.CHUNK)]
        parts = [None]*len(jobs)
        with ProcessPoolExecutor(workers) as pool:
            for index, episode, branch in pool.map(chunk, jobs):
                rows = slice(index*data.CHUNK, index*data.CHUNK+len(episode['agent']))
                for k, v in episode.items():                                   # the episodes, exactly as stored
                    assert np.array_equal(v, labels[k][rows]), f'{split} chunk {index}: episode {k} differs'
                for k in CHECKED:                                              # the old tapes, exactly as stored
                    old = branch[k] if k in ('t0', 'target') else branch[k][:, :, :len(world.TAPES)]
                    assert np.array_equal(old, stored[k][rows]), f'{split} chunk {index}: branch {k} differs'
                parts[index] = branch
        branches = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
        np.savez(dst/'branches.npz', **branches)
        for name in ('frames_t2.npy', 'labels.npz'):
            if not (dst/name).exists():
                os.symlink((src/name).resolve(), dst/name)
        meta.update(tapes=list(world.TAPES)+['planner']*PLANNER_TAPES, planner_jitter_px=JITTER_PX, derived_from=str(src))
        (dst/'meta.json').write_text(json.dumps(meta, indent=1))
        print(f'{split}: {episodes} episodes, branches {branches["actions"].shape}; episodes and the old tapes match', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--splits', nargs='+', default=['train', 'val'])
    parser.add_argument('--workers', type=int, default=16)
    args = parser.parse_args()
    redraw(args.data, args.out, args.splits, args.workers)


if __name__ == '__main__':
    main()

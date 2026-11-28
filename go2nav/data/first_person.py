"""P97's corpus (docs/dynamic/PLAN.md P97): P33's hard toy seen first-person (`go2nav.sim.first_person`), driven by
P33's interactive policy in the body frame (`first_person.Interactive`). The sizes, chunks and seeds' layout are
`reactive_balls`'s; each chunk draws from (SEED, policy, split, chunk, 33, 97), plus (38, LO, HI) for a held-out count
range. The episodes are not the top-down corpus's: the policy is the body frame's.

    python -m go2nav.data.first_person build --out outputs/data/reactive_balls_fp [--splits val] [--counts 4 5]

OUT/interactive/<split>/ holds frames_t2.npy (E, 100, 64, 64, 3) uint8; labels.npz; branches.npz; meta.json, as
`reactive_balls.load` reads them. In labels.npz:
- `actions` (E, 99, 3): the body-frame commands as executed (forward, sideways, turn); `steps` (E, 99, 2) the world
  steps;
- `heading` (E, 100); `agent_world`, `obstacle_world` and P33's other per-frame states, in world px; `specks`;
- `obstacle` (E, 100, K, 2): each obstacle's visible centroid in the image as (column, row), PARK where none shows;
  `visible` (E, 100, K): its visible area over its area alone in an unbounded image, clipped to 1; `area` in px;
- `depth`, `side`, `bearing`, `distance` (E, 100, K): the obstacle from the robot (labels for scoring only);
- `agent` (E, 100, 2): the image's centre, as P43's egocentric labels (the robot is not drawn).
branches.npz holds P33's 4 tapes (world steps and states) from each branch moment, with the commands and headings of a
robot that turns towards each step; the tapes' frames are left for the world-model rung.
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from go2nav.data import reactive_balls as rb
from go2nav.sim import first_person as fp
from go2nav.sim import reactive_balls as world

BATCH = 1000                                 # frames rendered at once


POLICY_INDEX = dict(interactive=0, still=4, coverage=5)
SPLIT_EPISODES = dict(train=2000, val=200, test=200)
SPLIT_MOMENTS = dict(train=3, val=6, test=6)
SPLIT_INDEX = dict(train=0, val=1, test=2)


def seed(split, index, counts=None, policy='interactive'):
    return (rb.SEED, POLICY_INDEX[policy], SPLIT_INDEX[split], index, 33, 97)+((38, *counts) if counts else ())


def chunk(args):
    """One chunk's episodes and branches, without frames (CPU)."""
    split, index, count, counts, *rest = args
    policy = rest[0] if rest else 'interactive'
    rng = np.random.default_rng(seed(split, index, counts, policy))
    more = dict(obstacles=counts[1], counts=tuple(counts)) if counts else {}
    return index, fp.episodes(rng, count, rb.FRAMES, SPLIT_MOMENTS[split], policy=policy, **more)


def views(rng, episode, device, stripes=0):
    """The floor's specks, the frames and the image labels for one chunk's episodes (`first_person.episodes`)."""
    b, t, k = episode['obstacle'].shape[:3]
    specks = rng.uniform(0, world.SIZE, (b, world.SPECKS, 2))
    flat = lambda x: x.reshape(b*t, *x.shape[2:])
    agent, obstacle, h = flat(episode['agent']), flat(episode['obstacle']), flat(episode['heading'])
    active, bars = np.repeat(episode['active'], t, 0), np.repeat(episode['bars'], t, 0)
    floor = np.repeat(specks, t, 0)
    frames, area, centroid, alone = [], [], [], []
    for i in range(0, b*t, BATCH):
        s = slice(i, i+BATCH)
        img, lab = fp.render(agent[s], h[s], obstacle[s], active[s], bars[s], floor[s], device, labels=True, stripes=stripes)
        frames.append(img), area.append(lab['area']), centroid.append(lab['centroid']), alone.append(lab['alone'])
    area, centroid, alone = np.concatenate(area), np.concatenate(centroid), np.concatenate(alone)
    depth, side, _ = fp.project(agent.astype(np.float64), h.astype(np.float64), obstacle.astype(np.float64))
    shown = area > 1e-3
    unflat = lambda x: x.reshape(b, t, *x.shape[1:]).astype(np.float32)
    labels = dict(
        specks=specks.astype(np.float32), agent_world=episode['agent'], obstacle_world=episode['obstacle'],
        obstacle=unflat(np.where(shown[..., None], np.nan_to_num(centroid), world.PARK)),
        visible=unflat(np.where(alone > 0, np.clip(area/np.maximum(alone, 1e-9), 0, 1), 0.)*shown),
        area=unflat(area), depth=unflat(depth), side=unflat(side), bearing=unflat(np.arctan2(side, depth)),
        distance=unflat(np.hypot(depth, side)), agent=np.full((b, t, 2), world.SIZE/2, np.float32))
    keep = ('actions', 'steps', 'heading', 'kind', 'active', 'bars', 'velocity', 'timer', 'contact', 'bounce', 'near')
    labels |= {key: episode[key] for key in keep}
    return np.concatenate(frames).reshape(b, t, world.SIZE, world.SIZE, 3), labels


def build(out, splits=None, counts=None, workers=16, device='cuda', policy='interactive', stripes=0):
    chosen = splits if splits else ('train', 'val')
    for split in chosen:
        episodes = SPLIT_EPISODES[split]
        folder = Path(out)/policy/split
        folder.mkdir(parents=True, exist_ok=True)
        frames = np.lib.format.open_memmap(folder/'frames_t2.npy.partial', mode='w+', dtype=np.uint8,
                                           shape=(episodes, rb.FRAMES, world.SIZE, world.SIZE, 3))
        jobs = [(split, i, min(rb.CHUNK, episodes-i*rb.CHUNK), counts, policy) for i in range((episodes+rb.CHUNK-1)//rb.CHUNK)]
        labels, branches = [None]*len(jobs), [None]*len(jobs)
        with ProcessPoolExecutor(workers) as pool:
            for index, (episode, branch) in pool.map(chunk, jobs):
                images, labels[index] = views(np.random.default_rng(seed(split, index, counts, policy)+(1,)), episode, device,
                                              stripes)
                frames[index*rb.CHUNK:index*rb.CHUNK+len(images)] = images
                branches[index] = branch
                print(f'{split} chunk {index+1}/{len(jobs)}', flush=True)
        frames.flush()
        del frames
        (folder/'frames_t2.npy.partial').rename(folder/'frames_t2.npy')
        np.savez(folder/'labels.npz', **{k: np.concatenate([part[k] for part in labels]) for k in labels[0]})
        np.savez(folder/'branches.npz', **{k: np.concatenate([part[k] for part in branches]) for k in branches[0]})
        meta = dict(schema='go2nav_reactive_balls.v1', hard=True, ego=True, first_person=True,
                    counts=list(counts or (1, world.K)), policy=policy, split=split, episodes=episodes,
                    frames=rb.FRAMES, moments=SPLIT_MOMENTS[split], seed=rb.SEED, react=world.REACT, flee=world.FLEE,
                    speed=list(world.SPEED), delay=list(world.DELAY), tapes=list(world.TAPES),
                    kinds=list(world.KINDS), fov_deg=float(np.degrees(fp.FOV)), cy=fp.CY, h_cam=fp.H_CAM,
                    h_obj=fp.H_OBJ, h_bar=fp.H_BAR, h_wall=fp.H_WALL, turn_rad=fp.TURN, specks=world.SPECKS,
                    action='body-frame command (forward, sideways, turn)', stripes=stripes)
        (folder/'meta.json').write_text(json.dumps(meta, indent=1))
        print(f'{policy} {split}: {episodes} episodes', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)
    b = sub.add_parser('build')
    b.add_argument('--out', required=True)
    b.add_argument('--splits', nargs='+', choices=sorted(SPLIT_EPISODES), default=None)
    b.add_argument('--counts', nargs=2, type=int, default=None, help="obstacles that exist, LO HI (P38's held-out: 4 5)")
    b.add_argument('--workers', type=int, default=16)
    b.add_argument('--policy', choices=sorted(POLICY_INDEX), default='interactive',
                   help="'still': P97b's diagnosis, the robot stands still")
    b.add_argument('--stripes', type=int, default=0, help='P97d: vertical stripes round each obstacle (0: plain)')
    b.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    b.add_argument('--memory-fraction', type=float, default=.2)
    args = parser.parse_args()
    if args.device.startswith('cuda'):
        torch.cuda.set_per_process_memory_fraction(args.memory_fraction)
    build(args.out, args.splits, args.counts, args.workers, args.device, args.policy, args.stripes)


if __name__ == '__main__':
    main()

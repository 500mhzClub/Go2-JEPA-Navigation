"""P98c1's bench (docs/dynamic/PLAN.md P98c; labels for scoring only): does a world model on first-person feature slots
forecast the obstacles in view, and does it use the robot's commands to do it?

    python -m go2nav.eval.first_person_forecast score --cache VAL_CACHE.npz --world RUN/world.pt [--out FILE.json]

The cache is `training.world_cached cache_features`' (slots carried through the validation episodes, each patch's
slot saved). At moments every 4 frames, from the world model's full history:
- **The obstacles counted:** each obstacle bound at the moment (the bench's rule, `eval.feature_slot_bench`: one
  slot's patches have IoU 0.5 or more with the patches it covers half or more of), near or middle (under 30 px).
- **The forecast:** its slot's position read directly from the rollout 1, 4 and 8 steps on, with the true commands and
  with every command in the window zeroed, against the obstacle's visible centroid (`obstacle`, 64-px view units) at
  that step, where it is still more than half visible.
- **The baselines:** holding still (the slot's position at the moment) and constant velocity (its last step). A
  reference beside them, not a baseline: constant velocity on the labels themselves (the true centroid's last step),
  which reads how much of the slots' error is their positions' noise.
- **Two errors,** median in 64-px view units:
  - **motion** (the bars): the forecast's move from the moment against the obstacle's, |(forecast - slot now) -
    (centroid then - centroid now)|. A bound slot's position sits a median 2.5 px from the obstacle's visible centroid
    (it spills onto neighbouring patches), the same for every forecast; the move removes that offset.
  - **position:** the forecast against the centroid, P83b's reading, beside.
- By near (under 15 px) and middle (15-30), and by window: **turning** (the commands' mean absolute turn over the 8
  steps at least TURNING rad a step) or **straight**.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from go2nav.data import reactive_balls as data
from go2nav.models.slot_world import SlotWorldConfig, SlotWorldModel, rollout_state, slot_state

IOU, AHEAD, EVERY = .5, (1, 4, 8), 4
TURNING = .05                    # rad a step (about 3 degrees; the view moves about 2 px a step at the centre)
WAYS = ('model', 'model, commands zeroed', 'hold', 'velocity', 'labels, velocity')
ERRORS = ('motion', 'position')


def column(x_i, w_i, i):
    return 2+(x_i*len(WAYS)+w_i)*len(AHEAD)+i


def bound_slots(assign, cover, slots):
    """Each patch's slot (E, N) and the obstacles' patch covers (E, O, N) at one frame to each obstacle's bound slot
    (E, O), -1 where none has IoU >= 0.5 (or the obstacle covers no patch)."""
    members = assign[:, None, :] == np.arange(slots)[None, :, None]                        # (E, K, N)
    own = cover >= .5                                                                        # (E, O, N)
    inter = (members[:, None] & own[:, :, None]).sum(-1)                                     # (E, O, K)
    union = (members[:, None] | own[:, :, None]).sum(-1)
    iou = inter/np.maximum(union, 1)
    best = iou.argmax(-1)
    return np.where((np.take_along_axis(iou, best[..., None], -1)[..., 0] >= IOU) & own.any(-1), best, -1)


@torch.no_grad()
def scene_features(path, episodes, device):
    """P102: the scene stream's standardised features (E, T, S, F) from P100's cache, checked against the slots' episodes."""
    z = np.load(path)
    assert np.array_equal(z['episodes'][:len(episodes)], episodes), 'the scene cache has other episodes'
    return torch.from_numpy(z['features'][:len(episodes)]).to(device)


def score(cache_path, world_path, corpus=None, features=None, device='cuda', scene=None):
    device = torch.device(device)
    if device.type == 'cuda':
        torch.cuda.set_per_process_memory_fraction(.3)
    c = np.load(cache_path)
    corpus, features = corpus or str(c['data']), features or str(c['features'])
    episodes = c['episodes']
    v = torch.from_numpy(c['vectors'].astype(np.float32)).to(device)
    p = torch.from_numpy(c['positions']).to(device)
    a = torch.from_numpy(c['actions']).to(device)
    assign = c['assign']
    cover = np.load(Path(features)/'lewm_val_cover.npy', mmap_mode='r')
    _, labels, _ = data.load(corpus, str(c['policy']), 'val', 't2', mmap=True)
    obst, live, vis, dist = (labels[k][episodes] for k in ('obstacle', 'active', 'visible', 'distance'))
    st = torch.load(world_path, map_location='cpu', weights_only=False)
    world = SlotWorldModel(SlotWorldConfig(**st['config'])).to(device)
    world.load_state_dict(st['model'])
    world.eval()
    n, size, slots = world.config.history, world.config.size, v.shape[2]
    sc = scene_features(scene, episodes, device) if world.config.scene_tokens else None   # P102

    @torch.no_grad()
    def roll(hist, acts, t0):
        if sc is None:
            return rollout_state(world, hist, acts, max(AHEAD))
        return torch.cat([rollout_state(world, hist[j:j+50], acts[j:j+50], max(AHEAD), scene=sc[j:j+50, t0-n+1:t0+1].float())
                          for j in range(0, len(hist), 50)])
    rows = []                                    # per obstacle and moment: band, turning, then per way and step the error
    turn = np.abs(c['actions'][..., 2])
    for t0 in range(n-1, v.shape[1]-max(AHEAD), EVERY):
        acts = a[:, t0-n+1:t0+max(AHEAD)]
        hist = slot_state(world, v[:, t0-n+1:t0+1], p[:, t0-n+1:t0+1])
        guess = {'model': roll(hist, acts, t0)[..., -2:]*size,
                 'model, commands zeroed': roll(hist, torch.zeros_like(acts), t0)[..., -2:]*size}
        guess = {k: x.cpu().numpy() for k, x in guess.items()}
        p0, p1 = p[:, t0].cpu().numpy(), p[:, t0-1].cpu().numpy()
        cov = np.asarray(cover[:len(episodes), t0]).reshape(len(episodes), cover.shape[2], -1)
        slot = bound_slots(assign[:, t0].astype(int), cov, slots)                                # (E, O)
        turning = turn[:, t0:t0+max(AHEAD)].mean(1) >= TURNING                                   # (E,)
        for j in range(obst.shape[2]):
            e = np.flatnonzero(live[:, j] & (vis[:, t0, j] > .5) & (slot[:, j] >= 0) & (dist[:, t0, j] < 30))
            if not len(e):
                continue
            ks = slot[e, j]
            row = np.full((len(e), 2+len(ERRORS)*len(WAYS)*len(AHEAD)), np.nan)
            row[:, 0], row[:, 1] = dist[e, t0, j] >= 15, turning[e]
            for i, k in enumerate(AHEAD):
                truth = obst[e, t0+k, j]
                seen = vis[e, t0+k, j] > .5
                est = dict(hold=p0[e, ks], velocity=p0[e, ks]+k*(p0[e, ks]-p1[e, ks]),
                           **{w: guess[w][e, k-1, ks] for w in WAYS[:2]})
                o0, o1 = obst[e, t0, j], obst[e, t0-1, j]
                est['labels, velocity'] = np.where((vis[e, t0-1, j] > .5)[:, None], o0+k*(o0-o1), np.nan)
                for w_i, w in enumerate(WAYS):
                    start = o0 if w == 'labels, velocity' else p0[e, ks]
                    moved = np.linalg.norm((est[w]-start)-(truth-o0), axis=-1)
                    placed = np.linalg.norm(est[w]-truth, axis=-1)
                    for x_i, err in enumerate((moved, placed)):
                        row[:, column(x_i, w_i, i)] = np.where(seen, err, np.nan)
            rows.append(row)
    rows = np.concatenate(rows)
    groups = {'near and middle': np.ones(len(rows), bool), 'near': rows[:, 0] == 0, 'middle': rows[:, 0] == 1,
              'turning': rows[:, 1] == 1, 'straight': rows[:, 1] == 0}
    out = dict(cache=str(cache_path), world=str(world_path), counted=int(len(rows)))
    for g, sel in groups.items():
        out[g] = dict(share=float(sel.mean()))
        for x_i, x in enumerate(ERRORS):
            out[g][x] = {w: {str(k): float(np.nanmedian(rows[sel, column(x_i, w_i, i)])) for i, k in enumerate(AHEAD)}
                         for w_i, w in enumerate(WAYS)}
    return out


def report(out, name=''):
    lines = [f'{name}: bound obstacles, median error (64-px view units) at ' + ' / '.join(map(str, AHEAD)) + ' steps']
    for x in ERRORS:
        for g in ('near and middle', 'near', 'middle', 'turning', 'straight'):
            lines.append(f'  {x}, {g} ({out[g]["share"]:.0%}): ' + '; '.join(
                f'{w} ' + ' / '.join(f'{out[g][x][w][str(k)]:.2f}' for k in AHEAD) for w in WAYS))
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)
    s = sub.add_parser('score')
    s.add_argument('--cache', required=True)
    s.add_argument('--world', required=True)
    s.add_argument('--device', default='cuda')
    s.add_argument('--out', default=None)
    s.add_argument('--scene', default=None, help='P102: the scene cache (P100\'s), for a world model with scene tokens')
    args = parser.parse_args()
    out = score(args.cache, args.world, device=args.device, scene=args.scene)
    if args.out:
        Path(args.out).write_text(json.dumps(out, indent=1))
    print(report(out, Path(args.world).parent.name))


if __name__ == '__main__':
    main()

"""P100a's bench (docs/dynamic/PLAN.md P100; labels only to pick and score the obstacles): the scene stream's view
shift, read as P99's benches read a slot's.

An obstacle is found in a grid of patch features by matching (`locate`). Its descriptor is its tokens' mean feature
at the moment, each token weighted by how much of it the obstacle covers. The best-matching token and the connected
tokens whose cosine similarity with it is at least theta form its region; the region's similarity-weighted centre is
its place, in 64-px view units (x column, y row). The error read is the move from the moment, as P99's motion error,
so the matching's own offset cancels.

- `floor`: the matching on the true features at 1 / 4 / 8 frames on (the method's own error), by theta and grid.
- `score`: the episodes (the model, the model with every command zeroed, holding still, the matching floor) and the
  validation tapes (P99's readings: the tapes' first step, the quiet-pair error between two plans, the response
  explained).

The obstacles are P99's: near or middle (under 30 px away), more than half visible, bound by P98b round 2's slots at
the moment (a P99 slot cache), so the numbers compare with P99's. Moments t0 = 11, 15, ... as P99's forecast bench.

Run: python -m go2nav.eval.patch_view_shift floor --cache P100_CACHE --slots P99_CACHE [--grid 16] [--thetas ...]
     python -m go2nav.eval.patch_view_shift score --cache P100_VAL --slots P99_VAL --branches P99_VAL_BRANCHES --world W
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from go2nav.data import reactive_balls as data
from go2nav.eval.first_person_forecast import EVERY, bound_slots
from go2nav.eval.first_person_response import AHEAD, QUIET, REACTS, explained
from go2nav.models.patch_world import pool
from go2nav.sim import first_person as fp
from go2nav.training.patch_world import load

SIZE, FIRST, THETA = 64., 11, .4      # THETA chosen on training episodes (P100a's check)


def locate(desc, grid, theta=THETA):
    """Descriptors (M, D) and grids (M, N, D) on a square grid to places (M, 2) in 64-px view units (x, y): from the
    best-matching token, the connected tokens (8-neighbours) whose cosine similarity with the descriptor is at least
    `theta` form the obstacle's region, and its place is their similarity-weighted centre. A single best token wanders
    across a large obstacle from frame to frame; the region's centre does not (P100a's check)."""
    m, n = grid.shape[:2]
    side = int(round(n**.5))
    cell = SIZE/side
    idx = torch.arange(n, device=grid.device)
    xy = torch.stack(((idx % side+.5)*cell, (idx//side+.5)*cell), -1)                  # (N, 2)
    sim = F.cosine_similarity(grid, desc[:, None, :], dim=-1)                            # (M, N)
    ok = (sim >= theta).reshape(m, 1, side, side).float()
    region = F.one_hot(sim.argmax(-1), n).float().reshape(m, 1, side, side)
    for _ in range(n):                                                                   # grow within the threshold
        grown = torch.maximum(F.max_pool2d(region, 3, 1, 1)*ok, region)
        if torch.equal(grown, region):
            break
        region = grown
    w = region.reshape(m, n)*sim.clamp(min=0)
    return (w[..., None]*xy[None]).sum(1)/w.sum(-1, keepdim=True).clamp(min=1e-6)


def descriptor(grid, weight):
    """Grids (M, N, D) and each token's obstacle cover (M, N) to descriptors (M, D)."""
    return (weight[..., None]*grid).sum(-2)/weight.sum(-1, keepdim=True).clamp(min=1e-6)


def pooled_cover(cover, side):
    """The labels' 16 x 16 cover (..., 16, 16) to (..., side * side), each token the mean cover of its patches."""
    flat = np.asarray(cover, np.float32).reshape(*cover.shape[:-2], -1, 1)
    return flat[..., 0] if side == 16 else pool(flat, side)[..., 0]


def moments(slots_cache, role, policy_split):
    """P99's obstacles: (row, episode, t0, obstacle) for every bound near or middle obstacle more than half visible."""
    c = np.load(slots_cache)
    cover = np.load(Path(str(c['features']))/f'{role}_cover.npy', mmap_mode='r')
    _, lab, _ = data.load(str(c['data']), str(c['policy']), policy_split, 't2', mmap=True)
    episodes, assign = c['episodes'], c['assign']
    out = []
    for t in range(FIRST, assign.shape[1]-max(AHEAD), EVERY):
        cov = np.asarray(cover[:len(episodes), t]).reshape(len(episodes), cover.shape[2], -1)
        slot = bound_slots(assign[:, t].astype(int), cov, int(assign.max())+1)
        e_all = episodes
        for o in range(slot.shape[1]):
            ok = np.flatnonzero(np.asarray(lab['active'])[e_all, o] & (np.asarray(lab['visible'])[e_all, t, o] > .5)
                                & (np.asarray(lab['distance'])[e_all, t, o] < 30) & (slot[:, o] >= 0))
            out += [(int(i), int(e_all[i]), t, o) for i in ok]
    return np.array(out), lab, cover


def grids(cache, side):
    """The split's standardised features at `side` tokens a side: the pooled cache (8), or the source files (16)."""
    c = np.load(cache)                                   # an npz member is read whole on each access: read each once
    if side == int(c['grid']):
        feats = c['features']
        return lambda i, t: feats[i, t].astype(np.float32)
    root, role = Path(str(c['source'])), dict(train='lewm_train', val='lewm_val')[str(c['split'])]
    mean, spread, episodes = c['mean'], c['spread'], c['episodes']
    return lambda i, t: (np.load(root/role/f'ep{int(episodes[i]):04d}.npy', mmap_mode='r')[t].astype(np.float32)-mean)/spread


def floor(cache, slots_cache, thetas=(.3, .4, .5), side=8, limit=None, device='cpu'):
    c = np.load(cache)
    split = str(c['split'])
    rows, lab, cover = moments(slots_cache, dict(train='lewm_train', val='lewm_val')[split], split)
    if limit:
        rows = rows[np.random.default_rng(0).permutation(len(rows))[:limit]]
    get = grids(cache, side)
    obst = np.asarray(lab['obstacle'])
    vis = np.asarray(lab['visible'])
    out = {}
    g0 = torch.from_numpy(np.stack([get(i, t) for i, _, t, _ in rows])).to(device)
    w0 = torch.from_numpy(np.stack([pooled_cover(cover[i, t, o], side) for i, _, t, o in rows])).to(device)
    desc = descriptor(g0, w0)
    for theta in thetas:
        here = locate(desc, g0, theta).cpu().numpy()
        out[theta] = {}
        for k in AHEAD:
            keep = np.array([vis[e, t+k, o] > .5 for _, e, t, o in rows])
            sel = rows[keep]
            gk = torch.from_numpy(np.stack([get(i, t+k) for i, _, t, _ in sel])).to(device)
            then = locate(desc[torch.from_numpy(keep).to(device)], gk, theta).cpu().numpy()
            truth = np.stack([obst[e, t+k, o]-obst[e, t, o] for _, e, t, o in sel])
            err = np.linalg.norm((then-here[keep])-truth, axis=-1)
            out[theta][k] = dict(median=float(np.median(err)), n=int(keep.sum()), move=float(np.median(np.linalg.norm(truth, axis=-1))))
    return dict(cache=str(cache), side=side, samples=int(len(rows)), floor=out)


@torch.no_grad()
def score(cache, slots_cache, branches, world_path, device='cuda', theta=THETA):
    device = torch.device(device)
    if device.type == 'cuda':
        torch.cuda.set_per_process_memory_fraction(.3)
    world = load(world_path, device)
    n = world.config.history
    c = np.load(cache)
    feats, acts = c['features'], c['actions']
    side = int(c['grid'])
    rows, lab, cover = moments(slots_cache, 'lewm_val', 'val')
    obst, vis = np.asarray(lab['obstacle']), np.asarray(lab['visible'])
    out = dict(world=str(world_path), theta=theta, side=side)
    # the episodes
    keys = sorted({(i, t) for i, _, t, _ in rows})
    where = {k: j for j, k in enumerate(keys)}
    hist = torch.from_numpy(np.stack([feats[i, t-n+1:t+1] for i, t in keys]).astype(np.float32))
    act = torch.from_numpy(np.stack([acts[i, t-n+1:t+max(AHEAD)] for i, t in keys]))
    pred, kept = {}, [k-1 for k in AHEAD]                                               # only the scored steps
    for name, a in (('model', act), ('model, commands zeroed', torch.zeros_like(act))):
        parts = [world.rollout(hist[j:j+256].to(device), a[j:j+256].to(device), max(AHEAD))[:, kept].cpu()
                 for j in range(0, len(keys), 256)]
        pred[name] = torch.cat(parts)                                                    # (K, len(AHEAD), N, D)
    now = torch.from_numpy(np.stack([feats[i, t] for i, _, t, _ in rows]).astype(np.float32))
    w0 = torch.from_numpy(np.stack([pooled_cover(cover[i, t, o], side) for i, _, t, o in rows]))
    desc = descriptor(now, w0)
    here = locate(desc, now, theta).numpy()
    ways = {}
    for k in AHEAD:
        keep = np.array([vis[e, t+k, o] > .5 for _, e, t, o in rows])
        sel = rows[keep]
        truth = np.stack([obst[e, t+k, o]-obst[e, t, o] for _, e, t, o in sel])
        jj = [where[(i, t)] for i, _, t, _ in sel]
        d = desc[torch.from_numpy(keep)]
        got = {name: locate(d, p[jj, AHEAD.index(k)], theta).numpy()-here[keep] for name, p in pred.items()}
        got['matching floor'] = locate(d, torch.from_numpy(np.stack([feats[i, t+k] for i, _, t, _ in sel]).astype(np.float32)),
                                       theta).numpy()-here[keep]
        got['hold'] = np.zeros_like(truth)
        for name, move in got.items():
            ways.setdefault(name, {})[k] = float(np.median(np.linalg.norm(move-truth, axis=-1)))
        ways.setdefault('obstacle move', {})[k] = float(np.median(np.linalg.norm(truth, axis=-1)))
    out['episodes'] = dict(samples=int(len(rows)), motion=ways)
    # the tapes
    b = np.load(branches)
    assert np.array_equal(b['episodes'], c['episodes'][:len(b['episodes'])])
    t0, ba, ha = b['t0'], b['branch_actions'], b['hist_actions']
    cen, bvis = b['label_centroid'], b['label_visible'].astype(np.float32)
    tapes = ba.shape[2]
    E, M = t0.shape
    hist = torch.from_numpy(np.stack([feats[i, t0[i, m]-n+1:t0[i, m]+1] for i in range(E) for m in range(M)]).astype(np.float32))
    hist = hist.repeat_interleave(tapes, 0)
    act = torch.from_numpy(np.concatenate((np.repeat(ha[:, :, None, -(n-1):], tapes, 2), ba[:, :, :, :max(AHEAD)]), 3)
                           .reshape(E*M*tapes, n-1+max(AHEAD), -1).astype(np.float32))
    tp = torch.cat([world.rollout(hist[j:j+256].to(device), act[j:j+256].to(device), max(AHEAD))[:, kept].cpu()
                    for j in range(0, len(hist), 256)]).reshape(E, M, tapes, len(AHEAD), *hist.shape[-2:])
    assign99 = np.load(slots_cache)['assign']
    slots99 = int(assign99.max())+1
    first, pairs = [], []
    for i, e in enumerate(b['episodes']):
        for m in range(M):
            t = int(t0[i, m])
            cov = np.asarray(cover[i, t]).reshape(1, cover.shape[2], -1)
            slot = bound_slots(assign99[i:i+1, t].astype(int), cov, slots99)[0]
            for o in range(len(slot)):
                if not (lab['active'][e, o] and slot[o] >= 0 and vis[e, t, o] > .5 and lab['distance'][e, t, o] < 30):
                    continue
                g = torch.from_numpy(feats[i, t].astype(np.float32))[None]
                d = descriptor(g, torch.from_numpy(pooled_cover(cover[i, t, o], side))[None])
                h = locate(d, g, theta)[0].numpy()
                loc = locate(d.expand(tapes*len(AHEAD), -1), tp[i, m].reshape(tapes*len(AHEAD), *tp.shape[-2:]), theta).numpy()
                loc = loc.reshape(tapes, len(AHEAD), 2)
                for a in range(tapes):
                    if bvis[i, m, a, a, 0, o] > .5:
                        cmd = ba[i, m, a, 0]
                        hard = abs(cmd[2]) >= .9*fp.TURN and np.linalg.norm(cmd[:2]) >= 2.5
                        first.append((np.linalg.norm((loc[a, 0]-h)-(cen[i, m, a, a, 0, o]-obst[e, t, o])), hard))
                for a in range(tapes):
                    for bb in range(a+1, tapes):
                        for ki, k in enumerate(AHEAD):
                            j = k-1
                            if min(bvis[i, m, a, a, j, o], bvis[i, m, bb, bb, j, o], bvis[i, m, a, bb, j, o]) <= .5:
                                continue
                            delta = cen[i, m, a, a, j, o]-cen[i, m, bb, bb, j, o]
                            react = cen[i, m, a, a, j, o]-cen[i, m, a, bb, j, o]
                            est = loc[a, ki]-loc[bb, ki]
                            pairs.append((i, k, np.linalg.norm(react), np.linalg.norm(delta), np.linalg.norm(est-delta)))
    first, pairs = np.array(first), np.array(pairs)
    out['tapes'] = dict(first_step=float(np.median(first[:, 0])), first_step_hard=float(np.median(first[first[:, 1] > 0, 0])),
                        first_samples=int(len(first)), hard_share=float(first[:, 1].mean()))
    rng = np.random.default_rng(0)
    for k in AHEAD:
        at = pairs[:, 1] == k
        reacts, quiet = at & (pairs[:, 2] > REACTS), at & (pairs[:, 2] < QUIET)
        out['tapes'][str(k)] = dict(pairs=int(at.sum()), reacting=int(reacts.sum()), quiet=int(quiet.sum()),
                                    quiet_median=float(np.median(pairs[quiet, 4])) if quiet.any() else None,
                                    response=explained(pairs[:, 4], pairs[:, 2], pairs[:, 0], reacts, rng),
                                    contrast=explained(pairs[:, 4], pairs[:, 3], pairs[:, 0], at, rng))
    return out


def report(out, name=''):
    ep = out['episodes']['motion']
    lines = [f'{name}: obstacles bound by P98b round 2 (near and middle), motion error (64-px view units) at 1 / 4 / 8 steps']
    for way, r in ep.items():
        lines.append(f'  {way:24s} ' + ' / '.join(f'{r[k]:.2f}' for k in AHEAD))
    t = out['tapes']
    lines.append(f'  tapes\' first step: median {t["first_step"]:.2f} px ({t["first_samples"]} samples); hard turn with a '
                 f'full step {t["first_step_hard"]:.2f} ({t["hard_share"]:.0%})')
    for k in AHEAD:
        r = t[str(k)]
        q = f'{r["quiet_median"]:.2f}' if r['quiet_median'] is not None else '-'
        lines.append(f'  {k} steps: {r["pairs"]} pairs ({r["reacting"]} reacting, {r["quiet"]} quiet): quiet error {q}; '
                     f'response {r["response"]["value"]:+.2f} [{r["response"]["low"]:+.2f}, {r["response"]["high"]:+.2f}]; '
                     f'contrast {r["contrast"]["value"]:+.2f}')
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)
    f = sub.add_parser('floor')
    f.add_argument('--cache', required=True)
    f.add_argument('--slots', required=True)
    f.add_argument('--grid', type=int, default=8)
    f.add_argument('--thetas', type=float, nargs='+', default=[.3, .4, .5])
    f.add_argument('--limit', type=int, default=None)
    s = sub.add_parser('score')
    s.add_argument('--cache', required=True)
    s.add_argument('--slots', required=True)
    s.add_argument('--branches', required=True)
    s.add_argument('--world', required=True)
    s.add_argument('--device', default='cuda')
    s.add_argument('--theta', type=float, default=THETA)
    s.add_argument('--out', default=None)
    args = parser.parse_args()
    if args.command == 'floor':
        out = floor(args.cache, args.slots, tuple(args.thetas), args.grid, args.limit)
        for theta, r in out['floor'].items():
            print(f'grid {out["side"]}, theta {theta}: matching floor ' + ' / '.join(f'{r[k]["median"]:.2f}' for k in AHEAD)
                  + f' px at 1 / 4 / 8 frames ({out["samples"]} obstacles; their moves ' + ' / '.join(
                      f'{r[k]["move"]:.2f}' for k in AHEAD) + ')')
    else:
        out = score(args.cache, args.slots, args.branches, args.world, args.device, args.theta)
        if args.out:
            Path(args.out).write_text(json.dumps(out, indent=1))
        print(report(out, Path(args.world).parent.name))


if __name__ == '__main__':
    main()

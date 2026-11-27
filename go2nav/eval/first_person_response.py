"""P98c2's bench (docs/dynamic/PLAN.md P98c2; labels for scoring only): does a first-person world model on feature slots
predict how the obstacles in view respond to the robot's plan?

    python -m go2nav.eval.first_person_response score --branches VAL_BRANCHES.npz --cache VAL_CACHE.npz --world RUN/world.pt

The validation episodes' paired branches (`training.world_cached feature_branches`: 4 tapes of 16 commands from each
of 6 moments, the obstacles reacting as the simulator has them). From each moment's history the model is rolled out
under every tape. Counted: each obstacle bound at the moment (`eval.feature_slot_bench`'s rule), near or middle, more
than half visible then; for each pair of tapes (a, b) and step k where it is more than half visible on both tapes (and
tape b's path seen from tape a's poses):
- **The contrast** Δ = c(a, a) - c(b, b), the obstacle's visible centroid on tape a less on tape b (64-px view units);
  the model's is its slot's forecast on a less on b. It is mostly the view's shift between the plans.
- **The response** R = c(a, a) - c(a, b): from tape a's poses, the obstacle where it went on tape a less where it went
  on tape b. It is the part of the contrast that is the obstacle's reaction to the plan; the rest, c(a, b) - c(b, b),
  is the view's shift alone.
- **Contrast explained** = 1 - Σ|model's contrast - Δ|² / Σ|Δ|², over every counted pair.
- **Response explained** = 1 - Σ|model's contrast - Δ|² / Σ|R|², over the pairs where the obstacle reacts (|R| > REACTS
  px). A forecast that gets the view's shift exactly and predicts no reaction scores 0; one that also predicts the
  reaction scores up to 1. A 95% interval by resampling episodes.
- **Quiet pairs** (|R| under 0.1 px, no reaction): the median of |model's contrast - Δ|, the view's shift error alone.
- References beside the model: the **slot floor** (the bound slot's own observed positions on the tapes, the best a
  forecast of the slots can do) and **the view's shift alone** (c(a, b) - c(b, b), exact geometry and no reaction).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from go2nav.data import reactive_balls as data
from go2nav.eval.first_person_forecast import bound_slots, scene_features
from go2nav.models.slot_world import SlotWorldConfig, SlotWorldModel, rollout_state, slot_state

AHEAD, REACTS, QUIET, RESAMPLES = (1, 4, 8), 1., .1, 1000
WAYS = ('model', 'slot floor', "view's shift alone")


@torch.no_grad()
def forecasts(world, b, device, batch=256, scene=None):
    """The model's slot positions (E, M, A, max(AHEAD), K, 2) px under every tape from each moment's history. With
    scene tokens (P102), `scene` is the episodes' scene features (E, T, S, F) on the device, rows as `b`'s episodes."""
    if world.config.scene_tokens:
        batch = min(batch, 64)
        n = world.config.history
        start = torch.from_numpy(b['t0'].reshape(-1).astype(np.int64)-n+1)
    e, m, a = b['branch_actions'].shape[:3]
    hv, hp = b['hist_vectors'], b['hist_positions']
    out = np.zeros((e*m*a, max(AHEAD), hv.shape[-2], 2), np.float32)
    flat = lambda x: x.reshape(e*m, *x.shape[2:])
    hv, hp, ha, ba = flat(hv), flat(hp), flat(b['hist_actions']), flat(b['branch_actions'])
    rows = np.arange(e*m).repeat(a)
    tape = np.tile(np.arange(a), e*m)
    for i in range(0, len(rows), batch):
        r, t = rows[i:i+batch], tape[i:i+batch]
        hist = slot_state(world, torch.from_numpy(hv[r].astype(np.float32)).to(device),
                          torch.from_numpy(hp[r]).to(device))
        acts = torch.from_numpy(np.concatenate((ha[r], ba[r, t, :max(AHEAD)]), 1).astype(np.float32)).to(device)
        view = None
        if world.config.scene_tokens:                # each row's moment: its episode's scene over the history
            rr = torch.from_numpy(r)
            frames = start[rr][:, None]+torch.arange(n)
            view = scene[(rr//b['t0'].shape[1])[:, None].to(scene.device), frames.to(scene.device)].float()
        out[i:i+batch] = (rollout_state(world, hist, acts, max(AHEAD), scene=view)[..., -2:]*world.config.size).cpu().numpy()
    return out.reshape(e, m, a, max(AHEAD), *out.shape[-2:])


def explained(err, ref, episode, sel, rng):
    """1 - Σ err² / Σ ref² over `sel`, and its 95% interval by resampling episodes."""
    e2, r2, ep = (err**2)[sel], (ref**2)[sel], episode[sel]
    if not len(ep):
        return dict(value=None, low=None, high=None, n=0)
    uniq = np.unique(ep)
    se, sr = np.bincount(np.searchsorted(uniq, ep), e2, len(uniq)), np.bincount(np.searchsorted(uniq, ep), r2, len(uniq))
    draws = rng.integers(0, len(uniq), (RESAMPLES, len(uniq)))
    boot = 1-se[draws].sum(1)/sr[draws].sum(1)
    return dict(value=float(1-se.sum()/sr.sum()), low=float(np.percentile(boot, 2.5)),
                high=float(np.percentile(boot, 97.5)), n=int(len(ep)))


def score(branches, cache, world_path, device='cuda', scene=None):
    device = torch.device(device)
    if device.type == 'cuda':
        torch.cuda.set_per_process_memory_fraction(.3)
    b, c = np.load(branches), np.load(cache)
    assert np.array_equal(b['episodes'], c['episodes'][:len(b['episodes'])])
    st = torch.load(world_path, map_location='cpu', weights_only=False)
    world = SlotWorldModel(SlotWorldConfig(**st['config'])).to(device)
    world.load_state_dict(st['model'])
    world.eval()
    sc = scene_features(scene, b['episodes'], device) if world.config.scene_tokens else None   # P102
    guess = forecasts(world, b, device, scene=sc)
    t0, episodes = b['t0'], b['episodes']
    cover = np.load(Path(str(c['features']))/'lewm_val_cover.npy', mmap_mode='r')
    _, lab, _ = data.load(str(c['data']), str(c['policy']), 'val', 't2', mmap=True)
    cen, vis = b['label_centroid'], b['label_visible'].astype(np.float32)
    tapes = cen.shape[2]
    pairs = [(x, y) for x in range(tapes) for y in range(tapes) if x < y]
    rows = []                         # episode, k, |R|, then per way the contrast error, and |Δ|, |R| vectors' parts
    for i, e in enumerate(episodes):
        for m in range(t0.shape[1]):
            t = t0[i, m]
            cov = np.asarray(cover[i, t]).reshape(1, cover.shape[2], -1)
            slot = bound_slots(c['assign'][i:i+1, t].astype(int), cov, c['assign'].max()+1)[0]
            for o in range(len(slot)):
                if not (lab['active'][e, o] and slot[o] >= 0 and lab['visible'][e, t, o] > .5 and lab['distance'][e, t, o] < 30):
                    continue
                s = slot[o]
                for a, bb in pairs:
                    for k in AHEAD:
                        j = k-1
                        if min(vis[i, m, a, a, j, o], vis[i, m, bb, bb, j, o], vis[i, m, a, bb, j, o]) <= .5:
                            continue
                        delta = cen[i, m, a, a, j, o]-cen[i, m, bb, bb, j, o]
                        react = cen[i, m, a, a, j, o]-cen[i, m, a, bb, j, o]
                        est = (guess[i, m, a, j, s]-guess[i, m, bb, j, s],
                               b['branch_positions'][i, m, a, j, s]-b['branch_positions'][i, m, bb, j, s],
                               cen[i, m, a, bb, j, o]-cen[i, m, bb, bb, j, o])
                        rows.append((i, k, np.linalg.norm(react), np.linalg.norm(delta),
                                     *(np.linalg.norm(x-delta) for x in est)))
    rows = np.array(rows, np.float64)
    rng = np.random.default_rng(0)
    out = dict(branches=str(branches), world=str(world_path), counted=int(len(rows)))
    for k in AHEAD:
        at = rows[:, 1] == k
        reacts, quiet = at & (rows[:, 2] > REACTS), at & (rows[:, 2] < QUIET)
        out[str(k)] = dict(pairs=int(at.sum()), reacting=int(reacts.sum()), quiet=int(quiet.sum()),
                           reaction_median=float(np.median(rows[reacts, 2])) if reacts.any() else None)
        for w_i, w in enumerate(WAYS):
            err = rows[:, 4+w_i]
            out[str(k)][w] = dict(contrast=explained(err, rows[:, 3], rows[:, 0], at, rng),
                                  response=explained(err, rows[:, 2], rows[:, 0], reacts, rng),
                                  quiet_median=float(np.median(err[quiet])) if quiet.any() else None,
                                  reacting_median=float(np.median(err[reacts])) if reacts.any() else None)
    return out


def report(out, name=''):
    lines = [f'{name}: the response to the plan (pairs of tapes; explained, 95% interval; median errors px)']
    for k in AHEAD:
        r = out[str(k)]
        lines.append(f'  {k} steps: {r["pairs"]} pairs, {r["reacting"]} reacting (|R| median {r["reaction_median"]:.2f} px), '
                     f'{r["quiet"]} quiet')
        for w in WAYS:
            x = r[w]
            lines.append(f'    {w:20s} response {x["response"]["value"]:+.2f} [{x["response"]["low"]:+.2f}, '
                         f'{x["response"]["high"]:+.2f}]; contrast {x["contrast"]["value"]:+.2f}; error reacting '
                         f'{x["reacting_median"]:.2f}, quiet {x["quiet_median"]:.2f}')
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)
    s = sub.add_parser('score')
    s.add_argument('--branches', required=True)
    s.add_argument('--cache', required=True)
    s.add_argument('--world', required=True)
    s.add_argument('--device', default='cuda')
    s.add_argument('--out', default=None)
    s.add_argument('--scene', default=None, help='P102: the scene cache (P100\'s), for a world model with scene tokens')
    args = parser.parse_args()
    out = score(args.branches, args.cache, args.world, args.device, args.scene)
    if args.out:
        Path(args.out).write_text(json.dumps(out, indent=1))
    print(report(out, Path(args.world).parent.name))


if __name__ == '__main__':
    main()

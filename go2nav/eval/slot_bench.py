"""P38's measures (docs/dynamic/PLAN.md P38 item 3) on a hard toy's validation episodes. Labels are for scoring only.

    python -m go2nav.eval.slot_bench score --data ROOT --slots RUN/slots.pt [--others blobs detector] [--name NAME]

writes RUN/bench_<name>.json (name: the data folder's by default) and RUN/tracks_<name>.npz: the slots carried
through whole episodes (diagnosis), each slot's position NaN where it is not in use, and its mass.

**Windows** of 11 frames: the 2 history frames, the history's last frame t0, and 8 after, at every 4th t0 from 2
(P33's moments), the windows P39's JEPA will use. The slots start fresh at each window's first frame, from a fixed
seed. A slot is **in use** when its mask holds at least `IN_USE_PX` px (half a disc): a ruler for scoring only.
- **Found:** of the obstacles that exist and are more than half visible, at every window frame, the share with a
  slot in use within 1 px; **error:** the found slots' mean distance; broken down as P37's misses were (the agent
  within 8 px, another obstacle within 8 px, partly under a bar, or in the open).
- **Identity** (P33's): of the obstacles found at t0, the share whose slot (the nearest in use) is within 1 px of the
  same obstacle at both earlier frames where it is more than half visible.
- **Held 8 steps** (P37's diagnosis): of those found at t0 and more than half visible at t0 + 8, the share whose slot
  is within 1 px of the same obstacle there.
- **The agent:** the share of window frames with a slot in use within 1 px of it.
- **Count:** of the window frames where every obstacle is more than half visible, the share where the slots in use
  equal the objects (the agent included), with the shares of too few and too many.

**Beside them** (`--others`), on the same windows: estimators' tracks (`data.hard_tracks`): found and count from
their detections at each frame (the agent by its colour, counted as one), identity and held from their chains through
the window (a chain lost after t0 is not held).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from go2nav.data import hard_tracks as ht
from go2nav.data import reactive_balls as data
from go2nav.training.balls import to_pixels

FOUND_PX, VISIBLE, IN_USE_PX, NEAR_PX = 1., .5, 14., 8.
OWNED = .5                                           # P97d: in use by ownership, the share of some pixel a mask holds
HISTORY, AFTER, EVERY = 2, 8, 4
SEED = 2026111839


def moments(episodes, frames):
    e, t0 = np.meshgrid(np.arange(episodes), np.arange(HISTORY, frames-AFTER, EVERY), indexing='ij')
    return e.ravel(), t0.ravel()


def window_frames(t0):
    return (t0-HISTORY)[:, None]+np.arange(HISTORY+1+AFTER)                                     # (W, L)


@torch.no_grad()
def slot_windows(model, frames, actions, e, t0, device, batch=32, peaks=False):
    """The slots started fresh at each window's first frame: positions (W, L, K, 2) px and masses (W, L, K) px; with
    `peaks` (P97d), also each mask's largest share of a pixel (W, L, K)."""
    g = torch.Generator(device=device).manual_seed(SEED)
    pos, mass, peak = [], [], []
    for i in range(0, len(e), batch):
        t, ee = window_frames(t0[i:i+batch]), e[i:i+batch, None]
        px = to_pixels(torch.from_numpy(frames[ee, t]).to(device))
        slots, p, att, _ = model(px, torch.from_numpy(actions[ee, t[:, :-1]]).to(device), g)
        masks = model.masks(slots, p, att)[:, :, 1:]
        pos.append(p.cpu().numpy()), mass.append(masks.sum(-1).cpu().numpy()), peak.append(masks.amax(-1).cpu().numpy())
    return (np.concatenate(pos), np.concatenate(mass)) + ((np.concatenate(peak),) if peaks else ())


@torch.no_grad()
def slot_episodes(model, frames, actions, device, batch=25, chunk=10, peaks=False):
    """The slots carried through whole episodes in chunks of frames (diagnosis): (E, T, K, 2) and (E, T, K); with
    `peaks` (P97d), also each mask's largest share of a pixel (E, T, K)."""
    g = torch.Generator(device=device).manual_seed(SEED+1)
    episodes, length = frames.shape[:2]
    pos, mass, peak = [], [], []
    for i in range(0, episodes, batch):
        state, ps, ms, ks = None, [], [], []
        for s in range(0, length, chunk):
            px = to_pixels(torch.from_numpy(frames[i:i+batch, s:s+chunk]).to(device))
            a = actions[i:i+batch, s:s+chunk-1] if state is None else actions[i:i+batch, s-1:s+chunk-1]
            slots, p, att, _ = model(px, torch.from_numpy(np.ascontiguousarray(a)).to(device), g, state)
            masks = model.masks(slots, p, att)[:, :, 1:]
            state = (slots[:, -1], p[:, -1], getattr(model, 'last_scales', None))
            ps.append(p.cpu().numpy()), ms.append(masks.sum(-1).cpu().numpy()), ks.append(masks.amax(-1).cpu().numpy())
        pos.append(np.concatenate(ps, 1)), mass.append(np.concatenate(ms, 1)), peak.append(np.concatenate(ks, 1))
    return (np.concatenate(pos), np.concatenate(mass)) + ((np.concatenate(peak),) if peaks else ())


def situations(truth, live, vis, agent):
    """P37's breakdown of each obstacle at each frame (..., O): near the agent, near another obstacle, partly under a
    bar, or in the open."""
    to_agent = np.linalg.norm(truth-agent[..., None, :], axis=-1)
    others = np.linalg.norm(truth[..., :, None, :]-truth[..., None, :, :], axis=-1)
    o = truth.shape[-2]
    others = np.where(np.eye(o, dtype=bool) | ~live[:, None, None, :], np.inf, others).min(-1)
    parts = dict(near_agent=to_agent < NEAR_PX, near_obstacle=(others < NEAR_PX) & (to_agent >= NEAR_PX),
                 under_bar=(vis < .99) & (others >= NEAR_PX) & (to_agent >= NEAR_PX))
    parts['open'] = ~(parts['near_agent'] | parts['near_obstacle'] | parts['under_bar'])
    return parts


def first_person_ruler(labels, e, t):
    """P97c: the first-person ruler (W, L, O): a sixth of each obstacle's width in the image, at least FOUND_PX, as
    1 px is to the top-down disc of 6 px. None for data without first-person labels."""
    if 'depth' not in labels:
        return None
    from go2nav.sim import first_person as fp
    from go2nav.sim.balls import RADIUS
    width = 2*RADIUS*fp.F/np.maximum(labels['depth'][e[:, None], t], RADIUS)
    return np.maximum(FOUND_PX, width/6)


def measure(detections, in_use, chains, truth, live, vis, agent, agent_found=None, ruler=FOUND_PX):
    """Windows' detections (W, L, S, 2) with `in_use` (W, L, S), chains (W, L, S, 2) (the detections themselves for
    slots), truth (W, L, O, 2), live (W, O), vis (W, L, O), agent (W, L, 2). `agent_found` (W, L) bool when the agent
    is found otherwise (by its colour): it is then counted as one object besides the detections. `ruler` (P97c): px,
    or (W, L, O) px for each obstacle at each frame (the agent's ruler stays FOUND_PX)."""
    ruler = np.broadcast_to(np.asarray(ruler, float), truth.shape[:3])
    w = np.arange(len(truth))[:, None]
    d = np.linalg.norm(truth[:, :, :, None]-detections[:, :, None], axis=-1)                 # (W, L, O, S)
    d = np.where(in_use[:, :, None] & np.isfinite(d), d, np.inf)
    best = d.min(-1)
    counted = live[:, None] & (vis > VISIBLE)
    found = counted & (best < ruler)
    h, last = HISTORY, HISTORY+AFTER
    slot, at = d[:, h].argmin(-1), found[:, h]                                                   # (W, O)

    def near(j):
        return np.nan_to_num(np.linalg.norm(chains[w, j, slot]-truth[:, j], axis=-1), nan=np.inf) < ruler[:, j]

    kept = at.copy()
    for j in range(h):
        kept &= near(j) | ~(vis[:, j] > VISIBLE)
    asked = at & (vis[:, last] > VISIBLE)
    held = asked & near(last)
    if agent_found is None:
        da = np.linalg.norm(agent[:, :, None]-detections, axis=-1)
        agent_found = np.where(in_use & np.isfinite(da), da, np.inf).min(-1) < FOUND_PX
        used = in_use.sum(-1)
        on_obstacles = used-agent_found                       # the slots in use less one on the agent, if any
    else:
        used = in_use.sum(-1)+1
        on_obstacles = in_use.sum(-1)                         # the trackers' detections are obstacles only
    clear = (~live[:, None] | (vis > VISIBLE)).all(-1)                                         # (W, L)
    gap = (used-(1+live.sum(-1))[:, None])[clear]
    gap_obstacles = (on_obstacles-live.sum(-1)[:, None])[clear]     # 19 November: obstacles only (the Go2 sees no agent)
    parts = situations(truth, live, vis, agent)
    breakdown = {name: dict(share=float((m & counted).sum()/counted.sum()), found=float(found[m & counted].mean()),
                            error_px=float(best[m & found].mean()) if (m & found).any() else None)
                 for name, m in parts.items()}
    return dict(found=float(found.sum()/counted.sum()), error_px=float(best[found].mean()),
                median_px=float(np.median(best[found])), identity=float(kept.sum()/max(1, at.sum())),
                held_8=float(held.sum()/max(1, asked.sum())), agent_found=float(agent_found.mean()),
                count_right=float((gap == 0).mean()), count_too_few=float((gap < 0).mean()),
                count_too_many=float((gap > 0).mean()), in_use_a_frame=float(used.mean()),
                obstacle_count_right=float((gap_obstacles == 0).mean()),
                obstacle_count_too_few=float((gap_obstacles < 0).mean()),
                obstacle_count_too_many=float((gap_obstacles > 0).mean()),
                objects_a_frame=float(1+live.sum(-1).mean()), counted=int(counted.sum()), windows=len(truth),
                breakdown=breakdown)


def truth_of(labels, e, t):
    return (labels['obstacle'][e[:, None], t], labels['active'][e], labels['visible'][e[:, None], t],
            labels['agent'][e[:, None], t])


def score(root, slots_path, others=(), name=None, registered=False, zero_actions=False, policy='interactive'):
    from go2nav.training.object_slots import load
    device = torch.device('cuda')
    torch.cuda.set_per_process_memory_fraction(.3)
    run = Path(slots_path).parent
    name = name or Path(root).name
    frames, labels, _ = data.load(root, policy, 'val', 't2', mmap=False)
    actions = labels['actions'].astype(np.float32)
    if zero_actions:                                 # P97: the first-person commands (3) do not fit a top-down Carry (2)
        actions = np.zeros((*actions.shape[:-1], 2), np.float32)
    e, t0 = moments(*frames.shape[:2])
    t = window_frames(t0)
    truth = truth_of(labels, e, t)
    model = load(slots_path, device)
    if registered:                                   # P55: frames registered to the view's motion from the actions
        from go2nav.models.registration import Registered
        model = Registered(model)
    out = dict(data=str(root), slots=str(slots_path), windows=len(e), registered=registered, zero_actions=zero_actions)
    pos, mass, peak = slot_windows(model, frames, actions, e, t0, device, peaks=True)
    out['slots'] = measure(pos, mass >= IN_USE_PX, pos, *truth)
    out['slots']['mass_in_use_px'] = float(mass[mass >= IN_USE_PX].mean()) if (mass >= IN_USE_PX).any() else None
    ep_pos, ep_mass, ep_peak = slot_episodes(model, frames, actions, device, peaks=True)
    np.savez(run/f'tracks_{name}.npz', xy=np.where((ep_mass >= IN_USE_PX)[..., None], ep_pos, np.nan).astype(np.float32),
             mass=ep_mass.astype(np.float32))
    p, m = ep_pos[e[:, None], t], ep_mass[e[:, None], t]
    out['slots_whole_episodes'] = measure(p, m >= IN_USE_PX, p, *truth)
    ruler = first_person_ruler(labels, e, t)
    if ruler is not None:                            # P97c: the first-person ruler beside the 1 px one
        out['slots_fp_ruler'] = measure(pos, mass >= IN_USE_PX, pos, *truth, ruler=ruler)
        out['slots_whole_episodes_fp_ruler'] = measure(p, m >= IN_USE_PX, p, *truth, ruler=ruler)
        k = ep_peak[e[:, None], t]                   # P97d: in use by ownership, a mask holding a pixel at OWNED or more
        out['slots_whole_episodes_fp_owned'] = measure(p, k >= OWNED, p, *truth, ruler=ruler)
    for other in others:
        tracks = ht.load(root, 'val', other)
        raw = tracks['xy'][e[:, None], t]
        chains = ht.chain(tracks['xy'], tracks['ahead'], tracks['back'], e, t0, before=HISTORY, after=AFTER)[0]
        by_colour = np.linalg.norm(tracks['agent'][e[:, None], t]-truth[3], axis=-1) < FOUND_PX
        out[other] = measure(raw, np.isfinite(raw[..., 0]), chains, *truth, agent_found=by_colour)
    (run/f'bench_{name}.json').write_text(json.dumps(out, indent=1))
    keys = ('found', 'error_px', 'identity', 'held_8', 'agent_found', 'count_right', 'count_too_few', 'count_too_many')
    print(name, *keys, sep='\t')
    for k, v in out.items():
        if isinstance(v, dict):
            print(k, *(f'{v[q]:.4f}' for q in keys), sep='\t')
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)
    s = sub.add_parser('score')
    s.add_argument('--data', required=True)
    s.add_argument('--slots', required=True)
    s.add_argument('--others', nargs='*', default=[])
    s.add_argument('--name', default=None)
    s.add_argument('--register', action='store_true', help='P55: register the frames to the view motion from the actions')
    s.add_argument('--zero-actions', action='store_true', help="P97: the Carry gets zero actions (first-person commands)")
    s.add_argument('--policy', default='interactive', help="the data's policy folder (P97b: 'still')")
    args = parser.parse_args()
    score(args.data, args.slots, tuple(args.others), args.name, args.register, args.zero_actions, args.policy)


if __name__ == '__main__':
    main()

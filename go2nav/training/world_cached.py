"""The world model on cached slots (20 November): the frozen slot model carried through a dataset once, then the world
model trained and scored on its saved states. The same computation as `training.object_slots` with `frozen_slots`
and `carried` and the raw-state world model, without re-running the slot model at every step.

    python -m go2nav.training.world_cached cache --slots RUN/slots.pt --data ROOT --split train|val --out CACHE.npz
    python -m go2nav.training.world_cached train --cache CACHE.npz --out RUN [--set key=value ...]
    python -m go2nav.training.world_cached score --cache VAL_CACHE.npz --data ROOT --world RUN/world.pt

`cache`: the slots carried through whole episodes from frame 0 (the bench's `slot_episodes`), saved as vectors
(E, T, K, D) float16, positions (E, T, K, 2) and masses (E, T, K), with the episodes' actions.
`train`: windows of history + rollout frames drawn anywhere in the carried episodes (the carried trainer draws them at
a sweep's fixed starts), the raw-state world loss (`models.slot_world.raw_world_losses`), Adam, P42's schedule and
clipping, the same world weight.
`branches` (P68): the toy's paired branches (the same moment replayed under 4 tapes, 16 steps each) drawn from their
labels, the slots carried frame by frame through the episode to each moment, then from that state through each tape;
saved as the history (3 frames to the moment) and each tape's 16 frames. `train --set branches=FILE` adds P68's
counterfactual term: two tapes from the same history, | (rolled_a - rolled_b) - (observed_a - observed_b) |.
`score`: from the cache, at P33's moments, the forecast position read directly 1, 4 and 8 steps on, with the true actions
and with them zeroed, against hold still and constant velocity, split by straight, bouncing and agent-within-reach
windows; no fitted probe.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from go2nav.data import reactive_balls as data
from go2nav.eval import slot_bench as sb
from go2nav.eval.slot_forecasts import carried
from go2nav.models.slot_world import (SlotWorldConfig, SlotWorldModel, mixture_world_losses, predict_state,
                                     raw_world_losses, rollout_state, self_flag_of, slot_state)
from go2nav.training.balls import schedule
from go2nav.training.run_log import RunLog, fixed_windows, snapshot, val_path

SELF_PX = 3.               # P63: a slot within this of the robot's own known position is the robot's

DEFAULTS = dict(steps=8000, batch=16, lr=3e-4, warmup=1000, clip=1., world_weight=.0102, rollout=8, seed=0, data=None,
                branches=None, branch_weight=1., branch_self=True, branch_loss='l1', head_squared=False,
                init=None, train_only=None, branch_tapes='pair', branch_batch=None,
                inputs='positions', targets='positions', equal_slots=False, scene=None,
                log_every=250, val_every=500, val_windows=256, snapshot_every=2500, checkpoint_every=1000,
                branch_world_weight=0., input_noise=0., loss_slots=None,
                world=dict(slot_identity=True, raw_slots=True, loss='l1', relative=True), memory_fraction=.3)


ROBOT_SCALE = 16.          # P61: px; the slot's position relative to the robot is read in these units (reach: 12 px)


def ground_frame(positions, between):
    """P61: view positions (B, T, K, 2) and the actions between frames (B, T - 1, 2) to positions in the window's ground
    frame (the first frame's view, static things fixed) and the robot's path in it (B, T, 2): the view moves by minus
    the robot's step, so each frame's view is the first's moved by the summed actions."""
    offset = torch.cat((torch.zeros_like(between[:, :1]), between.cumsum(1)), 1)               # (B, T, 2)
    return positions+offset[:, :, None], positions.new_tensor(32.)+offset


def ground_rollout(world, states, robot, actions, steps):
    """P61: `rollout_state` in the ground frame. History states (B, N, K, D + 2) (positions over the frame size),
    the robot's path over the history and the rollout (B, N + steps, 2) px, and N - 1 + steps actions."""
    n, size = world.config.history, world.config.size
    sequence, predicted = states, []
    for k in range(steps):
        window = sequence[:, -n:]
        extra = (window[..., -2:]*size-robot[:, k:k+n, None])/ROBOT_SCALE
        nxt = predict_state(world, window, actions[:, k:k+n], extra)[:, -1:]
        predicted.append(nxt)
        sequence = torch.cat((sequence, nxt), 1)
    return torch.cat(predicted, 1)


def ground_losses(world, slots, positions, mass, actions, rollout_steps):
    """P61: `raw_world_losses` in the window's ground frame, with each slot's position relative to the robot as input."""
    n, d, size = world.config.history, world.config.slot_dim, world.config.size
    ground, robot = ground_frame(positions, actions)
    s = slot_state(world, slots, ground)
    target, w = s.detach(), mass.detach()
    spread_v, spread_p = target[..., :d].var()+1e-8, target[..., d:].var()+1e-8

    def error(a, b, m):
        e = (a[..., :d]-b[..., :d]).abs().mean(-1)/spread_v.sqrt()+(a[..., d:]-b[..., d:]).abs().mean(-1)/spread_p.sqrt()
        return (e*m).sum()/(m.sum()+1e-8)

    extra = (ground[:, :n]-robot[:, :n, None])/ROBOT_SCALE
    pred = predict_state(world, s[:, :n], actions[:, :n], extra)
    rolled = ground_rollout(world, s[:, :n], robot, actions, rollout_steps)
    terms = dict(pred=error(pred, target[:, 1:n+1], w[:, 1:n+1]),
                 rollout=error(rolled, target[:, n:n+rollout_steps], w[:, n:n+rollout_steps]))
    terms['world'] = terms['pred']+terms['rollout']
    return terms


def cache(slots_path, root, split, out, policy='interactive', register=False):
    from go2nav.training.object_slots import load
    device = torch.device('cuda')
    torch.cuda.set_per_process_memory_fraction(.3)
    model = load(slots_path, device)
    if register:
        from go2nav.models.registration import Registered
        model = Registered(model)
    frames, labels, _ = data.load(root, policy, split, 't2', mmap=True)
    actions = labels['actions'].astype(np.float32)
    parts = [carried(model, np.ascontiguousarray(frames[i:i+200]), actions[i:i+200], device) for i in range(0, len(frames), 200)]
    v, p, m = (torch.cat([x[j] for x in parts]).numpy() for j in range(3))
    np.savez(out, vectors=v.astype(np.float16), positions=p.astype(np.float32), masses=m.astype(np.float16),
             actions=actions, slots=str(slots_path), data=str(root), split=split, policy=policy)
    print(f'cached {len(v)} episodes of {v.shape[1]} frames from {slots_path} to {out}', flush=True)


FEATURE_CHUNK = 10         # P98c: the feature slots carried in chunks of 10 frames, as `eval.feature_slot_bench` carries them


@torch.no_grad()
def feature_slot_states(model, features, device, size=64):
    """P98c: an episode's frozen features (T, N, F) through a `models.slots` model, slots carried from frame to frame in
    chunks: vectors (T, K, D), positions (T, K, 2) as the decoder mask's centroid in `size`-px view units (x, y; the
    patches row-major on a square grid, each patch's centre), masses (T, K) as the mask's sum in `size`-px pixels, and
    each patch's slot (T, N)."""
    n = features.shape[1]
    grid = int(round(n**.5))
    cell = size/grid
    centre = (torch.arange(grid, device=device, dtype=torch.float32)+.5)*cell
    xy = torch.stack((centre.repeat(grid), centre.repeat_interleave(grid)), -1)                   # (N, 2): x, y
    slots, parts = None, ([], [], [], [])
    for s in range(0, len(features), FEATURE_CHUNK):
        x = torch.as_tensor(np.array(features[s:s+FEATURE_CHUNK]), device=device).float()[None]
        z, _ = model(x, slots=slots, generator=torch.Generator(device=device).manual_seed(0))
        _, _, masks = model.decode(z)
        m = masks[0].float()                                                                     # (chunk, K, N)
        mass = m.sum(-1)
        parts[0].append(z[0].float().cpu())
        parts[1].append((m@xy/mass.clamp(min=1e-6)[..., None]).cpu())
        parts[2].append((mass*cell**2).cpu())
        parts[3].append(m.argmax(1).to(torch.int8).cpu())
        slots = z[:, -1]
    return tuple(torch.cat(p).numpy() for p in parts)


def cache_features(slots_path, features, split, out, corpus=None):
    """P98c: `cache` for slots on frozen features (`training.slots`'s model on `data.first_person_features`' layout):
    vectors (E, T, K, D) float16, positions (E, T, K, 2), masses (E, T, K), each patch's slot (E, T, N) int8, and the
    corpus episodes' commands (E, T - 1, A). The feature episode `epNNNN` of role `lewm_train` or `lewm_val` is the
    corpus's episode NNNN of split train or val."""
    from go2nav.eval.feature_slot_bench import load_any
    device = torch.device('cuda')
    torch.cuda.set_per_process_memory_fraction(.3)
    model = load_any(slots_path, device)
    root = Path(features)
    index = json.loads((root/'index.json').read_text())
    corpus = corpus or index['corpus']
    units = index['units'][f'lewm_{split}']
    episodes = [int(u[2:]) for u in units]
    policy = index.get('policy', 'interactive')
    _, labels, _ = data.load(corpus, policy, split, 't2', mmap=True)
    parts = [feature_slot_states(model, np.load(root/('lewm_'+split)/f'{u}.npy', mmap_mode='r'), device) for u in units]
    v, p, m, assign = (np.stack([x[j] for x in parts]) for j in range(4))
    np.savez(out, vectors=v.astype(np.float16), positions=p.astype(np.float32), masses=m.astype(np.float16),
             assign=assign, actions=labels['actions'][episodes].astype(np.float32), episodes=np.array(episodes),
             slots=str(slots_path), data=str(corpus), features=str(features), split=split, policy=policy)
    print(f'cached {len(v)} episodes of {v.shape[1]} frames from {slots_path} to {out}', flush=True)


def mask_states(m, size=64):
    """P98c2: decoder masks (..., K, N) on a square row-major grid to positions (..., K, 2), the mask's centroid in
    `size`-px view units (x, y), and masses (..., K), its sum in `size`-px pixels (as `feature_slot_states`)."""
    grid = int(round(m.shape[-1]**.5))
    cell = size/grid
    centre = (torch.arange(grid, device=m.device, dtype=torch.float32)+.5)*cell
    xy = torch.stack((centre.repeat(grid), centre.repeat_interleave(grid)), -1)
    mass = m.sum(-1)
    return m@xy/mass.clamp(min=1e-6)[..., None], mass*cell**2


def branch_labels(lab, br, e, m, device, alone=False):
    """P98c2: one moment's tape labels in the corpus's own form (64 px, its supersampling): each obstacle's visible
    centroid (A, B, S, O, 2), nan where none shows, and visible share (A, B, S, O), with the robot on tape a's path
    and the obstacles on tape b's (a = b: the tape as it happened; a != b: tape b's obstacles seen from tape a's poses,
    which parts the obstacles' response from the view's shift)."""
    from go2nav.sim import first_person as fp
    ag, hd, ob = br['agent'][e, m], br['heading'][e, m][:, 1:], br['obstacle'][e, m]            # (A, S, ...)
    tapes, steps, k = ob.shape[:3]
    a, b = np.meshgrid(np.arange(tapes), np.arange(tapes), indexing='ij')
    n = tapes*tapes*steps
    rep = lambda x: np.repeat(x[None], n, 0)
    _, got = fp.render(ag[a].reshape(n, 2), hd[a].reshape(n), ob[b].reshape(n, k, 2), rep(lab['active'][e]),
                       rep(lab['bars'][e]), rep(lab['specks'][e]), device, labels=True)
    shown = got['area'] > 1e-3
    vis = np.where(got['alone'] > 0, np.clip(got['area']/np.maximum(got['alone'], 1e-9), 0, 1), 0.)*shown
    centroid = np.where(shown[..., None], got['centroid'], np.nan)
    return centroid.reshape(tapes, tapes, steps, k, 2), vis.reshape(tapes, tapes, steps, k)


@torch.no_grad()
def cache_feature_branches(slots_path, features, split, out, history=12, labels=True, limit=None):
    """P98c2: the first-person corpus's paired branches (4 tapes of 16 commands from each moment) for slots on frozen
    features. Each episode's slots are carried to every moment as `feature_slot_states` carries them; each tape's frames
    are rendered at the encoder's size, encoded, and the slots carried on from the moment's state through them in
    chunks. Saved as `cache_branches` saves them (hist_* (E, M, H, K, ...) with frame 0 standing in before the
    episode's start, hist_actions (E, M, H - 1, 3), branch_* (E, M, 4, 16, K, ...), branch_actions the tapes' 3-D
    commands), plus, with `labels` (for scoring only), `branch_labels`' label_centroid (E, M, 4, 4, 16, O, 2) and
    label_visible, and t0."""
    from go2nav.data.first_person_features import IMAGE, encode, load_encoder
    from go2nav.eval.feature_slot_bench import load_any
    from go2nav.sim import first_person as fp
    device = torch.device('cuda')
    torch.cuda.set_per_process_memory_fraction(.3)
    model, encoder = load_any(slots_path, device), load_encoder(device)
    root = Path(features)
    index = json.loads((root/'index.json').read_text())
    units = index['units'][f'lewm_{split}'][:limit]
    episodes = np.array([int(u[2:]) for u in units])
    policy = index.get('policy', 'interactive')
    _, lab, br = data.load(index['corpus'], policy, split, 't2', mmap=True)
    t0 = br['t0'][episodes].astype(int)
    n_e, n_m = t0.shape
    tapes, steps = br['commands'].shape[2:4]
    out_h, out_b, out_l = {}, {}, {}
    for i, (ep, unit) in enumerate(zip(episodes, units)):
        v, p, m, _ = feature_slot_states(model, np.load(root/('lewm_'+split)/f'{unit}.npy', mmap_mode='r'), device)
        if not out_h:
            k, d = v.shape[1:]
            out_h = dict(vectors=np.zeros((n_e, n_m, history, k, d), np.float16),
                         positions=np.zeros((n_e, n_m, history, k, 2), np.float32),
                         masses=np.zeros((n_e, n_m, history, k), np.float16))
            out_b = dict(vectors=np.zeros((n_e, n_m, tapes, steps, k, d), np.float16),
                         positions=np.zeros((n_e, n_m, tapes, steps, k, 2), np.float32),
                         masses=np.zeros((n_e, n_m, tapes, steps, k), np.float16))
            o = br['obstacle'].shape[-2]
            out_l = dict(centroid=np.zeros((n_e, n_m, tapes, tapes, steps, o, 2), np.float32),
                         visible=np.zeros((n_e, n_m, tapes, tapes, steps, o), np.float16))
        idx = np.clip(t0[i, :, None]-history+1+np.arange(history), 0, None)                       # (M, H)
        out_h['vectors'][i], out_h['positions'][i], out_h['masses'][i] = v[idx], p[idx], m[idx]
        flat = lambda x: x.reshape(n_m*tapes*steps, *x.shape[3:])
        rep = lambda x: np.repeat(x[None], n_m*tapes*steps, 0)
        ag, hd, ob = flat(br['agent'][ep]), flat(br['heading'][ep][:, :, 1:]), flat(br['obstacle'][ep])
        act, bars, specks = rep(lab['active'][ep]), rep(lab['bars'][ep]), rep(lab['specks'][ep])
        tokens = np.concatenate([encode(encoder, fp.render(ag[j:j+96], hd[j:j+96], ob[j:j+96], act[j:j+96],
                                                           bars[j:j+96], specks[j:j+96], device, image=IMAGE,
                                                           supersample=(2, 2)), device)
                                 for j in range(0, len(ag), 96)])
        x = torch.from_numpy(tokens).to(device).float().reshape(n_m*tapes, steps, *tokens.shape[1:])
        slots = torch.from_numpy(v[t0[i]]).to(device).repeat_interleave(tapes, 0)                  # (M * A, K, D)
        parts = ([], [], [])
        for s in range(0, steps, FEATURE_CHUNK):
            z, _ = model(x[:, s:s+FEATURE_CHUNK], slots=slots)
            pos, mass = mask_states(model.decode(z)[2].float())
            for part, y in zip(parts, (z, pos, mass)):
                part.append(y.float().cpu())
            slots = z[:, -1]
        for key, part in zip(('vectors', 'positions', 'masses'), parts):
            out_b[key][i] = torch.cat(part, 1).reshape(n_m, tapes, steps, *part[0].shape[2:]).numpy()
        if labels:
            for mm in range(n_m):
                out_l['centroid'][i, mm], out_l['visible'][i, mm] = branch_labels(lab, br, ep, mm, device)
        if (i+1) % 50 == 0:
            print(f'branches: {i+1} of {n_e} episodes', flush=True)
    a_idx = t0[:, :, None]-history+1+np.arange(history-1)                 # the command from frame a_idx to a_idx + 1
    acts = lab['actions'][episodes].astype(np.float32)
    hist_actions = np.where((a_idx >= 0)[..., None], acts[np.arange(n_e)[:, None, None], np.clip(a_idx, 0, None)], 0.)
    extra = {f'label_{k}': x for k, x in out_l.items()} if labels else {}
    np.savez(out, **{f'hist_{k}': x for k, x in out_h.items()}, **{f'branch_{k}': x for k, x in out_b.items()},
             hist_actions=hist_actions.astype(np.float32), branch_actions=br['commands'][episodes].astype(np.float32),
             t0=t0, episodes=episodes, **extra, slots=str(slots_path), data=index['corpus'], features=str(features),
             split=split, policy=policy)
    print(f'cached the branches of {n_e} episodes to {out}', flush=True)


@torch.no_grad()
def cache_branches(slots_path, root, split, out, policy='interactive', batch=25, memory=.08, history=3):
    """P68: the paired branches' slots. History (E, M, 3, K, ...) up to each moment t0 from a frame-by-frame carry
    (as the planner's tracker runs), and each tape's 16 frames (E, M, 4, 16, K, ...) carried on from the state at t0."""
    from go2nav.sim import reactive_balls as world
    from go2nav.training.balls import to_pixels
    from go2nav.training.object_slots import load
    device = torch.device('cuda')
    torch.cuda.set_per_process_memory_fraction(memory)          # the R9700 may be shared: small batches, a small cap
    model = load(slots_path, device)
    frames, labels, br = data.load(root, policy, split, 't2', mmap=True)
    actions, t0 = labels['actions'].astype(np.float32), br['t0'].astype(int)
    e_all, m_all = t0.shape
    tapes, steps = br['actions'].shape[2:4]
    g = torch.Generator(device=device).manual_seed(sb.SEED+1)
    out_h, out_b = None, None
    for i in range(0, e_all, batch):
        n = min(batch, e_all-i)
        state, hist, saved = None, {}, {}
        for t in range(t0[i:i+n].max()+1):
            px = to_pixels(torch.from_numpy(np.ascontiguousarray(frames[i:i+n, t:t+1])).to(device))
            a = torch.zeros(n, 0, 2, device=device) if state is None else torch.from_numpy(actions[i:i+n, t-1:t]).to(device)
            slots, pos, att, _ = model(px, a, g, state)
            mass = model.masks(slots, pos, att)[:, :, 1:].sum(-1)
            state = (slots[:, -1], pos[:, -1], getattr(model, 'last_scales', None))
            hist[t] = (slots[:, -1].half().cpu(), pos[:, -1].cpu(), mass[:, -1].half().cpu())
            saved[t] = state
            for old in [k for k in saved if k < t-0 and k not in set(t0[i:i+n].ravel())]:
                del saved[old]
            for old in [k for k in hist if k < t-history and not ((t0[i:i+n] >= k) & (t0[i:i+n] <= k+history-1)).any()]:
                del hist[old]
        if out_h is None:
            k_, d_ = hist[t0[i, 0]][0].shape[1:]
            out_h = dict(vectors=np.zeros((e_all, m_all, history, k_, d_), np.float16),
                         positions=np.zeros((e_all, m_all, history, k_, 2), np.float32),
                         masses=np.zeros((e_all, m_all, history, k_), np.float16))
            out_b = dict(vectors=np.zeros((e_all, m_all, tapes, steps, k_, d_), np.float16),
                         positions=np.zeros((e_all, m_all, tapes, steps, k_, 2), np.float32),
                         masses=np.zeros((e_all, m_all, tapes, steps, k_), np.float16))
        for m in range(m_all):
            for j in range(history):                             # frames t0 - history + 1 .. t0; before frame 0, frame 0
                rows = [hist[max(0, t0[i+e, m]-history+1+j)] for e in range(n)]
                for key, x in zip(('vectors', 'positions', 'masses'), range(3)):
                    out_h[key][i:i+n, m, j] = torch.stack([r[x][e] for e, r in enumerate(rows)]).float().numpy()
            start = [saved[t0[i+e, m]] for e in range(n)]
            st = tuple(None if start[0][x] is None else torch.stack([s_[x][e] for e, s_ in enumerate(start)]) for x in range(3))
            for b in range(tapes):
                ag = br['agent'][i:i+n, m, b].reshape(n*steps, 2)
                ob = br['obstacle'][i:i+n, m, b].reshape(n*steps, -1, 2)
                img = world.render(ag, ob, active=np.repeat(labels['active'][i:i+n], steps, 0),
                                   occluders=np.repeat(labels['bars'][i:i+n], steps, 0), colour=world.SAME)
                px = to_pixels(torch.from_numpy(img.reshape(n, steps, *img.shape[1:])).to(device))
                a = torch.from_numpy(br['actions'][i:i+n, m, b].astype(np.float32)).to(device)
                slots, pos, att, _ = model(px, a, g, st)
                mass = model.masks(slots, pos, att)[:, :, 1:].sum(-1)
                out_b['vectors'][i:i+n, m, b] = slots.half().cpu().numpy()
                out_b['positions'][i:i+n, m, b] = pos.cpu().numpy()
                out_b['masses'][i:i+n, m, b] = mass.half().cpu().numpy()
        print(f'branches: {i+n} of {e_all} episodes', flush=True)
    idx = t0[:, :, None]-history+1+np.arange(history-1)                  # the action from frame idx to idx + 1
    hist_actions = np.where((idx >= 0)[..., None], actions[np.arange(e_all)[:, None, None], np.clip(idx, 0, None)], 0.)
    np.savez(out, **{f'hist_{k}': v for k, v in out_h.items()}, **{f'branch_{k}': v for k, v in out_b.items()},
             hist_actions=hist_actions.astype(np.float32), branch_actions=br['actions'].astype(np.float32),
             t0=t0, slots=str(slots_path), data=str(root), split=split, policy=policy)
    print(f'cached the branches of {e_all} episodes to {out}', flush=True)


def branch_robot(b, agent, not_self, flag):
    """The slots on the robot at each branch moment, from the history's last frame (the moment t0) against the robot's
    known position there (E, M, 2). `not_self` (P68b): every slot on the robot (empty ones park there) left out of the
    term; `flag` (P68c): the robot's one slot, flagged in the world model's input. Until P83 this read frame 2, the
    moment only in a 3-frame cache: in P73's 12-frame cache it was 9 frames early and found the robot in 21% of moments."""
    at, mass = b['hist_positions'][:, :, -1].float(), b['hist_masses'][:, :, -1]
    if not_self:
        b['not_self'] = ((at-agent[:, :, None]).norm(dim=-1) >= SELF_PX).float()
    if flag:
        b['me'] = self_flag_of(at, mass, agent, SELF_PX)


def _branch_error(q, r, w, d, sized, kind='l1'):
    """Spread-normalised error on paired branch contrasts, separating `size_channel` (dv = d - 1) as `raw_world_losses`."""
    dv = d-1 if sized else d
    keep = w > 0
    if not keep.any():
        return q.sum()*0
    r_kept = r[keep]
    sv = r_kept[..., :dv].var()+1e-8 if dv else None
    ss = r_kept[..., dv:d].var()+1e-8 if sized else None
    sp = r_kept[..., d:].var()+1e-8
    if kind == 'squared':
        err = (((q[..., :dv]-r[..., :dv])**2).mean(-1)/sv if dv else 0.) \
            + ((q[..., d:]-r[..., d:])**2).mean(-1)/sp \
            + (((q[..., dv:d]-r[..., dv:d])**2).mean(-1)/ss if sized else 0.)
    else:
        err = ((q[..., :dv]-r[..., :dv]).abs().mean(-1)/sv.sqrt() if dv else 0.) \
            + (q[..., d:]-r[..., d:]).abs().mean(-1)/sp.sqrt() \
            + ((q[..., dv:d]-r[..., dv:d]).abs().mean(-1)/ss.sqrt() if sized else 0.)
    return (err*w).sum()/(w.sum()+1e-8)


def branch_losses(world, b, idx, tapes, rollout_steps, kind='l1'):
    """P68's counterfactual term: from one history, the rollouts under two tapes, their difference against the observed
    difference, L1 by the observed difference's own spread (vector, optional size, and position parts), weighted by the
    slot's mass in both branches."""
    d, sized = world.config.slot_dim, world.config.size_channel
    e, m = idx
    ta, tb = tapes
    f = lambda key, *ix: b[key][ix].float()
    hist = slot_state(world, f('hist_vectors', e, m), f('hist_positions', e, m))                    # (B, 3, K, D + 2)
    rolled, observed, weight = [], [], []
    flag = b['me'][e, m] if 'me' in b else None      # P68c: the slot on the robot's own known position
    for t in (ta, tb):
        acts = torch.cat((f('hist_actions', e, m), f('branch_actions', e, m, t)[:, :rollout_steps]), 1)
        rolled.append(rollout_state(world, hist, acts, rollout_steps, flag, detach=world.config.rollout_detach))   # P104
        observed.append(slot_state(world, f('branch_vectors', e, m, t)[:, :rollout_steps],
                                   f('branch_positions', e, m, t)[:, :rollout_steps]))
        weight.append(f('branch_masses', e, m, t)[:, :rollout_steps])
    q, r = rolled[0]-rolled[1], (observed[0]-observed[1]).detach()
    w = torch.minimum(*weight).detach()
    if 'not_self' in b:                              # P68b: obstacles only, so the term's spread is theirs
        w = w*b['not_self'][e, m][:, None]
        return _branch_error(q, r, w, d, sized, kind)
    if sized:
        dv = d-1
        sv = r[..., :dv].var()+1e-8 if dv else None
        ss = r[..., dv:d].var()+1e-8
        sp = r[..., d:].var()+1e-8
        err = ((q[..., :dv]-r[..., :dv]).abs().mean(-1)/sv.sqrt() if dv else 0.) \
            + (q[..., d:]-r[..., d:]).abs().mean(-1)/sp.sqrt() \
            + (q[..., dv:d]-r[..., dv:d]).abs().mean(-1)/ss.sqrt()
        return (err*w).sum()/(w.sum()+1e-8)
    sv, sp = r[..., :d].var()+1e-8, r[..., d:].var()+1e-8
    err = (q[..., :d]-r[..., :d]).abs().mean(-1)/sv.sqrt()+(q[..., d:]-r[..., d:]).abs().mean(-1)/sp.sqrt()
    return (err*w).sum()/(w.sum()+1e-8)


def branch_world_losses(world, b, batch, rollout_steps, generator, equal_slots, idx=None):
    """P110: `raw_world_losses` on windows from the paired branches: a moment's observed history (H frames), then the first
    `rollout_steps` steps of one of its tapes, which are chosen at the moment and do not follow the obstacles after it,
    so they are interventional data on the commands' effect."""
    dev = b['branch_actions'].device
    n_e, n_m, n_t = b['branch_actions'].shape[:3]
    if idx is None:
        e = torch.randint(0, n_e, (batch,), generator=generator, device=dev)
        m = torch.randint(0, n_m, (batch,), generator=generator, device=dev)
        t = torch.randint(0, n_t, (batch,), generator=generator, device=dev)
    else:                                            # given (moment's episode, moment, tape) indices: the device check
        e, m, t = idx
    f = lambda key, *ix: b[key][ix].float()
    hm = f('hist_masses', e, m)
    if equal_slots:                                  # as the episodes' masses (the branches' are set at load)
        hm = (hm >= world.config.held_px).float()
    v = torch.cat((f('hist_vectors', e, m), f('branch_vectors', e, m, t)[:, :rollout_steps]), 1)
    p = torch.cat((f('hist_positions', e, m), f('branch_positions', e, m, t)[:, :rollout_steps]), 1)
    w = torch.cat((hm, f('branch_masses', e, m, t)[:, :rollout_steps]), 1)
    a = torch.cat((f('hist_actions', e, m), f('branch_actions', e, m, t)[:, :rollout_steps]), 1)
    return raw_world_losses(world, v, p, w, a, rollout_steps)['world']


def branch_losses_all(world, b, idx, rollout_steps, kind='l1'):
    """P95: `branch_losses` over every tape of each moment at once: each tape's rollout minus the tapes' mean against the
    observed outcome minus its mean (the offline fits' contrast, STATUS "The step back after P94d"), by the observed
    contrast's own spread, weighted by the slot's least mass over the tapes; obstacles only with `not_self`."""
    d, sized = world.config.slot_dim, world.config.size_channel
    e, m = idx
    f = lambda key, *ix: b[key][ix].float()
    hist = slot_state(world, f('hist_vectors', e, m), f('hist_positions', e, m))                    # (B, N, K, D + 2)
    n, t = hist.shape[0], b['branch_actions'].shape[2]
    acts = torch.cat((f('hist_actions', e, m)[:, None].expand(-1, t, -1, -1), f('branch_actions', e, m)[:, :, :rollout_steps]), 2)
    flag = b['me'][e, m].repeat_interleave(t, 0) if 'me' in b else None
    rolled = rollout_state(world, hist.repeat_interleave(t, 0), acts.flatten(0, 1), rollout_steps, flag,
                           detach=world.config.rollout_detach).unflatten(0, (n, t))
    observed = slot_state(world, f('branch_vectors', e, m)[:, :, :rollout_steps], f('branch_positions', e, m)[:, :, :rollout_steps])
    q, r = rolled-rolled.mean(1, keepdim=True), (observed-observed.mean(1, keepdim=True)).detach()
    w = f('branch_masses', e, m)[:, :, :rollout_steps].min(1).values.detach()[:, None].expand(-1, t, -1, -1)  # (B, T, S, K)
    if 'not_self' in b:
        w = w*b['not_self'][e, m][:, None, None]
    return _branch_error(q, r, w, d, sized, kind)


NEW_HEAD_FIELDS = {'horizon_response', 'horizon_hidden', 'horizon_history'}


def init_from(world, start):
    """P95: load a trained world model's weights into `world`, whose configuration must be the same. P96: or the same
    but for fields that only add a head (`NEW_HEAD_FIELDS`); that head's parameters then keep their fresh start, and
    nothing else may be missing or left over."""
    old, new = SlotWorldConfig(**start['config']).to_dict(), world.config.to_dict()
    differ = {k for k in new if old.get(k) != new[k]}
    assert differ <= NEW_HEAD_FIELDS, f'init: a different configuration ({sorted(differ)})'
    missing, unexpected = world.load_state_dict(start['model'], strict=not differ)
    assert not unexpected and all(k.startswith('horizon_') for k in missing), f'init: {missing} {unexpected}'
    return sorted(missing)


def train_only(world, names):
    """P95: only the top-level modules named (comma-separated, e.g. 'response' or 'horizon_gates,horizon_out') train."""
    keep = set(names.split(','))
    unknown = keep-{name for name, _ in world.named_children()}
    assert not unknown, f'train_only: no module {sorted(unknown)}'
    for name, q in world.named_parameters():
        q.requires_grad_(name.split('.')[0] in keep)


def load_cache(path, device, positions='positions'):
    c = np.load(path)
    return (torch.from_numpy(c['vectors'].astype(np.float32)).to(device), torch.from_numpy(c[positions]).to(device),
            torch.from_numpy(c['masses'].astype(np.float32)).to(device), torch.from_numpy(c['actions']).to(device))


def split_losses(world, slots, inputs, targets, mass, actions, rollout_steps):
    """The 2 x 2 diagnosis (after P61): `raw_world_losses` with the inputs' positions and the targets' apart."""
    n, d = world.config.history, world.config.slot_dim
    s, target, w = slot_state(world, slots, inputs), slot_state(world, slots, targets).detach(), mass.detach()
    spread_v, spread_p = target[..., :d].var()+1e-8, target[..., d:].var()+1e-8

    def error(a, b, m):
        e = (a[..., :d]-b[..., :d]).abs().mean(-1)/spread_v.sqrt()+(a[..., d:]-b[..., d:]).abs().mean(-1)/spread_p.sqrt()
        return (e*m).sum()/(m.sum()+1e-8)

    from go2nav.models.slot_world import predict_state as predict
    pred = predict(world, s[:, :n], actions[:, :n])
    rolled = rollout_state(world, s[:, :n], actions, rollout_steps)
    terms = dict(pred=error(pred, target[:, 1:n+1], w[:, 1:n+1]),
                 rollout=error(rolled, target[:, n:n+rollout_steps], w[:, n:n+rollout_steps]))
    terms['world'] = terms['pred']+terms['rollout']
    return terms


def train(cache_path, out, overrides=None):
    cfg = DEFAULTS | (overrides or {})
    device = torch.device('cuda')
    torch.cuda.set_per_process_memory_fraction(cfg['memory_fraction'])
    torch.manual_seed(2026112058+cfg['seed'])
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    v, p, m, a = load_cache(cache_path, device, cfg['inputs'])
    pt = load_cache(cache_path, device, cfg['targets'])[1] if cfg['targets'] != cfg['inputs'] else p
    episodes, length = v.shape[:2]
    sc, joint = None, {}
    if cfg['scene']:                                 # P102: the scene stream's features (P100's cache), the same episodes
        z = np.load(cfg['scene'])
        assert np.array_equal(z['episodes'], np.load(cache_path)['episodes']), 'the scene cache has other episodes'
        sc = torch.from_numpy(z['features']).to(device)                                     # (E, T, S, F), half
        joint = dict(scene_tokens=sc.shape[2], scene_dim=sc.shape[3])
    config = SlotWorldConfig(**(dict(slot_dim=v.shape[-1], slots=v.shape[2], action_dim=a.shape[-1]) | joint | cfg['world']))
    me = None
    if config.self_flag:                             # P63: the robot's own position (proprioception) marks its slot
        _, lab, _ = data.load(cfg['data'], str(np.load(cache_path)['policy']), 'train', 't2', mmap=True)
        agent = torch.from_numpy(lab['agent'].astype(np.float32)).to(device)
        me = self_flag_of(p, m, agent, SELF_PX)                                             # (E, T, K)
    if cfg['equal_slots']:                           # P98c1b: every slot in use weighs alike in the loss, not by its mass
        m = (m >= config.held_px).float()
    if cfg['loss_slots']:                            # P112 (a diagnosis with labels): only these slot-frames weigh
        m = m*torch.from_numpy(np.load(cfg['loss_slots'])).to(device).float()
    world = SlotWorldModel(config).to(device)
    if cfg['init']:                                  # P95: start from a trained world model (P96: plus a new head)
        init_from(world, torch.load(cfg['init'], map_location='cpu', weights_only=False))
    if cfg['train_only']:                            # P95: only these modules train ('response': the head; P96: a list)
        train_only(world, cfg['train_only'])
    params = [q for q in world.parameters() if q.requires_grad]
    optimiser = torch.optim.Adam(params, lr=cfg['lr'])
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimiser, schedule(cfg['warmup'], cfg['steps']))
    window = config.history+max(cfg['rollout'], 1)    # P103: rollout 0 trains teacher-forced only
    g = torch.Generator(device=device).manual_seed(cfg['seed'])
    (out/'config.json').write_text(json.dumps(cfg | dict(cache=str(cache_path)), indent=1))
    b = None
    if cfg['branches']:                              # P68: the paired branches, on the device
        z = np.load(cfg['branches'])
        b = {k: torch.from_numpy(z[k]).to(device) for k in z.files if k.startswith(('hist_', 'branch_'))}   # as saved (half)
        b_e, b_m, b_tapes = b['branch_actions'].shape[:3]
        if cfg['equal_slots']:                       # P98c2: the term's slots weigh alike too
            b['branch_masses'] = (b['branch_masses'].float() >= config.held_px).half()
        if not cfg['branch_self'] or config.self_flag:   # the robot's own slot, by its known position at the moment
            _, lab, _ = data.load(str(z['data']), str(z['policy']) if 'policy' in z.files else 'interactive', str(z['split']),
                                  't2', mmap=True)
            t0 = z['t0'].astype(int)
            agent = torch.from_numpy(lab['agent'][np.arange(len(t0))[:, None], t0].astype(np.float32)).to(device)
            branch_robot(b, agent, not cfg['branch_self'], config.self_flag)
    validation = None                               # run_log: the world loss's terms on fixed validation windows
    plain = cfg['targets'] == cfg['inputs'] and not (config.robot_relative or config.interaction_modes or config.self_flag)
    vp, sp = val_path(cache_path), val_path(cfg['scene'])
    if plain and cfg['val_every'] and vp is not None and (sc is None or sp is not None):
        vv, vpos, vm, va = load_cache(vp, device, cfg['inputs'])
        if cfg['equal_slots']:
            vm = (vm >= config.held_px).float()
        vsc = None
        if sc is not None:
            zs = np.load(sp)
            assert np.array_equal(zs['episodes'], np.load(vp)['episodes']), 'the validation scene cache has other episodes'
            vsc = torch.from_numpy(zs['features']).to(device)
        vr = cfg['rollout'] or 8                     # validation always reads a rollout, even when training has none
        ve, vt = (x.to(device) for x in fixed_windows(vv.shape[0], vv.shape[1], config.history+vr, cfg['val_windows']))
        validation = (vv, vpos, vm, va, vsc, ve, vt)

    @torch.no_grad()
    def validate():
        vv, vpos, vm, va, vsc, ve, vt = validation
        sums, count = {}, 0
        for j in range(0, len(ve), cfg['batch']):
            ej, tj = ve[j:j+cfg['batch']], vt[j:j+cfg['batch']]
            got = raw_world_losses(world, vv[ej[:, None], tj], vpos[ej[:, None], tj], vm[ej[:, None], tj],
                                   va[ej[:, None], tj[:, :-1]], vr,
                                   scene=None if vsc is None else vsc[ej[:, None], tj].float())
            for k, x in got.items():
                sums[k] = sums.get(k, 0.)+float(x)*len(ej)
            count += len(ej)
        return {f'val_{k}': round(x/count, 5) for k, x in sums.items()}

    first, ckpt = 1, out/'checkpoint.pt'
    if ckpt.exists():                                # resume (long runs; a restart picks up where it stopped)
        c = torch.load(ckpt, map_location='cpu', weights_only=False)
        world.load_state_dict(c['model']), optimiser.load_state_dict(c['optimiser']), scheduler.load_state_dict(c['scheduler'])
        g.set_state(c['generator'].to(g.get_state().device) if hasattr(c['generator'], 'to') else c['generator'])
        first = c['step']+1
        print(f'resumed from step {c["step"]}', flush=True)
    with RunLog(out/'metrics.jsonl', episodes*(length-window+1), cfg['batch'], first) as log:
        for step in range(first, cfg['steps']+1):
            e = torch.randint(0, episodes, (cfg['batch'],), generator=g, device=device)
            s = torch.randint(0, length-window+1, (cfg['batch'],), generator=g, device=device)
            t = s[:, None]+torch.arange(window, device=device)
            if cfg['targets'] != cfg['inputs']:
                terms = split_losses(world, v[e[:, None], t], p[e[:, None], t], pt[e[:, None], t], m[e[:, None], t],
                                     a[e[:, None], t[:, :-1]], cfg['rollout'])
            else:
                if config.robot_relative:
                    terms = ground_losses(world, v[e[:, None], t], p[e[:, None], t], m[e[:, None], t],
                                          a[e[:, None], t[:, :-1]], cfg['rollout'])
                else:
                    flag = None if me is None else me[e, s+config.history-1]
                    if cfg['head_squared']:                  # P71c: the base by L1 with the head fixed
                        world.train_part = 'base'
                    losses = mixture_world_losses if config.interaction_modes else raw_world_losses   # P77
                    if sc is not None:                       # P102: the scene's window beside the slots'
                        terms = raw_world_losses(world, v[e[:, None], t], p[e[:, None], t], m[e[:, None], t],
                                                 a[e[:, None], t[:, :-1]], cfg['rollout'], flag,
                                                 scene=sc[e[:, None], t].float())
                    else:
                        if cfg['input_noise']:                   # P111: noise on the input positions
                            terms = raw_world_losses(world, v[e[:, None], t], p[e[:, None], t], m[e[:, None], t],
                                                     a[e[:, None], t[:, :-1]], cfg['rollout'], flag, noise=cfg['input_noise'])
                        else:
                            terms = losses(world, v[e[:, None], t], p[e[:, None], t], m[e[:, None], t],
                                           a[e[:, None], t[:, :-1]], cfg['rollout'], flag)
            if b is not None:
                be = torch.randint(0, b_e, (cfg['branch_batch'] or cfg['batch'],), generator=g, device=device)
                bm = torch.randint(0, b_m, (cfg['branch_batch'] or cfg['batch'],), generator=g, device=device)
                pair = torch.randperm(b_tapes, generator=g, device=device)[:2]
                if cfg['branch_tapes'] == 'all':             # P95: every tape about the tapes' mean, not one pair
                    terms['branch'] = branch_losses_all(world, b, (be, bm), cfg['rollout'], cfg['branch_loss'])
                else:
                    terms['branch'] = branch_losses(world, b, (be, bm), (pair[0], pair[1]), cfg['rollout'], cfg['branch_loss'])
                terms['world'] = terms['world']+cfg['branch_weight']*terms['branch']
                if cfg['branch_world_weight']:               # P110: the tapes as trajectories (interventional data)
                    terms['branch_world'] = branch_world_losses(world, b, cfg['branch_batch'] or cfg['batch'], cfg['rollout'],
                                                                g, cfg['equal_slots'])
                    terms['world'] = terms['world']+cfg['branch_world_weight']*terms['branch_world']
            if cfg['head_squared']:                          # P71c: the head alone by squared error, the base fixed
                world.train_part = 'head'
                head = raw_world_losses(world, v[e[:, None], t], p[e[:, None], t], m[e[:, None], t],
                                        a[e[:, None], t[:, :-1]], cfg['rollout'], flag, loss='squared')
                terms['head_pred'], terms['head_rollout'] = head['pred'], head['rollout']
                terms['world'] = terms['world']+head['world']
                if b is not None:
                    terms['head_branch'] = branch_losses(world, b, (be, bm), (pair[0], pair[1]), cfg['rollout'], 'squared')
                    terms['world'] = terms['world']+cfg['branch_weight']*terms['head_branch']
                world.train_part = 'both'
            loss = cfg['world_weight']*terms['world']
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            if cfg['head_squared']:                          # P71c: each part clipped on its own; jointly, the head's
                head_params = [q for n, q in world.named_parameters() if n.startswith('response') and q.requires_grad]
                ids = {id(q) for q in head_params}           # squared terms set the norm and starved the base
                torch.nn.utils.clip_grad_norm_([q for q in params if id(q) not in ids], cfg['clip'])
                torch.nn.utils.clip_grad_norm_(head_params, cfg['clip'])
            else:
                torch.nn.utils.clip_grad_norm_(params, cfg['clip'])
            optimiser.step()
            scheduler.step()
            extra = validate() if validation is not None and step % cfg['val_every'] == 0 else None
            if step % cfg['log_every'] == 0 or step == cfg['steps'] or extra:
                log.write(step, terms, scheduler.get_last_lr()[0], extra)
            if cfg['snapshot_every'] and step % cfg['snapshot_every'] == 0 and step < cfg['steps']:
                snapshot(out, step, config.to_dict(), world)                 # every length kept for the benches
            if step % cfg['checkpoint_every'] == 0 and step < cfg['steps']:
                torch.save(dict(model=world.state_dict(), optimiser=optimiser.state_dict(),
                                scheduler=scheduler.state_dict(), generator=g.get_state(), step=step), ckpt.with_suffix('.tmp'))
                ckpt.with_suffix('.tmp').replace(ckpt)
    torch.save(dict(config=config.to_dict(), model=world.state_dict(), step=cfg['steps']), out/'world.pt')
    print(f'trained {cfg["steps"]} steps: {out}/world.pt', flush=True)


@torch.no_grad()
def score(cache_path, root, world_path, policy='interactive', name=None, first=2, inputs='positions'):
    device = torch.device('cuda')
    torch.cuda.set_per_process_memory_fraction(.3)
    v, p, m, a = load_cache(cache_path, device, inputs)
    _, labels, _ = data.load(root, policy, 'val', 't2', mmap=True)
    st = torch.load(world_path, map_location='cpu', weights_only=False)
    world = SlotWorldModel(SlotWorldConfig(**st['config'])).to(device)
    world.load_state_dict(st['model'])
    world.eval()
    n, size, K = world.config.history, world.config.size, (1, 4, 8)
    obst, live, vis = labels['obstacle'], labels['active'], labels['visible']
    rows = {w: {k: [] for k in K} for w in ('model', 'model, actions zeroed', 'hold', 'velocity')}
    split, robot_rows = [], {k: [] for k in K}       # P79: the robot's own slot against its true position, too
    for t0 in [t for t in range(2, v.shape[1]-8, 4) if t >= max(first, n-1)]:     # `first`: common moments
        acts = a[:, t0-n+1:t0+8]
        if world.config.robot_relative:              # P61: forecast in the ground frame, then back into the view
            guess = {}
            for which, use in (('model', acts), ('model, actions zeroed', torch.zeros_like(acts))):
                ground, robot = ground_frame(p[:, t0-n+1:t0+1], use[:, :n-1])
                robot = torch.cat((robot, robot[:, -1:]+use[:, n-1:].cumsum(1)), 1)          # the robot's whole path
                out = ground_rollout(world, slot_state(world, v[:, t0-n+1:t0+1], ground), robot, use, 8)
                guess[which] = out[..., -2:]*size-(robot[:, n:, None]-32.)                    # minus the robot's offset
        else:
            hist = slot_state(world, v[:, t0-n+1:t0+1], p[:, t0-n+1:t0+1])
            flag = None
            if world.config.self_flag:               # P63: the slot on the robot's own known position
                agent = torch.from_numpy(labels['agent'][:, t0].astype(np.float32)).to(device)
                flag = self_flag_of(p[:, t0], m[:, t0], agent, SELF_PX)
            guess = {'model': rollout_state(world, hist, acts, 8, flag)[..., -2:]*size,
                     'model, actions zeroed': rollout_state(world, hist, torch.zeros_like(acts), 8, flag)[..., -2:]*size}
        guess = {k: x.cpu().numpy() for k, x in guess.items()}
        if not world.config.robot_relative and flag is not None:
            has, me = flag.any(-1).cpu().numpy(), flag.float().argmax(-1).cpu().numpy()
            for k in K:
                got = guess['model'][np.arange(len(me)), k-1, me]
                robot_rows[k].append(np.linalg.norm(got-labels['agent'][:, t0+k], axis=-1)[has])
        p0, p1 = p[:, t0].cpu().numpy(), p[:, t0-1].cpu().numpy()
        used = m[:, t0].cpu().numpy() >= sb.IN_USE_PX
        for j in range(obst.shape[2]):
            now = obst[:, t0, j]
            ok = live[:, j] & (vis[:, t0, j] >= sb.VISIBLE)
            d = np.where(used, np.linalg.norm(p0-now[:, None], axis=-1), np.inf)
            slot, e = d.argmin(1), np.flatnonzero((d.min(1) < sb.FOUND_PX) & ok)
            if not len(e):
                continue
            ks = slot[e]
            split.append(np.stack((labels['bounce'][e, t0+1:t0+9, j].any(1), labels['near'][e, t0+1:t0+9, j].any(1),
                                   (vis[e, t0+1:t0+9, j] > .5).all(1)), 1))     # and whether it stays in view
            for k in K:
                truth = obst[e, t0+k, j]
                for w, x in guess.items():
                    rows[w][k].append(np.linalg.norm(x[e, k-1, ks]-truth, axis=-1))
                rows['hold'][k].append(np.linalg.norm(p0[e, ks]-truth, axis=-1))
                rows['velocity'][k].append(np.linalg.norm(p0[e, ks]+k*(p0[e, ks]-p1[e, ks])-truth, axis=-1))
    split = np.concatenate(split)
    groups = {'straight and alone': ~split[:, 0] & ~split[:, 1], 'bouncing': split[:, 0] & ~split[:, 1],
              'agent within reach': split[:, 1], 'stays in view': split[:, 2], 'leaves the view': ~split[:, 2],
              'straight, stays in view': ~split[:, 0] & ~split[:, 1] & split[:, 2],
              'straight, leaves the view': ~split[:, 0] & ~split[:, 1] & ~split[:, 2]}
    result = {w: {str(k): float(np.median(np.concatenate(rows[w][k]))) for k in K} for w in rows}
    result['by window at 8 steps'] = {g: dict(share=float(sel.mean()), **{w: float(np.median(np.concatenate(rows[w][8])[sel]))
                                                                          for w in rows}) for g, sel in groups.items()}
    name = name or Path(world_path).parent.name
    print(f'{name}: obstacles, median px at 1 / 4 / 8 steps (read directly)')
    for w in rows:
        print(f'  {w:22s} ' + ' / '.join(f'{result[w][str(k)]:.2f}' for k in K))
    if robot_rows[1]:
        result['robot'] = {str(k): float(np.median(np.concatenate(robot_rows[k]))) for k in K}
        print(f'  {"robot (its own slot)":22s} ' + ' / '.join(f'{result["robot"][str(k)]:.2f}' for k in K))
    for g, r in result['by window at 8 steps'].items():
        print(f'  at 8 steps, {g:20s} ({r["share"]:.0%}): ' + ', '.join(f'{w} {r[w]:.2f}' for w in rows))
    Path(world_path).with_name(f'world_scores_{Path(cache_path).stem}.json').write_text(json.dumps(result, indent=1))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)
    c = sub.add_parser('cache')
    c.add_argument('--slots', required=True)
    c.add_argument('--data', required=True)
    c.add_argument('--split', required=True)
    c.add_argument('--out', required=True)
    c.add_argument('--policy', default='interactive')
    c.add_argument('--register', action='store_true')
    cf = sub.add_parser('cache_features', help='P98c: slots on frozen features (training.slots), first person')
    cf.add_argument('--slots', required=True)
    cf.add_argument('--features', required=True)
    cf.add_argument('--split', required=True)
    cf.add_argument('--out', required=True)
    fb = sub.add_parser('feature_branches', help="P98c2: the first-person corpus's branches for slots on frozen features")
    fb.add_argument('--slots', required=True)
    fb.add_argument('--features', required=True)
    fb.add_argument('--split', required=True)
    fb.add_argument('--out', required=True)
    fb.add_argument('--history', type=int, default=12)
    fb.add_argument('--no-labels', action='store_true')
    br = sub.add_parser('branches')
    br.add_argument('--slots', required=True)
    br.add_argument('--data', required=True)
    br.add_argument('--split', default='train')
    br.add_argument('--out', required=True)
    br.add_argument('--history', type=int, default=3)
    br.add_argument('--policy', default='interactive')
    t = sub.add_parser('train')
    t.add_argument('--cache', required=True)
    t.add_argument('--out', required=True)
    t.add_argument('--set', action='append', default=[], help='key=value (a DEFAULTS key; the value parsed as JSON)')
    s = sub.add_parser('score')
    s.add_argument('--cache', required=True)
    s.add_argument('--data', required=True)
    s.add_argument('--world', required=True)
    s.add_argument('--policy', default='interactive')
    s.add_argument('--first', type=int, default=2, help='the first moment (to compare models of different history)')
    s.add_argument('--inputs', default='positions', help="the cache's positions to read: positions or true_positions")
    args = parser.parse_args()
    if args.command == 'cache':
        cache(args.slots, args.data, args.split, args.out, args.policy, args.register)
    elif args.command == 'cache_features':
        cache_features(args.slots, args.features, args.split, args.out)
    elif args.command == 'feature_branches':
        cache_feature_branches(args.slots, args.features, args.split, args.out, args.history, not args.no_labels)
    elif args.command == 'branches':
        cache_branches(args.slots, args.data, args.split, args.out, policy=args.policy, history=args.history)
    elif args.command == 'train':
        train(args.cache, args.out, {k: json.loads(v) for k, v in (x.split('=', 1) for x in args.set)})
    else:
        score(args.cache, args.data, args.world, args.policy, first=args.first, inputs=args.inputs)


if __name__ == '__main__':
    main()

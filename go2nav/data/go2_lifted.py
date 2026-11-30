"""P117 (Milestone M4, docs/dynamic/PLAN.md): Go2 Genesis camera-slot lifting & counterfactual branch builder.

    python -m go2nav.data.go2_lifted extract-test --corpus CORPUS --val-index VAL_INDEX --out OUT [--count 150]
    python -m go2nav.data.go2_lifted cache-slots --model S2_MODEL --corpus CORPUS --ranges RANGES \
        --features FEAT_DIR --role lewm_train|lewm_val|lewm_test --out CACHE.npz [--batch-units 32]
    python -m go2nav.data.go2_lifted build-branches --corpus CORPUS --slots-cache CACHE.npz --out BRANCHES.npz \
        [--spacing 16] [--workers 32]

**Deployment perception (zero privileged inputs):** carried VideoSAUR slots (`s2/model.pt`, 6 slots x 128-D on 32x24
DINOv2 features) lifted into world/odometry coordinates using ONLY onboard camera pinhole columns, onboard 2D range
scans (`range.npz`), and robot odometry (`pose`).
**Sim-time counterfactual branches:** deterministic `eval.mover_probe.replay` + `branch` under 4 kinematic robot tapes
(`hold`, `advance +0.30 m/s`, `retreat -0.25 m/s`, `random_safe`) at `STEP_FRAMES = 4` (0.4 s per step, 8 steps = 3.2 s).
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import json
import math
import multiprocessing
import os
from pathlib import Path
import time

import numpy as np
import torch

from go2nav.data import dino_features as df
from go2nav.data import lewm_corpus as v1
from go2nav.eval import mover_probe as mp
from go2nav.eval import slot_measures as sm
from go2nav.locomotion.safety import BLOCKS
from go2nav.perception.range import AZIMUTHS, MOUNT_BODY_M
from go2nav.sim.obstacles import RADIUS_M

STEP_FRAMES = 4             # 0.4 s per world-model step (matching object_jepa)
HISTORY_STEPS = 8           # 3.2 s history
ROLLOUT_STEPS = 8           # 3.2 s rollout (32 frames)
MAX_WALKERS = 4
MATCH_M = .35               # binding tolerance for scoring / sim-time branch delta alignment
NEAR_BRANCH_M = 2.2         # primary interactive zone
FAR_BRANCH_M = 4.5          # secondary quiet-far zone for false-response measurement
TEST_SEED = 20261128


def extract_test(corpus, val_index, out, count=150, scale=2, batch_frames=128, device='cuda:0',
                 exclude_indices=(), role_name='lewm_test', seed=TEST_SEED):
    """Select `count` walker-bearing `lewm_val` units strictly disjoint from `val_index` (and any `exclude_indices`),
    prioritising all remaining unseen-appearance `transfer` units, and extract `scale=2` (32x24) DINOv2 ViT-S/14 features."""
    corpus, out = Path(corpus), Path(out)
    used = set()
    for idx_p in (val_index, *exclude_indices):
        if idx_p is None:
            continue
        d_idx = json.loads(Path(idx_p).read_text())
        for u_list in d_idx.get('units', {}).values():
            used.update(u_list)
    c_idx = json.loads((corpus/'index_257.json').read_text())
    eligible_transfer, eligible_other = [], []
    for u in sorted(c_idx['units'], key=lambda x: x['path']):
        if u['role'] != 'lewm_val' or u['path'] in used:
            continue
        p = corpus/u['path']
        if not df.walkers_in(p):
            continue
        meta = json.loads((p/'meta.json').read_text())
        if meta['kind'] == 'transfer':
            eligible_transfer.append(u['path'])
        else:
            eligible_other.append(u['path'])
    rng = np.random.default_rng(seed)
    take_other = max(0, count-len(eligible_transfer))
    chosen_other = sorted(rng.choice(eligible_other, min(take_other, len(eligible_other)), replace=False).tolist())
    chosen = sorted(eligible_transfer+chosen_other)
    print(f'extract-test ({role_name}): {len(eligible_transfer)} transfer + {len(chosen_other)} other = {len(chosen)} disjoint units',
          flush=True)

    dev = torch.device(device)
    torch.cuda.set_per_process_memory_fraction(.80, dev)
    model = df.load_encoder(dev)
    mean = torch.tensor(df.MEAN, device=dev)[:, None, None]
    std = torch.tensor(df.STD, device=dev)[:, None, None]
    role_dir = out/role_name
    role_dir.mkdir(parents=True, exist_ok=True)
    frames_map = {}
    t0 = time.time()
    for i, path in enumerate(chosen):
        name = Path(path).name
        target = role_dir/f'{name}.npy'
        src = np.load(corpus/path/'frames.npy', mmap_mode='r')
        frames_map[path] = int(len(src))
        if not target.exists():
            chunks = []
            with torch.no_grad():
                for j in range(0, len(src), batch_frames):
                    x = torch.as_tensor(np.array(src[j:j+batch_frames]), device=dev).permute(0, 3, 1, 2).float()/255.
                    if scale > 1:
                        x = torch.nn.functional.interpolate(x, scale_factor=scale, mode='bicubic',
                                                            align_corners=False).clamp(0., 1.)
                    with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == 'cuda'):
                        tok = model.forward_features((x-mean)/std)['x_norm_patchtokens']
                    chunks.append(tok.half().cpu().numpy())
            partial = target.with_name(target.stem+'.tmp.npy')
            np.save(partial, np.concatenate(chunks, 0))
            partial.rename(target)
        if (i+1) % 25 == 0 or i+1 == len(chosen):
            dt = time.time()-t0
            tot = sum(frames_map.values())
            print(f'  extracted {i+1}/{len(chosen)} units ({tot} frames) in {dt:.1f}s ({tot/max(dt, 1e-3):.0f} fps)',
                  flush=True)

    index = dict(schema='go2nav_dino_features.v1', encoder=df.ENCODER, grid=(df.GRID[0]*scale, df.GRID[1]*scale),
                 dims=384, corpus=str(corpus), seed=seed, scale=scale, units={role_name: chosen},
                 frames=frames_map)
    (out/'index.json').write_text(json.dumps(index, indent=1)+'\n')
    return dict(units=len(chosen), transfer=len(eligible_transfer), frames=sum(frames_map.values()))


def _lift_unit_cpu(args):
    """Lift one unit's decoded slot column masks to world (x, y) using onboard range scan + odometry, plus read
    labels (used strictly for evaluation & sim-time branch building, never as model inputs)."""
    unit_path, corpus, ranges_root, owner_masks, rows, cols_grid, hold = args
    from go2nav.mazes.sets import MazeSet
    from go2nav.sim import kinematic as kin
    unit = Path(corpus)/unit_path
    meta = json.loads((unit/'meta.json').read_text())
    with np.load(unit/'steps.npz') as d:
        pose_raw = d['pose']
        req = d['requested'][:, 0].astype(np.float32) if d['requested'].ndim == 3 else d['requested'].astype(np.float32)
    with np.load(unit/'dynamic.npz') as d:
        walkers_raw = d['obstacles_xy'].astype(np.float32)
        wait_raw = d['waiting'].astype(bool)
    rf = unit/'range.npz'
    if not rf.exists():
        rf = Path(ranges_root)/unit_path/'range.npz'
    with np.load(rf) as d:
        rng_m, rng_v = d['ranges_m'].astype(np.float32), d['valid']

    t_len = len(owner_masks)
    yaw = np.array([float(v1.planar_yaw(p[3:7])) for p in pose_raw[:t_len]], np.float32)
    pose = np.column_stack((pose_raw[:t_len, 0], pose_raw[:t_len, 1], yaw)).astype(np.float32)
    req = req[:t_len]
    k_slots = int(owner_masks.max())+1 if owner_masks.size else 6
    k_slots = max(k_slots, 6)
    pos_w = np.full((t_len, k_slots, 2), np.nan, np.float32)
    valid = np.zeros((t_len, k_slots), bool)
    col_count = np.zeros((t_len, k_slots), np.uint8)
    half_col = .5*math.radians(78.323/cols_grid)
    col_bearings = np.array([math.atan2(sm.WIDTH/2-(c+.5)/cols_grid*sm.WIDTH, sm.FOCAL) for c in range(cols_grid)],
                            np.float32)

    for t in range(t_len):
        fr = owner_masks[t]                 # (rows, cols_grid) uint8
        c_y, s_y = math.cos(float(yaw[t])), math.sin(float(yaw[t]))
        rm_t, rv_t = rng_m[t], rng_v[t]
        for k in range(k_slots):
            held = np.flatnonzero((fr == k).sum(0) >= hold)
            n_cols = len(held)
            col_count[t, k] = n_cols
            if n_cols == 0:
                continue
            b_lo = float(col_bearings[held[-1]])-half_col
            b_hi = float(col_bearings[held[0]])+half_col
            beams = rv_t & (AZIMUTHS >= b_lo) & (AZIMUTHS <= b_hi)
            if beams.any():
                idx_b = np.flatnonzero(beams)
                j = int(idx_b[rm_t[idx_b].argmin()])
                r = float(rm_t[j])+RADIUS_M
                bx, by = MOUNT_BODY_M[0]+r*math.cos(float(AZIMUTHS[j])), r*math.sin(float(AZIMUTHS[j]))
                pos_w[t, k, 0] = pose[t, 0]+c_y*bx-s_y*by
                pos_w[t, k, 1] = pose[t, 1]+s_y*bx+c_y*by
                valid[t, k] = True

    walkers = np.full((t_len, MAX_WALKERS, 2), np.nan, np.float32)
    waiting = np.zeros((t_len, MAX_WALKERS), bool)
    in_sight = np.zeros((t_len, MAX_WALKERS), bool)
    nw = min(walkers_raw.shape[1], MAX_WALKERS)
    if nw:
        walkers[:, :nw] = walkers_raw[:t_len, :nw]
        waiting[:, :nw] = wait_raw[:t_len, :nw]
        geom = kin.Geometry(MazeSet(meta['set'], root=v1.mazes_root(unit.parents[2])).maze(meta['maze']))
        for t in range(t_len):
            for _, wk in mp.in_view(pose_raw[t], walkers_raw[t, :nw], geom.visible):
                in_sight[t, wk] = True

    obs = meta.get('obstacles') or {}
    beh = 'reactive' if obs.get('behaviour') == 'reactive' else ('polite' if obs.get('polite', True) else 'rude')
    return dict(pos_w=pos_w, valid=valid, cols=col_count, pose=pose, requested=req, walkers_xy=walkers,
                waiting=waiting, in_sight=in_sight, kind=meta['kind'], behaviour=beh,
                maze=int(meta['maze']), set=str(meta.get('set', v1.SET)),
                episode=int(meta['episode'] if meta.get('episode') is not None else 0))


def cache_slots(model_path, corpus, ranges_root, features_dir, role, out, batch_units=24, chunk=32, device='cuda:0',
                workers=16):
    """Run carried `s2` VideoSAUR slots in batched GPU mode and lift every slot using onboard range scans."""
    from go2nav.training.slots import load_model
    features_dir, out = Path(features_dir), Path(out)
    idx = json.loads((features_dir/'index.json').read_text())
    rows, cols_grid = idx['grid']
    hold = max(1, round(sm.MIN_PATCHES*rows/12))
    units = idx['units'][role]
    lengths = [int(idx['frames'][u]) for u in units]

    dev = torch.device(device)
    torch.cuda.set_per_process_memory_fraction(.82, dev)
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    model = load_model(model_path, dev)
    k_slots, dim = model.config.slots, model.config.dim
    print(f'cache-slots ({role}): {len(units)} units, {sum(lengths)} frames, grid={rows}x{cols_grid}, '
          f'batch_units={batch_units}', flush=True)

    # Sort by length so batched GPU rollouts minimise padding waste; restore canonical order at the end
    order = sorted(range(len(units)), key=lambda i: lengths[i])
    results = [None]*len(units)
    t0 = time.time()
    done_frames = 0

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for b0 in range(0, len(order), batch_units):
            batch_idx = order[b0:b0+batch_units]
            b_n = len(batch_idx)
            mmaps = [np.load(features_dir/role/f'{Path(units[i]).name}.npy', mmap_mode='r') for i in batch_idx]
            lens = [lengths[i] for i in batch_idx]
            max_t = max(lens)
            vec_buf = [np.empty((L, k_slots, dim), np.float16) for L in lens]
            own_buf = [np.empty((L, rows, cols_grid), np.uint8) for L in lens]

            prev = None
            with torch.no_grad():
                for t in range(0, max_t, chunk):
                    c_len = min(chunk, max_t-t)
                    x_np = np.zeros((b_n, c_len, rows*cols_grid, 384), np.float16)
                    for j, (mm, L) in enumerate(zip(mmaps, lens)):
                        if t < L:
                            e = min(L, t+c_len)
                            x_np[j, :e-t] = mm[t:e]
                    x = torch.from_numpy(x_np).to(dev, non_blocking=True).float()
                    s, _ = model(x, slots=prev)
                    _, _, masks = model.decode(s)
                    prev = s[:, -1]
                    s_half = s.half().cpu().numpy()
                    own = masks.float().argmax(2).to(torch.uint8).cpu().numpy().reshape(b_n, c_len, rows, cols_grid)
                    for j, L in enumerate(lens):
                        if t < L:
                            e = min(L, t+c_len)
                            vec_buf[j][t:e] = s_half[j, :e-t]
                            own_buf[j][t:e] = own[j, :e-t]

            lift_jobs = [(units[i], str(corpus), str(ranges_root), own_buf[j], rows, cols_grid, hold)
                         for j, i in enumerate(batch_idx)]
            lifted = list(pool.map(_lift_unit_cpu, lift_jobs))
            for j, i in enumerate(batch_idx):
                lifted[j]['vectors'] = vec_buf[j]
                results[i] = lifted[j]
            done_frames += sum(lens)
            dt = time.time()-t0
            print(f'  {min(b0+batch_units, len(order))}/{len(order)} units ({done_frames} frames) '
                  f'in {dt:.1f}s ({done_frames/max(dt, 1e-3):.0f} fps)', flush=True)

    starts = np.zeros(len(units)+1, np.int64)
    starts[1:] = np.cumsum(lengths)
    out.parent.mkdir(parents=True, exist_ok=True)
    partial = out.with_name(out.stem+'.tmp.npz')
    np.savez(
        partial,
        starts=starts,
        unit_names=np.array(units),
        unit_kinds=np.array([r['kind'] for r in results]),
        unit_behaviours=np.array([r['behaviour'] for r in results]),
        unit_mazes=np.array([r['maze'] for r in results], np.int32),
        unit_sets=np.array([r['set'] for r in results]),
        unit_episodes=np.array([r['episode'] for r in results], np.int32),
        vectors=np.concatenate([r['vectors'] for r in results], 0),
        pos_w=np.concatenate([r['pos_w'] for r in results], 0),
        valid=np.concatenate([r['valid'] for r in results], 0),
        cols=np.concatenate([r['cols'] for r in results], 0),
        pose=np.concatenate([r['pose'] for r in results], 0),
        requested=np.concatenate([r['requested'] for r in results], 0),
        walkers_xy=np.concatenate([r['walkers_xy'] for r in results], 0),
        waiting=np.concatenate([r['waiting'] for r in results], 0),
        in_sight=np.concatenate([r['in_sight'] for r in results], 0),
    )
    partial.rename(out)
    # Quick sanity stats
    all_pw = np.concatenate([r['pos_w'] for r in results], 0)
    all_w = np.concatenate([r['walkers_xy'] for r in results], 0)
    all_s = np.concatenate([r['in_sight'] for r in results], 0)
    # sample every 8th frame for summary binding error
    errs = []
    for t in range(0, len(all_pw), 8):
        for wk in np.flatnonzero(all_s[t]):
            d = np.linalg.norm(all_pw[t]-all_w[t, wk], axis=-1)
            if np.isfinite(d).any():
                m = float(np.nanmin(d))
                if m <= MATCH_M:
                    errs.append(m)
    rep = dict(role=role, units=len(units), frames=int(starts[-1]),
               sampled_bound_median_m=round(float(np.median(errs)), 4) if errs else None,
               valid_slot_rate=round(float(np.concatenate([r['valid'] for r in results], 0).mean()), 4))
    print(json.dumps(rep), flush=True)
    return rep


def _random_safe_tape(rng, previous, frames=ROLLOUT_STEPS*STEP_FRAMES):
    """4-knot random smooth command tape within the continuous safety block's bounds & rate limits."""
    lower, upper, delta = BLOCKS['continuous']
    out, last = np.empty((frames, v1.FRAME_STEPS, 3), np.float32), np.asarray(previous, np.float32)
    knots = 4
    knot_len = frames//knots
    cmds = np.stack((rng.uniform(-.20, .35, knots), rng.uniform(-.15, .15, knots), rng.uniform(-.60, .60, knots)), -1)
    for f in range(frames):
        cmd = cmds[min(f//knot_len, knots-1)]
        last = np.clip(np.clip(cmd.astype(np.float32), lower, upper), last-delta, last+delta)
        out[f] = last
    return out


def _branch_unit_worker(args):
    """Deterministic counterfactual walker replay & 4-tape branching for one Go2 unit."""
    unit_idx, unit_path, corpus, slot_pos_w, slot_valid, in_sight, spacing, seed = args
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    from go2nav.data import lewm_corpus_v2 as v2
    folder = Path(corpus)/unit_path
    meta = json.loads((folder/'meta.json').read_text())
    placement = (meta.get('obstacles') or {}).get('placement') or []
    if not placement:
        return None
    with np.load(folder/'steps.npz') as d:
        pose, executed = d['pose'], d['executed']
    with np.load(folder/'dynamic.npz') as d:
        recorded = d['obstacles_xy'].astype(float)
        waiting = d['waiting'].astype(bool)

    t_len = len(slot_pos_w)
    min_t = (HISTORY_STEPS-1)*STEP_FRAMES+1
    max_t = t_len-ROLLOUT_STEPS*STEP_FRAMES-1
    if max_t <= min_t:
        return None

    # Candidate moments: a visible walker within FAR_BRANCH_M (keep all near <= NEAR_BRANCH_M at `spacing`,
    # plus 1-in-3 far moments for quiet-far false-response checks)
    rng = np.random.default_rng([seed, unit_idx])
    moments, last_t = [], -10**9
    nw = recorded.shape[1]
    for t in range(min_t, max_t):
        if t-last_t < spacing:
            continue
        vis = np.flatnonzero(in_sight[t, :nw])
        if not len(vis):
            continue
        dists = np.linalg.norm(recorded[t, vis]-pose[t, :2], axis=-1)
        dmin = float(dists.min())
        if dmin <= NEAR_BRANCH_M or (dmin <= FAR_BRANCH_M and rng.random() < .35):
            # Require at least one visible walker to be bound to a valid slot at t
            bound_any = False
            for wk in vis:
                if slot_valid[t].any():
                    dk = np.where(slot_valid[t], np.linalg.norm(np.nan_to_num(slot_pos_w[t])-recorded[t, wk], axis=-1),
                                  np.inf)
                    if dk.min() <= MATCH_M:
                        bound_any = True
                        break
            if bound_any:
                moments.append(t)
                last_t = t
    if not moments:
        return None

    spec = mp.unit_spec(Path(corpus), meta)
    clearance = v2.FreeDriverV2(spec, np.random.default_rng(0)).wall_clearance
    error, states = mp.replay(spec, placement, pose[:t_len], recorded[:t_len], keep=set(moments))
    replays = np.cumsum(error > mp.REPLAY_TOLERANCE_M) == 0
    horizons = tuple(STEP_FRAMES*s for s in range(1, ROLLOUT_STEPS+1))      # (4, 8, ..., 32)
    frames = ROLLOUT_STEPS*STEP_FRAMES

    out_t0, out_rp, out_wb, out_wt0, out_match, out_wait = [], [], [], [], [], []
    for t in moments:
        if not replays[t]:
            continue
        prev_cmd = executed[t-1, -1]
        tapes = [
            mp.contrast_tape((0., 0., 0.), prev_cmd, frames),               # 0: hold
            mp.contrast_tape((.30, 0., 0.), prev_cmd, frames),              # 1: advance
            mp.contrast_tape((-.25, 0., 0.), prev_cmd, frames),             # 2: retreat
            _random_safe_tape(rng, prev_cmd, frames),                       # 3: random_safe
        ]
        hist_frames = [t-(HISTORY_STEPS-1-i)*STEP_FRAMES for i in range(HISTORY_STEPS)]
        hist_r = pose[hist_frames, :2].astype(np.float32)                   # (H, 2)
        rp_4 = np.zeros((4, HISTORY_STEPS+ROLLOUT_STEPS, 2), np.float32)
        wb_4 = np.full((4, ROLLOUT_STEPS, MAX_WALKERS, 2), np.nan, np.float32)
        for m_i, tape in enumerate(tapes):
            w_out, r_out = mp.branch(states[t], pose[t], tape, clearance, horizons=horizons)
            rp_4[m_i, :HISTORY_STEPS] = hist_r
            rp_4[m_i, HISTORY_STEPS:] = r_out.astype(np.float32)
            wb_4[m_i, :, :nw] = w_out.astype(np.float32)

        wt0 = np.full((MAX_WALKERS, 2), np.nan, np.float32)
        wt0[:nw] = recorded[t, :nw].astype(np.float32)
        wt_flag = np.zeros(MAX_WALKERS, bool)
        wt_flag[:nw] = waiting[t, :nw]
        # Match each valid slot at t to nearest walker within MATCH_M (used for sim-time branch delta + eval scoring)
        match = np.full(slot_pos_w.shape[1], -1, np.int8)
        for k in range(slot_pos_w.shape[1]):
            if not slot_valid[t, k]:
                continue
            dk = np.linalg.norm(recorded[t, :nw]-slot_pos_w[t, k], axis=-1)
            j = int(dk.argmin())
            if dk[j] <= MATCH_M:
                match[k] = j
        out_t0.append(t)
        out_rp.append(rp_4)
        out_wb.append(wb_4)
        out_wt0.append(wt0)
        out_match.append(match)
        out_wait.append(wt_flag)

    if not out_t0:
        return None
    return dict(
        unit_idx=np.full(len(out_t0), unit_idx, np.int32),
        t0=np.array(out_t0, np.int32),
        robot_poses=np.stack(out_rp, 0),
        walkers_branch=np.stack(out_wb, 0),
        walkers_t0=np.stack(out_wt0, 0),
        slot_match=np.stack(out_match, 0),
        waiting_t0=np.stack(out_wait, 0),
    )


def build_branches(corpus, slots_cache, out, spacing=16, workers=None, seed=2026112801):
    """Build deterministic 4-tape counterfactual Go2 walker branches across all CPU cores."""
    t_start = time.time()
    d = np.load(slots_cache, allow_pickle=False)
    starts = d['starts']
    unit_names = d['unit_names'].tolist()
    pos_w, valid, in_sight = d['pos_w'], d['valid'], d['in_sight']
    jobs = [(u, unit_names[u], str(corpus), pos_w[starts[u]:starts[u+1]], valid[starts[u]:starts[u+1]],
             in_sight[starts[u]:starts[u+1]], spacing, seed) for u in range(len(unit_names))]
    n_workers = workers or os.cpu_count()
    print(f'build-branches: {len(jobs)} units across {n_workers} workers (spacing={spacing})', flush=True)
    with ProcessPoolExecutor(n_workers, mp_context=multiprocessing.get_context('forkserver')) as pool:
        parts = [p for p in pool.map(_branch_unit_worker, jobs, chunksize=2) if p is not None]
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    keys = ('unit_idx', 't0', 'robot_poses', 'walkers_branch', 'walkers_t0', 'slot_match', 'waiting_t0')
    merged = {k: np.concatenate([p[k] for p in parts], 0) for k in keys}
    partial = out.with_name(out.stem+'.tmp.npz')
    np.savez(partial, **merged)
    partial.rename(out)
    # Summary: how many moments have reacting walkers (retreat vs hold > 5 cm at 1.6s and 3.2s)
    wb = merged['walkers_branch']                                           # (M, 4, 8, 4, 2)
    diff_ret_4 = np.linalg.norm(wb[:, 2, 3]-wb[:, 0, 3], axis=-1)
    diff_ret_8 = np.linalg.norm(wb[:, 2, 7]-wb[:, 0, 7], axis=-1)
    diff_adv_8 = np.linalg.norm(wb[:, 1, 7]-wb[:, 0, 7], axis=-1)
    rep = dict(moments=int(len(merged['t0'])), units_with_branches=len(parts),
               retreat_react_16s=int(np.nansum(diff_ret_4 > .05)),
               retreat_react_32s=int(np.nansum(diff_ret_8 > .05)),
               advance_react_32s=int(np.nansum(diff_adv_8 > .05)),
               elapsed_s=round(time.time()-t_start, 1))
    print(json.dumps(rep), flush=True)
    return rep


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)
    e = sub.add_parser('extract-test')
    e.add_argument('--corpus', required=True, type=Path)
    e.add_argument('--val-index', required=True, type=Path)
    e.add_argument('--exclude-index', type=Path, nargs='*', default=[])
    e.add_argument('--role-name', default='lewm_test')
    e.add_argument('--out', required=True, type=Path)
    e.add_argument('--count', type=int, default=150)
    e.add_argument('--batch-frames', type=int, default=128)

    c = sub.add_parser('cache-slots')
    c.add_argument('--model', required=True, type=Path)
    c.add_argument('--corpus', required=True, type=Path)
    c.add_argument('--ranges', required=True, type=Path)
    c.add_argument('--features', required=True, type=Path)
    c.add_argument('--role', required=True, choices=('lewm_train', 'lewm_val', 'lewm_test', 'lewm_confirm'))
    c.add_argument('--out', required=True, type=Path)
    c.add_argument('--batch-units', type=int, default=24)
    c.add_argument('--chunk', type=int, default=32)
    c.add_argument('--workers', type=int, default=16)

    b = sub.add_parser('build-branches')
    b.add_argument('--corpus', required=True, type=Path)
    b.add_argument('--slots-cache', required=True, type=Path)
    b.add_argument('--out', required=True, type=Path)
    b.add_argument('--spacing', type=int, default=16)
    b.add_argument('--workers', type=int, default=None)

    a = p.parse_args()
    if a.cmd == 'extract-test':
        extract_test(a.corpus, a.val_index, a.out, a.count, batch_frames=a.batch_frames,
                     exclude_indices=a.exclude_index, role_name=a.role_name)
    elif a.cmd == 'cache-slots':
        cache_slots(a.model, a.corpus, a.ranges, a.features, a.role, a.out, a.batch_units, a.chunk, workers=a.workers)
    else:
        build_branches(a.corpus, a.slots_cache, a.out, a.spacing, a.workers)


if __name__ == '__main__':
    main()

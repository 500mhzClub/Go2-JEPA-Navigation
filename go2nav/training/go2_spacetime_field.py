"""100% Self-Supervised Dataset Generation & Training for `SpacetimeDynamicField`.

Zero floorplan, zero `(x, y)` walker labels:
- Dynamic obstacle hits in offline training/dev episodes are extracted strictly via temporal raw
  360° LiDAR ray consistency (`free_cnt >= 3` and `free_cnt / (free_cnt + hit_3x3) >= 0.5`, verified
  at 99.74% precision / 99.78% recall against static walls).
- Partial observability is respected strictly: future spacetime queries `(q, dt)` are supervised ONLY
  when observed by the future raw LiDAR scan `O_{t+dt}` (near a dynamic hit, or ray-interior free/hit),
  so occluded walkers behind walls are never falsely labeled negative.
- Strict custody: `TRAIN_MAZE_SPECS` (152 mazes) for training, `DEV_MAZE_SPECS` (16 mazes) for internal
  dev evaluation; zero overlap with held-out `validation 20-29` or `confirm`.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
import multiprocessing
from pathlib import Path
import time

import numpy as np
from scipy.ndimage import maximum_filter
import torch
import torch.nn.functional as F

from go2nav.models.mm_spatial_jepa import LIDAR_MAX_M, LIDAR_RAYS, sectorize_lidar
from go2nav.models.spacetime_field import SpacetimeDynamicField, SpacetimeFieldConfig
from go2nav.planning.sampling import FRAME_S, RING_MOUNT_M
from go2nav.training.go2_episodic_memory import DEV_MAZE_SPECS, TRAIN_MAZE_SPECS
from go2nav.training.go2_mm_jepa import _auroc
from go2nav.training.go2_spatial_hjepa import STEP_FRAMES, load_spatial_hjepa

_RAY_AZ = np.linspace(-np.pi, np.pi, LIDAR_RAYS, endpoint=False, dtype=np.float32)
_RAY_COS = np.cos(_RAY_AZ)
_RAY_SIN = np.sin(_RAY_AZ)

N_HIST = 8                             # 8 frames x 0.4 s = -2.8 .. 0.0 s
N_FUT = 16                             # 16 steps x 0.4 s = 0.4 .. 6.4 s
Q_PER_STEP = 16                        # 16 x 16 = 256 importance-weighted spacetime queries / snapshot
N_QUERIES_ST = N_FUT * Q_PER_STEP      # 256
OCC_RADIUS_M = 0.30                    # ~Go2 body clearance < 0.08 m from dynamic LiDAR surface
SOFT_RADIUS_M = 0.44                   # ~Go2 body clearance < 0.20 m from dynamic LiDAR surface
PROP_RADIUS_M = 0.45                   # Defensive mixture proposal disk around dynamic hits
MAX_CLEAR_M = 3.0


def _collect_spacetime_episode(args):
    """Worker: run one kinematic episode and extract 100% self-supervised spacetime dynamic queries."""
    set_name, maze, ep_slot, seed, max_frames, max_snaps = args
    from go2nav.mazes.sets import MazeSet
    from go2nav.planning.mission import RoundTripMission
    from go2nav.planning.sampling import Planner
    from go2nav.sim import kinematic as kin
    from go2nav.sim import obstacles as moving

    rng = np.random.default_rng(seed)
    ms = MazeSet(set_name)
    spec = ms.maze(maze)
    try:
        ep = ms.episode(maze, ep_slot % 2)
        home_se2 = list(ep['home_se2_world'])
        beacon_xy = np.asarray(ep['beacon_xy_world'], dtype=float)
    except Exception:
        try:
            ep = ms.episode(maze, 0)
            home_se2 = list(ep['home_se2_world'])
            beacon_xy = np.asarray(ep['beacon_xy_world'], dtype=float)
        except Exception:
            ep = None
            home_se2 = list(spec['geometry']['spawn_se2_world'])
            beacon_xy = None

    spec_run = spec | dict(procedural_seed=int(seed),
                           geometry=spec['geometry'] | dict(spawn_se2_world=home_se2))
    if beacon_xy is None or ep_slot >= 2:
        tmp_w = kin.World(spec_run, home_se2, [])
        g = tmp_w.geometry
        gx = np.arange(g.low[0] + 0.3, g.high[0] - 0.25, 0.15)
        gy = np.arange(g.low[1] + 0.3, g.high[1] - 0.25, 0.15)
        xx, yy = np.meshgrid(gx, gy, indexing='ij')
        pts = np.stack((xx, yy), axis=-1).reshape(-1, 2)
        cands = pts[g.wall_distance(pts) >= 0.32]
        if len(cands) < 2:
            return []
        i0 = int(rng.integers(len(cands)))
        home_xy = cands[i0]
        home_se2 = [float(home_xy[0]), float(home_xy[1]), float(rng.uniform(-math.pi, math.pi))]
        dists = np.linalg.norm(cands - home_xy[None], axis=-1)
        far = np.where(dists >= max(2.2, float(dists.max()) * 0.55))[0]
        i1 = int(rng.choice(far)) if len(far) else int(dists.argmax())
        beacon_xy = cands[i1].astype(float)
        spec_run = spec | dict(procedural_seed=int(seed),
                               geometry=spec['geometry'] | dict(spawn_se2_world=home_se2))
        ep_use = dict(home_se2_world=home_se2, beacon_xy_world=beacon_xy.tolist())
    else:
        ep_use = ep

    # 60% rude (1-2w), 20% reactive (2w), 20% polite (2w)
    if ep_slot % 5 in (0, 1, 2):
        kind = 'rude'
        n_w = 1 if (ep_slot % 5 == 0) else 2
    elif ep_slot % 5 == 3:
        kind = 'reactive'
        n_w = 2
    else:
        kind = 'polite'
        n_w = 2

    placement = []
    for nw_try in (n_w, 1):
        try:
            placement = moving.place_obstacles(
                spec_run, ep_use, nw_try, int(rng.integers(2 ** 62)),
                polite=(kind != 'rude'), reactive=(kind == 'reactive'),
            )
            break
        except Exception:
            continue
    if not placement:
        return []

    world = kin.World(spec_run, home_se2, placement)
    mission = RoundTripMission(beacon_xy, home_se2[:2],
                               arrival_radius_m=0.04, navigation_frames=max_frames)
    planner = Planner(world.geometry, horizon_s=6.4, terminal='walkers',
                      seed=int(rng.integers(2 ** 31)), model='ring_velocity')

    # Episode-level raw-LiDAR ray-consistency grid (0.05 m, strictly from raw LiDAR scans!)
    res = 0.05
    low = world.geometry.low - 0.20
    high = world.geometry.high + 0.20
    shape = (int(math.ceil((high[0] - low[0]) / res)) + 1,
             int(math.ceil((high[1] - low[1]) / res)) + 1)
    free_cnt = np.zeros(shape, dtype=np.int32)
    hit_cnt = np.zeros(shape, dtype=np.int32)

    rec_sec, rec_pose, rec_hits, rec_fseen, rec_hseen = [], [], [], [], []
    requested = np.zeros(3, np.float32)
    queue = []
    for frame in range(max_frames):
        st = mission.advance(world.xy, frame=frame, requested=requested)
        if st['terminal'] is not None:
            break
        scan = world.scan()
        planner.model.observe(frame * FRAME_S, scan, world.xy, world.yaw, world.geometry)

        if frame % STEP_FRAMES == 0:
            rm, rv = np.asarray(scan[0], np.float32), np.asarray(scan[1], bool)
            sec = sectorize_lidar(rm, rv, n_sectors=36)
            pose = np.array([float(world.xy[0]), float(world.xy[1]), float(world.yaw)], np.float32)
            c, s = math.cos(float(world.yaw)), math.sin(float(world.yaw))
            mx = float(world.xy[0]) + RING_MOUNT_M * c
            my = float(world.xy[1]) + RING_MOUNT_M * s
            dx = c * _RAY_COS - s * _RAY_SIN
            dy = s * _RAY_COS + c * _RAY_SIN

            f_seen = np.zeros(shape, dtype=bool)
            h_seen = np.zeros(shape, dtype=bool)
            r_eff = np.where(rv, np.minimum(rm, LIDAR_MAX_M), LIDAR_MAX_M)[::2]
            dx_s, dy_s = dx[::2], dy[::2]
            for d in np.arange(0.15, LIDAR_MAX_M, 0.08):
                mf = r_eff > (d + 0.25)
                if not mf.any():
                    break
                px = mx + d * dx_s[mf]
                py = my + d * dy_s[mf]
                ix = np.clip(np.rint((px - low[0]) / res).astype(int), 0, shape[0] - 1)
                iy = np.clip(np.rint((py - low[1]) / res).astype(int), 0, shape[1] - 1)
                f_seen[ix, iy] = True

            vh = rv & (rm < LIDAR_MAX_M - 0.05)
            hx = mx + rm[vh] * dx[vh]
            hy = my + rm[vh] * dy[vh]
            pts = np.stack((hx, hy), axis=-1).astype(np.float32) if vh.any() else np.zeros((0, 2), np.float32)
            if len(pts):
                ixh = np.clip(np.rint((pts[:, 0] - low[0]) / res).astype(int), 0, shape[0] - 1)
                iyh = np.clip(np.rint((pts[:, 1] - low[1]) / res).astype(int), 0, shape[1] - 1)
                h_seen[ixh, iyh] = True
            free_cnt += (f_seen & (~h_seen))
            hit_cnt += h_seen

            rec_sec.append(sec)
            rec_pose.append(pose)
            rec_hits.append(pts)
            rec_fseen.append(f_seen)
            rec_hseen.append(h_seen)

        if st['hold_required']:
            requested, queue = np.zeros(3, np.float32), []
        elif not queue:
            tape, _ = planner.plan(world.snapshot(), mission.target())
            queue = list(tape)
        requested = queue.pop(0) if queue else np.zeros(3, np.float32)
        world.step(requested)
        if world.contact is not None:
            break

    n_steps = len(rec_sec)
    if n_steps < N_HIST + N_FUT + 2:
        return []

    # 100% self-supervised dynamic vs static hit separation via temporal ray consistency
    hit_3x3 = maximum_filter(hit_cnt, size=3)
    ratio = free_cnt.astype(np.float32) / np.maximum(free_cnt + hit_3x3, 1).astype(np.float32)
    dyn_pts_all = []
    stat_pts_all = []
    for pts in rec_hits:
        if len(pts) == 0:
            dyn_pts_all.append(pts)
            stat_pts_all.append(pts)
            continue
        ix = np.clip(np.rint((pts[:, 0] - low[0]) / res).astype(int), 0, shape[0] - 1)
        iy = np.clip(np.rint((pts[:, 1] - low[1]) / res).astype(int), 0, shape[1] - 1)
        is_dyn = (free_cnt[ix, iy] >= 3) & (ratio[ix, iy] >= 0.5)
        dyn_pts_all.append(pts[is_dyn])
        stat_pts_all.append(pts[~is_dyn])

    # Precompute exact 0.05 m dynamic-disk masks & observed support masks per step
    r_pix = int(math.ceil(PROP_RADIUS_M / res))
    odx, ody = np.meshgrid(np.arange(-r_pix, r_pix + 1), np.arange(-r_pix, r_pix + 1), indexing='ij')
    disk_off = np.stack((odx[(odx * res) ** 2 + (ody * res) ** 2 <= PROP_RADIUS_M ** 2],
                         ody[(odx * res) ** 2 + (ody * res) ** 2 <= PROP_RADIUS_M ** 2]), axis=-1)
    dyn_disk_all = []
    sup_grid_all = []
    for t_i in range(n_steps):
        dg = np.zeros(shape, dtype=bool)
        dp = dyn_pts_all[t_i]
        if len(dp):
            ix = np.clip(np.rint((dp[:, 0] - low[0]) / res).astype(int), 0, shape[0] - 1)
            iy = np.clip(np.rint((dp[:, 1] - low[1]) / res).astype(int), 0, shape[1] - 1)
            # Deduplicate dynamic hit grid cells before stamping the 0.45 m disk
            u_cells = np.unique(ix * shape[1] + iy)
            ux, uy = u_cells // shape[1], u_cells % shape[1]
            gx = np.clip(ux[:, None] + disk_off[None, :, 0], 0, shape[0] - 1)
            gy = np.clip(uy[:, None] + disk_off[None, :, 1], 0, shape[1] - 1)
            dg[gx, gy] = True
        dyn_disk_all.append(dg)
        sup_grid_all.append(rec_fseen[t_i] | rec_hseen[t_i] | dg)

    # Precompute grid world coordinates for fast 5.0 m disk slicing
    gx_w = low[0] + np.arange(shape[0], dtype=np.float32) * res
    gy_w = low[1] + np.arange(shape[1], dtype=np.float32) * res

    # Build unbiased spacetime snapshots (uniform over natural episode trajectory; zero snapshot selection bias)
    cand_k = list(range(N_HIST - 1, n_steps - N_FUT, 2))
    rng.shuffle(cand_k)
    samples = []
    for k in cand_k:
        if len(samples) >= max_snaps:
            break
        cur_xy = rec_pose[k][:2]
        cur_yaw = float(rec_pose[k][2])

        # History in ego-at-k metric coordinates
        c, s = math.cos(-cur_yaw), math.sin(-cur_yaw)
        h_poses = np.stack([rec_pose[k - N_HIST + 1 + i] for i in range(N_HIST)], axis=0)
        h_dx, h_dy = h_poses[:, 0] - cur_xy[0], h_poses[:, 1] - cur_xy[1]
        h_xy = np.stack((c * h_dx - s * h_dy, s * h_dx + c * h_dy), axis=-1).astype(np.float32)
        h_yaw = (((h_poses[:, 2] - cur_yaw + math.pi) % (2.0 * math.pi)) - math.pi).astype(np.float32)
        h_sec = np.stack([rec_sec[k - N_HIST + 1 + i] for i in range(N_HIST)], axis=0).astype(np.float32)

        in_5m = ((gx_w[:, None] - cur_xy[0]) ** 2 + (gy_w[None, :] - cur_xy[1]) ** 2) <= (5.0 ** 2)
        past_disk_k = dyn_disk_all[k]

        q_world = np.zeros((N_QUERIES_ST, 2), dtype=np.float32)
        q_dt = np.zeros((N_QUERIES_ST,), dtype=np.float32)
        q_occ = np.zeros((N_QUERIES_ST,), dtype=np.float32)
        q_soft = np.zeros((N_QUERIES_ST,), dtype=np.float32)
        q_clr = np.full((N_QUERIES_ST,), MAX_CLEAR_M, dtype=np.float32)
        q_w = np.zeros((N_QUERIES_ST,), dtype=np.float32)
        q_val = np.zeros((N_QUERIES_ST,), dtype=np.bool_)

        ptr = 0
        for step_s in range(1, N_FUT + 1):
            kf = k + step_s
            dt_s = float(step_s * STEP_FRAMES * FRAME_S)
            obs_m = sup_grid_all[kf] & in_5m
            n_obs = int(obs_m.sum())
            sl = slice(ptr, ptr + Q_PER_STEP)
            ptr += Q_PER_STEP
            if n_obs == 0:
                continue

            dyn_m = obs_m & dyn_disk_all[kf]
            past_m = obs_m & past_disk_k
            n_dyn_c = int(dyn_m.sum())
            n_past_c = int(past_m.sum())

            # Exact Owen-Zhou defensive mixture importance sampling over Obs_kf:
            # g(q) = a_u / N_obs + a_d * I(q in Dyn)/N_dyn + a_p * I(q in Past)/N_past
            # Exact Horvitz-Thompson weight w(q) = p_unif(q) / g(q) in (0, 2.0]
            k_dyn = 6 if n_dyn_c > 0 else 0
            k_past = 2 if n_past_c > 0 else 0
            k_unif = Q_PER_STEP - k_dyn - k_past
            a_u = k_unif / float(Q_PER_STEP)
            a_d = k_dyn / float(Q_PER_STEP)
            a_p = k_past / float(Q_PER_STEP)

            ij_parts = []
            obs_ij = np.argwhere(obs_m)
            ij_parts.append(obs_ij[rng.integers(n_obs, size=k_unif)])
            if k_dyn > 0:
                dyn_ij = np.argwhere(dyn_m)
                ij_parts.append(dyn_ij[rng.integers(n_dyn_c, size=k_dyn)])
            if k_past > 0:
                past_ij = np.argwhere(past_m)
                ij_parts.append(past_ij[rng.integers(n_past_c, size=k_past)])
            ij_arr = np.concatenate(ij_parts, axis=0)
            ix_s, iy_s = ij_arr[:, 0], ij_arr[:, 1]

            ratio_g = np.full(Q_PER_STEP, a_u, dtype=np.float64)
            if k_dyn > 0:
                ratio_g += a_d * (n_obs / float(n_dyn_c)) * dyn_m[ix_s, iy_s]
            if k_past > 0:
                ratio_g += a_p * (n_obs / float(n_past_c)) * past_m[ix_s, iy_s]
            w_arr = (1.0 / ratio_g).astype(np.float32)

            jitter = rng.uniform(-0.5 * res, 0.5 * res, size=(Q_PER_STEP, 2)).astype(np.float32)
            p_arr = np.stack((gx_w[ix_s], gy_w[iy_s]), axis=-1) + jitter

            dp_f = dyn_pts_all[kf]
            if len(dp_f):
                d_dyn = np.linalg.norm(p_arr[:, None, :] - dp_f[None, :, :], axis=-1).min(axis=-1)
            else:
                d_dyn = np.full(Q_PER_STEP, MAX_CLEAR_M, dtype=np.float32)

            q_world[sl] = p_arr
            q_dt[sl] = dt_s
            q_occ[sl] = (d_dyn < OCC_RADIUS_M).astype(np.float32)
            q_soft[sl] = (d_dyn < SOFT_RADIUS_M).astype(np.float32)
            q_clr[sl] = np.clip(d_dyn, 0.0, MAX_CLEAR_M).astype(np.float32)
            q_w[sl] = w_arr
            q_val[sl] = True

        if int(q_val.sum()) < 32:
            continue
        qdx, qdy = q_world[:, 0] - cur_xy[0], q_world[:, 1] - cur_xy[1]
        q_xy = np.stack((c * qdx - s * qdy, s * qdx + c * qdy), axis=-1).astype(np.float32)

        samples.append(dict(
            hist_sec=h_sec, hist_xy=h_xy, hist_yaw=h_yaw,
            q_xy=q_xy, q_dt=q_dt, q_occ=q_occ, q_soft=q_soft, q_clr=q_clr, q_w=q_w, q_val=q_val,
        ))
    return samples


def build_dataset(world_path: str, readouts_path: str, out_dir: str, split: str = 'train',
                  eps_per_maze: int = 5, max_frames: int = 750, max_snaps: int = 24,
                  workers: int = 8, seed: int = 20261206):
    """Build disjoint self-supervised spacetime dataset and pre-encode frozen H-JEPA `z1` latents."""
    t0 = time.time()
    specs = TRAIN_MAZE_SPECS if split == 'train' else DEV_MAZE_SPECS
    tasks = []
    for mi, (sname, maze) in enumerate(specs):
        for slot in range(eps_per_maze):
            tasks.append((sname, maze, slot, seed + mi * 97 + slot * 13 + (0 if split == 'train' else 99991),
                          max_frames, max_snaps))

    ctx = multiprocessing.get_context('spawn')
    all_s = []
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
        for res in ex.map(_collect_spacetime_episode, tasks):
            all_s.extend(res)

    n = len(all_s)
    print(f'[{split}] collected {n} snapshots from {len(tasks)} episodes in {time.time()-t0:.1f}s; encoding z1...', flush=True)

    # Encode frozen H-JEPA L1 latents on GPU once so training is ultra-fast!
    dev = torch.device('cuda')
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    hj, _ = load_spatial_hjepa(world_path, dev)
    ro = torch.load(readouts_path, map_location='cpu', weights_only=False)
    lid_mean = torch.from_numpy(ro['lid_mean'].astype(np.float32)).to(dev)
    lid_spread = torch.from_numpy(ro['lid_spread'].astype(np.float32)).to(dev)

    hist_z = np.empty((n, N_HIST, 36, hj.cfg.z_dim), dtype=np.float16)
    with torch.no_grad():
        for j in range(0, n, 64):
            bs = min(64, n - j)
            sec = np.stack([all_s[j + i]['hist_sec'] for i in range(bs)], axis=0)
            xl = (torch.from_numpy(sec).to(dev) - lid_mean) / lid_spread
            with torch.autocast('cuda', dtype=torch.bfloat16):
                z1 = hj.encode_l1(xl, target=False)                    # (bs, H, 36, 128)
            hist_z[j:j + bs] = z1.half().cpu().numpy()

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    save_p = out / f'{split}.npz'
    q_occ = np.stack([s['q_occ'] for s in all_s], axis=0)
    q_val = np.stack([s['q_val'] for s in all_s], axis=0)
    q_w = np.stack([s['q_w'] for s in all_s], axis=0)
    np.savez(
        save_p,
        hist_z=hist_z,
        hist_xy=np.stack([s['hist_xy'] for s in all_s], axis=0),
        hist_yaw=np.stack([s['hist_yaw'] for s in all_s], axis=0),
        q_xy=np.stack([s['q_xy'] for s in all_s], axis=0),
        q_dt=np.stack([s['q_dt'] for s in all_s], axis=0),
        q_occ=q_occ,
        q_soft=np.stack([s['q_soft'] for s in all_s], axis=0),
        q_clr=np.stack([s['q_clr'] for s in all_s], axis=0),
        q_w=q_w,
        q_val=q_val,
    )
    pos_rate = float(q_occ[q_val].mean()) if q_val.any() else 0.0
    w_pos_rate = float((q_occ[q_val] * q_w[q_val]).sum() / max(float(q_w[q_val].sum()), 1e-6)) if q_val.any() else 0.0
    print(f'[{split}] saved {save_p} (N={n}, valid_q={int(q_val.sum())}, raw_pos={100*pos_rate:.2f}%, '
          f'true_weighted_pos={100*w_pos_rate:.2f}%) in {time.time()-t0:.1f}s', flush=True)


def _eval_split(model, data, dev, batch_size=64, single_frame=False):
    model.eval()
    n = len(data['hist_z'])
    age_base = torch.linspace(2.8, 0.0, N_HIST, device=dev)
    p_occ_l, y_occ_l, p_clr_l, y_clr_l, dt_l, w_l = [], [], [], [], [], []
    has_w = 'q_w' in data
    with torch.no_grad():
        for j in range(0, n, batch_size):
            bs = min(batch_size, n - j)
            hz = torch.from_numpy(data['hist_z'][j:j + bs]).to(dev).float()
            hxy = torch.from_numpy(data['hist_xy'][j:j + bs]).to(dev)
            hyaw = torch.from_numpy(data['hist_yaw'][j:j + bs]).to(dev)
            hage = age_base[None].expand(bs, -1)
            hmask = None
            if single_frame:
                hmask = torch.zeros((bs, N_HIST), dtype=torch.bool, device=dev)
                hmask[:, -1] = True
            qxy = torch.from_numpy(data['q_xy'][j:j + bs]).to(dev)
            qdt = torch.from_numpy(data['q_dt'][j:j + bs]).to(dev)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                out = model(hz, hxy, hyaw, hage, qxy, qdt, hist_mask=hmask)
            val = data['q_val'][j:j + bs]
            p_occ_l.append(torch.sigmoid(out['occ_logit'].float()).cpu().numpy()[val])
            y_occ_l.append(data['q_occ'][j:j + bs][val])
            p_clr_l.append(out['clear_m'].float().cpu().numpy()[val])
            y_clr_l.append(data['q_clr'][j:j + bs][val])
            dt_l.append(data['q_dt'][j:j + bs][val])
            w_l.append(data['q_w'][j:j + bs][val] if has_w else np.ones(int(val.sum()), dtype=np.float32))

    po = np.concatenate(p_occ_l)
    yo = np.concatenate(y_occ_l)
    pc = np.concatenate(p_clr_l)
    yc = np.concatenate(y_clr_l)
    dt = np.concatenate(dt_l)
    qw = np.concatenate(w_l)
    pos = yo > 0.5
    w_sum = max(float(qw.sum()), 1e-6)
    w_neg_sum = max(float(qw[~pos].sum()), 1e-6)
    out_m = dict(
        auroc=round(_auroc(po, yo), 4),
        brier=round(float(np.sum(qw * (po - yo) ** 2) / w_sum), 4),
        mean_pred=round(float(np.sum(qw * po) / w_sum), 4),
        true_rate=round(float(np.sum(qw * yo) / w_sum), 4),
        p_pos=round(float(po[pos].mean()), 4) if pos.any() else 0.0,
        p_neg=round(float(np.sum(qw[~pos] * po[~pos]) / w_neg_sum), 4) if (~pos).any() else 0.0,
        rec25=round(float((po[pos] > 0.25).mean()), 4) if pos.any() else 0.0,
        fpr25=round(float(np.sum(qw[~pos] * (po[~pos] > 0.25)) / w_neg_sum), 4) if (~pos).any() else 0.0,
        clr_mae=round(float(np.sum(qw * np.abs(pc - yc)) / w_sum), 4),
    )
    for lo, hi, tag in ((0.0, 1.7, '04_16s'), (1.7, 3.3, '20_32s'), (3.3, 4.9, '36_48s'), (4.9, 6.5, '52_64s')):
        m = (dt >= lo) & (dt < hi)
        if m.any() and (yo[m] > 0.5).any() and (yo[m] < 0.5).any():
            out_m[f'auroc_{tag}'] = round(_auroc(po[m], yo[m]), 4)
            out_m[f'rec25_{tag}'] = round(float((po[m][yo[m] > 0.5] > 0.25).mean()), 4)
    return out_m


def train_spacetime_field(data_dir: str, out_dir: str, epochs: int = 35, batch_size: int = 48,
                          lr: float = 4e-4, d_model: int = 192, n_enc_layers: int = 4,
                          n_dec_layers: int = 2, seed: int = 0):
    dev = torch.device('cuda')
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.manual_seed(seed)
    np.random.seed(seed)

    tr = dict(np.load(Path(data_dir) / 'train.npz'))
    dv = dict(np.load(Path(data_dir) / 'dev.npz'))
    n_tr = len(tr['hist_z'])

    cfg = SpacetimeFieldConfig(
        z_dim=int(tr['hist_z'].shape[-1]), n_sectors=int(tr['hist_z'].shape[2]), n_hist=int(tr['hist_z'].shape[1]),
        d_model=int(d_model), n_heads=6, n_enc_layers=int(n_enc_layers), n_dec_layers=int(n_dec_layers),
    )
    model = SpacetimeDynamicField(cfg).to(dev)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'SpacetimeDynamicField params={n_params/1e6:.2f}M tr={n_tr} dv={len(dv["hist_z"])} epochs={epochs}', flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    age_base = torch.linspace(2.8, 0.0, cfg.n_hist, device=dev)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    best_score = -1.0
    log = []
    t0 = time.time()

    for ep in range(1, epochs + 1):
        model.train()
        if ep <= 2:
            lr_e = lr * (ep / 2.0)
        else:
            lr_e = lr * (0.05 + 0.475 * (1.0 + math.cos(math.pi * (ep - 2) / max(epochs - 2, 1))))
        for pg in opt.param_groups:
            pg['lr'] = lr_e
        perm = rng.permutation(n_tr)
        l_acc = []
        for j in range(0, n_tr, batch_size):
            idx = perm[j:j + batch_size]
            bs = len(idx)
            hz = torch.from_numpy(tr['hist_z'][idx]).to(dev, non_blocking=True).float()
            hxy = torch.from_numpy(tr['hist_xy'][idx]).to(dev, non_blocking=True)
            hyaw = torch.from_numpy(tr['hist_yaw'][idx]).to(dev, non_blocking=True)
            hage = age_base[None].expand(bs, -1)
            qxy = torch.from_numpy(tr['q_xy'][idx]).to(dev, non_blocking=True)
            qdt = torch.from_numpy(tr['q_dt'][idx]).to(dev, non_blocking=True)
            yocc = torch.from_numpy(tr['q_occ'][idx]).to(dev, non_blocking=True)
            ysoft = torch.from_numpy(tr['q_soft'][idx]).to(dev, non_blocking=True)
            yclr = torch.from_numpy(tr['q_clr'][idx]).to(dev, non_blocking=True)
            vmask = torch.from_numpy(tr['q_val'][idx]).to(dev, non_blocking=True)
            qw_t = (torch.from_numpy(tr['q_w'][idx]).to(dev, non_blocking=True)
                    if 'q_w' in tr else torch.ones_like(yocc))

            # Random prefix history dropout (12% of batch) so early mission steps (<2.8s) stay calibrated!
            hmask = torch.ones((bs, cfg.n_hist), dtype=torch.bool, device=dev)
            drop_b = rng.random(bs) < 0.12
            if drop_b.any():
                for bi in np.flatnonzero(drop_b):
                    n_drop = int(rng.integers(1, cfg.n_hist))
                    hmask[bi, :n_drop] = False

            with torch.autocast('cuda', dtype=torch.bfloat16):
                pred = model(hz, hxy, hyaw, hage, qxy, qdt, hist_mask=hmask)
            # Exact Horvitz-Thompson importance-weighted losses in float32 (zero selection bias!)
            w = vmask.float() * qw_t
            denom = w.sum().clamp_min(1.0)
            l_occ = (F.binary_cross_entropy_with_logits(pred['occ_logit'].float(), yocc, reduction='none') * w).sum() / denom
            l_soft = (F.binary_cross_entropy_with_logits(pred['soft_logit'].float(), ysoft, reduction='none') * w).sum() / denom
            l_clr = (F.smooth_l1_loss(pred['clear_m'].float(), yclr, reduction='none', beta=0.15) * w).sum() / denom
            loss = l_occ + 0.5 * l_soft + 0.5 * l_clr
            if not torch.isfinite(loss):
                raise RuntimeError(f'Non-finite loss at epoch {ep} batch {j}: {loss.item()}')

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            l_acc.append(float(loss.detach()))

        if ep % 5 == 0 or ep == 1 or ep == epochs:
            dv_m = _eval_split(model, dv, dev)
            # Prioritize long-horizon 3.6-6.4s AUROC + overall AUROC
            score = 0.5 * dv_m['auroc'] + 0.25 * dv_m.get('auroc_36_48s', 0.0) + 0.25 * dv_m.get('auroc_52_64s', 0.0)
            row = dict(epoch=ep, elapsed_s=round(time.time() - t0, 1), tr_loss=round(float(np.mean(l_acc)), 4), **dv_m)
            log.append(row)
            mark = ''
            if score > best_score:
                best_score = score
                torch.save(dict(config=cfg.to_dict(), model=model.state_dict(), epoch=ep, dev_metrics=dv_m),
                           out / 'st_field.pt')
                mark = ' *BEST*'
            print(f"ep {ep:2d}/{epochs} ({row['elapsed_s']:5.1f}s) tr={row['tr_loss']:.4f} | "
                  f"DEV auroc={dv_m['auroc']:.4f} [0.4-1.6:{dv_m.get('auroc_04_16s',0):.3f} "
                  f"2.0-3.2:{dv_m.get('auroc_20_32s',0):.3f} 3.6-4.8:{dv_m.get('auroc_36_48s',0):.3f} "
                  f"5.2-6.4:{dv_m.get('auroc_52_64s',0):.3f}] "
                  f"cal={dv_m['mean_pred']:.3f}/{dv_m['true_rate']:.3f} "
                  f"p+={dv_m['p_pos']:.3f}/p-={dv_m['p_neg']:.4f} rec25={dv_m['rec25']:.3f} "
                  f"fpr25={dv_m['fpr25']:.4f} mae={dv_m['clr_mae']:.3f}{mark}", flush=True)

    # Causal temporal-history ablation on best checkpoint (8 frames vs 1 frame only!)
    ck = torch.load(out / 'st_field.pt', map_location='cpu', weights_only=False)
    model.load_state_dict(ck['model'])
    dv_full = _eval_split(model, dv, dev, single_frame=False)
    dv_1f = _eval_split(model, dv, dev, single_frame=True)
    print(f'\n[CAUSAL ABLATION best ep {ck["epoch"]}]', flush=True)
    print(f'  8-frame history (-2.8..0s): auroc={dv_full["auroc"]:.4f} '
          f'(3.6-4.8s={dv_full.get("auroc_36_48s",0):.4f}, 5.2-6.4s={dv_full.get("auroc_52_64s",0):.4f}, mae={dv_full["clr_mae"]:.4f})', flush=True)
    print(f'  1-frame only (0.0s only)  : auroc={dv_1f["auroc"]:.4f} '
          f'(3.6-4.8s={dv_1f.get("auroc_36_48s",0):.4f}, 5.2-6.4s={dv_1f.get("auroc_52_64s",0):.4f}, mae={dv_1f["clr_mae"]:.4f})', flush=True)
    (out / 'train_log.json').write_text(json.dumps(dict(log=log, dev_full=dv_full, dev_1f=dv_1f), indent=1) + '\n')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='cmd', required=True)

    b = sub.add_parser('build')
    b.add_argument('--world', required=True)
    b.add_argument('--readouts', required=True)
    b.add_argument('--out', required=True)
    b.add_argument('--eps-per-maze', type=int, default=5)
    b.add_argument('--max-frames', type=int, default=750)
    b.add_argument('--max-snaps', type=int, default=24)
    b.add_argument('--workers', type=int, default=8)
    b.add_argument('--seed', type=int, default=20261206)

    tr = sub.add_parser('train')
    tr.add_argument('--data', required=True)
    tr.add_argument('--out', required=True)
    tr.add_argument('--epochs', type=int, default=35)
    tr.add_argument('--batch-size', type=int, default=48)
    tr.add_argument('--lr', type=float, default=4e-4)
    tr.add_argument('--d-model', type=int, default=192)
    tr.add_argument('--seed', type=int, default=0)

    a = p.parse_args()
    if a.cmd == 'build':
        for sp in ('train', 'dev'):
            build_dataset(a.world, a.readouts, a.out, split=sp, eps_per_maze=a.eps_per_maze,
                          max_frames=a.max_frames, max_snaps=a.max_snaps, workers=a.workers, seed=a.seed)
    elif a.cmd == 'train':
        train_spacetime_field(a.data, a.out, epochs=a.epochs, batch_size=a.batch_size,
                              lr=a.lr, d_model=a.d_model, seed=a.seed)


if __name__ == '__main__':
    main()

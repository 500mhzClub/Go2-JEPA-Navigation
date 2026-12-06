"""100% Pure Self-Supervised Training Pipeline for `PoseAlignedJEPA` and Frozen-JEPA Readouts.

Four clean, modular commands (strict custody: `TRAIN_MAZE_SPECS` = 152 mazes, `DEV_MAZE_SPECS` = 16 mazes,
zero overlap with held-out `validation 20-29`):
1. `build`: Collect raw 720-ray (0.5-deg) LiDAR + odometry trajectories at 0.3 s cadence plus
   100% self-supervised temporal ray-consistency static/dynamic hits (zero floorplan, zero walker labels).
2. `train-jepa`: Pretrain `PoseAlignedJEPA` strictly in latent space (Smooth-L1 + cosine + top-K +
   SIGReg, EMA target encoder) using ONLY raw LiDAR + odometry — zero task labels, zero reconstruction.
3. `train-static`: Freeze `PoseAlignedJEPA` and train `FrozenJEPAStaticReadout` strictly on frozen
   episodic JEPA latents `z` to predict continuous metric static wall clearance `d_stat(x, y)`.
4. `train-dynamic`: Freeze `PoseAlignedJEPA` (`E_theta` and `P_phi`) and train `FrozenJEPADynamicReadout`
   strictly on frozen `(z_t, z_hat_{t+dt})` with exact Owen-Zhou Horvitz-Thompson importance weighting.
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
from scipy.spatial import cKDTree
import torch
import torch.nn.functional as F

from go2nav.models.mm_spatial_jepa import LIDAR_MAX_M, LIDAR_RAYS
from go2nav.models.pose_aligned_jepa import (
    FrozenDynamicReadoutConfig,
    FrozenJEPADynamicReadout,
    FrozenJEPAStaticReadout,
    FrozenStaticReadoutConfig,
    PoseAlignedJEPA,
    PoseAlignedJEPAConfig,
)
from go2nav.planning.sampling import FRAME_S, RING_MOUNT_M
from go2nav.training.go2_episodic_memory import DEV_MAZE_SPECS, TRAIN_MAZE_SPECS
from go2nav.training.go2_mm_jepa import _auroc

_RAY_AZ = np.linspace(-np.pi, np.pi, LIDAR_RAYS, endpoint=False, dtype=np.float32)
_RAY_COS = np.cos(_RAY_AZ)
_RAY_SIN = np.sin(_RAY_AZ)

CADENCE_FRAMES = 3                                     # 0.3 s per step
CADENCE_S = CADENCE_FRAMES * FRAME_S                   # 0.3 s
N_HIST = 8                                             # 8 frames x 0.3 s = -2.1 .. 0.0 s
FUT_STEPS = (1, 2, 3, 5, 8, 12, 16, 21)                # 0.3, 0.6, 0.9, 1.5, 2.4, 3.6, 4.8, 6.3 s
FUT_DT_S = tuple(round(s * CADENCE_S, 2) for s in FUT_STEPS)
MAX_FUT_STEP = FUT_STEPS[-1]                           # 21 steps = 6.3 s

OCC_RADIUS_M = 0.30
SOFT_RADIUS_M = 0.44
PROP_RADIUS_M = 0.45
MAX_DYN_CLEAR_M = 3.0
MAX_STAT_CLEAR_M = 1.5
WALL_INTERIOR_M = 0.18
N_MEM_STAT = 8
Q_STAT = 256
Q_DYN_PER_H = 24                                       # 8 horizons x 24 = 192 importance-weighted queries


def select_spatial_keyframes(kf_poses, cur_xy: np.ndarray, n_mem: int = N_MEM_STAT):
    """Select up to `n_mem` spatially diverse nearby keyframes (always including latest scan at slot 0)."""
    n_kf = len(kf_poses)
    if n_kf == 0:
        return []
    if n_kf <= n_mem:
        return [n_kf - 1] + list(range(n_kf - 1))
    poses = np.asarray(kf_poses, dtype=np.float32)[:, :2]
    d_cur = np.linalg.norm(poses - cur_xy[None], axis=-1)
    chosen = [n_kf - 1]
    pool = [int(i) for i in np.argsort(d_cur) if d_cur[i] < 4.5 and i != n_kf - 1]
    if not pool:
        pool = [int(i) for i in np.argsort(d_cur) if i != n_kf - 1]
    while len(chosen) < n_mem and pool:
        if len(chosen) < 3:
            chosen.append(pool.pop(0))
        else:
            c_xy = poses[chosen]
            p_xy = poses[pool]
            min_d = np.linalg.norm(p_xy[:, None, :] - c_xy[None, :, :], axis=-1).min(axis=-1)
            chosen.append(pool.pop(int(np.argmax(min_d))))
    return chosen


def _collect_episode(args):
    """Worker: run one kinematic episode and extract raw LiDAR trajectories + self-supervised labels."""
    set_name, maze, ep_slot, seed, max_frames, max_stat_snaps, max_dyn_snaps = args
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
            return None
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
        return None

    world = kin.World(spec_run, home_se2, placement)
    mission = RoundTripMission(beacon_xy, home_se2[:2],
                               arrival_radius_m=0.04, navigation_frames=max_frames)
    planner = Planner(world.geometry, horizon_s=6.4, terminal='walkers',
                      seed=int(rng.integers(2 ** 31)), model='ring_velocity')

    res = 0.05
    low = world.geometry.low - 0.25
    high = world.geometry.high + 0.25
    shape = (int(math.ceil((high[0] - low[0]) / res)) + 1,
             int(math.ceil((high[1] - low[1]) / res)) + 1)
    free_cnt = np.zeros(shape, dtype=np.int32)
    hit_cnt = np.zeros(shape, dtype=np.int32)

    rec_r, rec_v, rec_pose, rec_hits, rec_fseen, rec_hseen = [], [], [], [], [], []
    kf_idx = []
    snap_kf_len = []
    requested = np.zeros(3, np.float32)
    queue = []

    for frame in range(max_frames):
        st = mission.advance(world.xy, frame=frame, requested=requested)
        if st['terminal'] is not None:
            break
        scan = world.scan()
        planner.model.observe(frame * FRAME_S, scan, world.xy, world.yaw, world.geometry)

        if frame % CADENCE_FRAMES == 0:
            rm = np.asarray(scan[0], np.float32)
            rv = np.asarray(scan[1], bool)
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
            for d in np.arange(0.10, LIDAR_MAX_M, 0.06):
                mf = r_eff > (d + 0.14)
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

            step_i = len(rec_pose)
            add_kf = len(kf_idx) == 0
            if not add_kf:
                d_min = min(math.hypot(pose[0] - rec_pose[j][0], pose[1] - rec_pose[j][1]) for j in kf_idx)
                a_min = min(abs(((pose[2] - rec_pose[j][2] + math.pi) % (2.0 * math.pi)) - math.pi)
                            for j in kf_idx[-4:])
                add_kf = (d_min >= 0.35) or (a_min >= 0.40)
            if add_kf:
                kf_idx.append(step_i)

            rec_r.append(rm)
            rec_v.append(rv)
            rec_pose.append(pose)
            rec_hits.append(pts)
            rec_fseen.append(f_seen)
            rec_hseen.append(h_seen)
            snap_kf_len.append(len(kf_idx))

        if st['hold_required']:
            requested, queue = np.zeros(3, np.float32), []
        elif not queue:
            tape, _ = planner.plan(world.snapshot(), mission.target())
            queue = list(tape)
        requested = queue.pop(0) if queue else np.zeros(3, np.float32)
        world.step(requested)
        if world.contact is not None:
            break

    n_steps = len(rec_pose)
    if n_steps < N_HIST + MAX_FUT_STEP + 2:
        return None

    # 100% self-supervised static vs. dynamic hit separation via temporal raw-LiDAR ray consistency
    hit_3x3 = maximum_filter(hit_cnt, size=3)
    ratio = free_cnt.astype(np.float32) / np.maximum(free_cnt + hit_3x3, 1).astype(np.float32)
    dyn_pts_all, stat_pts_list = [], []
    for pts in rec_hits:
        if len(pts) == 0:
            dyn_pts_all.append(pts)
            continue
        ix = np.clip(np.rint((pts[:, 0] - low[0]) / res).astype(int), 0, shape[0] - 1)
        iy = np.clip(np.rint((pts[:, 1] - low[1]) / res).astype(int), 0, shape[1] - 1)
        is_dyn = (free_cnt[ix, iy] >= 3) & (ratio[ix, iy] >= 0.5)
        dyn_pts_all.append(pts[is_dyn])
        if (~is_dyn).any():
            stat_pts_list.append(pts[~is_dyn])
    if not stat_pts_list:
        return None

    # Static KDTree on deduplicated 2 cm static hits
    stat_pts_all = np.concatenate(stat_pts_list, axis=0)
    q2 = np.rint(stat_pts_all / 0.02).astype(np.int32)
    _, u_idx = np.unique(q2[:, 0] * 100000 + q2[:, 1], return_index=True)
    tree_stat = cKDTree(stat_pts_all[u_idx])

    gx_w = low[0] + np.arange(shape[0], dtype=np.float32) * res
    gy_w = low[1] + np.arange(shape[1], dtype=np.float32) * res
    xx, yy = np.meshgrid(gx_w, gy_w, indexing='ij')
    grid_d_stat = tree_stat.query(np.stack((xx, yy), axis=-1).reshape(-1, 2), k=1)[0].reshape(shape).astype(np.float32)
    confirmed_free = (free_cnt >= 2)
    wall_interior = (~confirmed_free) & (grid_d_stat <= WALL_INTERIOR_M)

    # 1. Static readout snapshots (storing step indices into episode trajectory -> zero duplicated scans!)
    stat_snaps = []
    cand_s = list(range(2, n_steps, 3))
    rng.shuffle(cand_s)
    for k in cand_s:
        if len(stat_snaps) >= max_stat_snaps:
            break
        cur_xy = rec_pose[k][:2]
        cur_yaw = float(rec_pose[k][2])
        c, s = math.cos(-cur_yaw), math.sin(-cur_yaw)
        avail_idx = list(kf_idx[:snap_kf_len[k]])
        if not avail_idx or avail_idx[-1] != k:
            avail_idx.append(k)
        avail_poses = [rec_pose[j] for j in avail_idx]
        sel_local = select_spatial_keyframes(avail_poses, cur_xy, n_mem=N_MEM_STAT)
        mem_steps = np.zeros((N_MEM_STAT,), dtype=np.int32)
        mem_xy = np.zeros((N_MEM_STAT, 2), dtype=np.float32)
        mem_yaw = np.zeros((N_MEM_STAT,), dtype=np.float32)
        mem_mask = np.zeros((N_MEM_STAT,), dtype=np.bool_)
        for mi, sl_i in enumerate(sel_local):
            st_j = avail_idx[sl_i]
            mem_steps[mi] = st_j
            px, py, pyaw = rec_pose[st_j]
            dx, dy = float(px) - float(cur_xy[0]), float(py) - float(cur_xy[1])
            mem_xy[mi] = (c * dx - s * dy, s * dx + c * dy)
            mem_yaw[mi] = (((float(pyaw) - cur_yaw + math.pi) % (2.0 * math.pi)) - math.pi)
            mem_mask[mi] = True

        in_rad = ((xx - cur_xy[0]) ** 2 + (yy - cur_xy[1]) ** 2) <= (3.2 ** 2)
        ij_free = np.argwhere(confirmed_free & in_rad)
        ij_near = np.argwhere(confirmed_free & in_rad & (grid_d_stat <= 0.35))
        ij_wall = np.argwhere(wall_interior & in_rad)
        if len(ij_free) < 32 or len(ij_wall) < 16:
            continue
        n_near = 96 if len(ij_near) >= 16 else 0
        n_wall = 80
        n_free = Q_STAT - n_near - n_wall
        parts = [ij_free[rng.integers(len(ij_free), size=n_free)],
                 ij_wall[rng.integers(len(ij_wall), size=n_wall)]]
        if n_near > 0:
            parts.append(ij_near[rng.integers(len(ij_near), size=n_near)])
        ij_q = np.concatenate(parts, axis=0)
        q_world = np.stack((gx_w[ij_q[:, 0]], gy_w[ij_q[:, 1]]), axis=-1) + rng.uniform(-0.5 * res, 0.5 * res, size=(Q_STAT, 2)).astype(np.float32)
        d_raw = tree_stat.query(q_world, k=1)[0]
        is_w = (~confirmed_free[ij_q[:, 0], ij_q[:, 1]])
        q_clr = np.where(is_w, 0.0, np.clip(d_raw, 0.0, MAX_STAT_CLEAR_M)).astype(np.float32)
        q_wall = (is_w | (q_clr < 0.08)).astype(np.float32)
        qdx, qdy = q_world[:, 0] - cur_xy[0], q_world[:, 1] - cur_xy[1]
        q_xy = np.stack((c * qdx - s * qdy, s * qdx + c * qdy), axis=-1).astype(np.float32)
        stat_snaps.append(dict(
            mem_steps=mem_steps, mem_xy=mem_xy, mem_yaw=mem_yaw, mem_mask=mem_mask,
            q_xy=q_xy, q_clr=q_clr, q_wall=q_wall,
        ))

    # 2. Dynamic readout snapshots with exact Owen-Zhou defensive mixture Horvitz-Thompson weights
    r_pix = int(math.ceil(PROP_RADIUS_M / res))
    odx, ody = np.meshgrid(np.arange(-r_pix, r_pix + 1), np.arange(-r_pix, r_pix + 1), indexing='ij')
    disk_off = np.stack((odx[(odx * res) ** 2 + (ody * res) ** 2 <= PROP_RADIUS_M ** 2],
                         ody[(odx * res) ** 2 + (ody * res) ** 2 <= PROP_RADIUS_M ** 2]), axis=-1)
    dyn_disk_all, sup_grid_all = [], []
    for t_i in range(n_steps):
        dg = np.zeros(shape, dtype=bool)
        dp = dyn_pts_all[t_i]
        if len(dp):
            ix = np.clip(np.rint((dp[:, 0] - low[0]) / res).astype(int), 0, shape[0] - 1)
            iy = np.clip(np.rint((dp[:, 1] - low[1]) / res).astype(int), 0, shape[1] - 1)
            u_c = np.unique(ix * shape[1] + iy)
            ux, uy = u_c // shape[1], u_c % shape[1]
            gx = np.clip(ux[:, None] + disk_off[None, :, 0], 0, shape[0] - 1)
            gy = np.clip(uy[:, None] + disk_off[None, :, 1], 0, shape[1] - 1)
            dg[gx, gy] = True
        dyn_disk_all.append(dg)
        sup_grid_all.append(rec_fseen[t_i] | rec_hseen[t_i] | dg)

    dyn_snaps = []
    cand_d = list(range(N_HIST - 1, n_steps - MAX_FUT_STEP, 3))
    rng.shuffle(cand_d)
    n_h = len(FUT_STEPS)
    for k in cand_d:
        if len(dyn_snaps) >= max_dyn_snaps:
            break
        cur_xy = rec_pose[k][:2]
        cur_yaw = float(rec_pose[k][2])
        c, s = math.cos(-cur_yaw), math.sin(-cur_yaw)
        in_5m = ((xx - cur_xy[0]) ** 2 + (yy - cur_xy[1]) ** 2) <= (5.0 ** 2)
        past_disk_k = dyn_disk_all[k]

        q_xy = np.zeros((n_h, Q_DYN_PER_H, 2), dtype=np.float32)
        q_occ = np.zeros((n_h, Q_DYN_PER_H), dtype=np.float32)
        q_soft = np.zeros((n_h, Q_DYN_PER_H), dtype=np.float32)
        q_clr = np.full((n_h, Q_DYN_PER_H), MAX_DYN_CLEAR_M, dtype=np.float32)
        q_w = np.zeros((n_h, Q_DYN_PER_H), dtype=np.float32)
        q_val = np.zeros((n_h, Q_DYN_PER_H), dtype=np.bool_)

        for hi, f_step in enumerate(FUT_STEPS):
            kf = k + f_step
            obs_m = sup_grid_all[kf] & in_5m
            n_obs = int(obs_m.sum())
            if n_obs == 0:
                continue
            dyn_m = obs_m & dyn_disk_all[kf]
            past_m = obs_m & past_disk_k
            n_dyn_c, n_past_c = int(dyn_m.sum()), int(past_m.sum())
            k_dyn = 8 if n_dyn_c > 0 else 0
            k_past = 4 if n_past_c > 0 else 0
            k_unif = Q_DYN_PER_H - k_dyn - k_past
            a_u, a_d, a_p = k_unif / float(Q_DYN_PER_H), k_dyn / float(Q_DYN_PER_H), k_past / float(Q_DYN_PER_H)

            obs_ij = np.argwhere(obs_m)
            ij_parts = [obs_ij[rng.integers(n_obs, size=k_unif)]]
            if k_dyn > 0:
                ij_parts.append(np.argwhere(dyn_m)[rng.integers(n_dyn_c, size=k_dyn)])
            if k_past > 0:
                ij_parts.append(np.argwhere(past_m)[rng.integers(n_past_c, size=k_past)])
            ij_arr = np.concatenate(ij_parts, axis=0)
            ix_s, iy_s = ij_arr[:, 0], ij_arr[:, 1]

            ratio_g = np.full(Q_DYN_PER_H, a_u, dtype=np.float64)
            if k_dyn > 0:
                ratio_g += a_d * (n_obs / float(n_dyn_c)) * dyn_m[ix_s, iy_s]
            if k_past > 0:
                ratio_g += a_p * (n_obs / float(n_past_c)) * past_m[ix_s, iy_s]
            w_arr = (1.0 / ratio_g).astype(np.float32)

            p_arr = np.stack((gx_w[ix_s], gy_w[iy_s]), axis=-1) + rng.uniform(-0.5 * res, 0.5 * res, size=(Q_DYN_PER_H, 2)).astype(np.float32)
            dp_f = dyn_pts_all[kf]
            d_dyn = (np.linalg.norm(p_arr[:, None, :] - dp_f[None, :, :], axis=-1).min(axis=-1)
                     if len(dp_f) else np.full(Q_DYN_PER_H, MAX_DYN_CLEAR_M, dtype=np.float32))
            qdx, qdy = p_arr[:, 0] - cur_xy[0], p_arr[:, 1] - cur_xy[1]
            q_xy[hi] = np.stack((c * qdx - s * qdy, s * qdx + c * qdy), axis=-1).astype(np.float32)
            q_occ[hi] = (d_dyn < OCC_RADIUS_M).astype(np.float32)
            q_soft[hi] = (d_dyn < SOFT_RADIUS_M).astype(np.float32)
            q_clr[hi] = np.clip(d_dyn, 0.0, MAX_DYN_CLEAR_M).astype(np.float32)
            q_w[hi] = w_arr
            q_val[hi] = True

        if int(q_val.sum()) < 32:
            continue
        dyn_snaps.append(dict(
            step_k=int(k), q_xy=q_xy, q_occ=q_occ, q_soft=q_soft, q_clr=q_clr, q_w=q_w, q_val=q_val,
        ))

    return dict(
        ranges=np.stack(rec_r, axis=0).astype(np.float16),
        valid=np.stack(rec_v, axis=0).astype(np.bool_),
        pose=np.stack(rec_pose, axis=0).astype(np.float32),
        stat_snaps=stat_snaps,
        dyn_snaps=dyn_snaps,
    )


def build_dataset(out_dir: str, split: str = 'train', eps_per_maze: int = 5,
                  max_frames: int = 750, max_stat_snaps: int = 16, max_dyn_snaps: int = 20,
                  workers: int = 8, seed: int = 20261209):
    t0 = time.time()
    specs = TRAIN_MAZE_SPECS if split == 'train' else DEV_MAZE_SPECS
    jobs = []
    for m_idx, (set_name, maze_id) in enumerate(specs):
        for ep_slot in range(eps_per_maze):
            ep_seed = seed + (0 if split == 'train' else 100000) + m_idx * 17 + ep_slot
            jobs.append((set_name, maze_id, ep_slot, ep_seed, max_frames, max_stat_snaps, max_dyn_snaps))

    ctx = multiprocessing.get_context('spawn')
    ranges_l, valid_l, pose_l, ep_ptr = [], [], [], [0]
    stat_all, dyn_all = [], []
    with ProcessPoolExecutor(workers, mp_context=ctx) as pool:
        for res in pool.map(_collect_episode, jobs):
            if res is None:
                continue
            off = ep_ptr[-1]
            n_t = len(res['pose'])
            ranges_l.append(res['ranges'])
            valid_l.append(res['valid'])
            pose_l.append(res['pose'])
            ep_ptr.append(off + n_t)
            for ss in res['stat_snaps']:
                ss['mem_steps'] = ss['mem_steps'] + off
                stat_all.append(ss)
            for ds in res['dyn_snaps']:
                ds['step_k'] = ds['step_k'] + off
                dyn_all.append(ds)

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    np.savez(
        out / f'{split}_traj.npz',
        ranges=np.concatenate(ranges_l, axis=0),
        valid=np.concatenate(valid_l, axis=0),
        pose=np.concatenate(pose_l, axis=0),
        ep_ptr=np.asarray(ep_ptr, dtype=np.int32),
    )
    np.savez(
        out / f'{split}_static.npz',
        mem_steps=np.stack([s['mem_steps'] for s in stat_all], axis=0),
        mem_xy=np.stack([s['mem_xy'] for s in stat_all], axis=0),
        mem_yaw=np.stack([s['mem_yaw'] for s in stat_all], axis=0),
        mem_mask=np.stack([s['mem_mask'] for s in stat_all], axis=0),
        q_xy=np.stack([s['q_xy'] for s in stat_all], axis=0),
        q_clr=np.stack([s['q_clr'] for s in stat_all], axis=0),
        q_wall=np.stack([s['q_wall'] for s in stat_all], axis=0),
    )
    qw = np.stack([s['q_w'] for s in dyn_all], axis=0)
    qo = np.stack([s['q_occ'] for s in dyn_all], axis=0)
    qv = np.stack([s['q_val'] for s in dyn_all], axis=0)
    np.savez(
        out / f'{split}_dynamic.npz',
        step_k=np.asarray([s['step_k'] for s in dyn_all], dtype=np.int32),
        q_xy=np.stack([s['q_xy'] for s in dyn_all], axis=0),
        q_occ=qo,
        q_soft=np.stack([s['q_soft'] for s in dyn_all], axis=0),
        q_clr=np.stack([s['q_clr'] for s in dyn_all], axis=0),
        q_w=qw,
        q_val=qv,
    )
    w_pos = float((qo[qv] * qw[qv]).sum() / max(float(qw[qv].sum()), 1e-6))
    print(f'[{split}] saved {len(ep_ptr)-1} eps ({ep_ptr[-1]} steps), static={len(stat_all)}, '
          f'dynamic={len(dyn_all)} (raw_pos={100*qo[qv].mean():.2f}%, true_w_pos={100*w_pos:.2f}%) '
          f'in {time.time()-t0:.1f}s', flush=True)


def _valid_jepa_anchors(ep_ptr: np.ndarray) -> np.ndarray:
    """All valid step indices `k` having `N_HIST` history steps and `MAX_FUT_STEP` future steps."""
    anchors = []
    for i in range(len(ep_ptr) - 1):
        a, b = int(ep_ptr[i]), int(ep_ptr[i + 1])
        if b - a >= N_HIST + MAX_FUT_STEP:
            anchors.append(np.arange(a + N_HIST - 1, b - MAX_FUT_STEP, dtype=np.int32))
    return np.concatenate(anchors, axis=0)


def _slice_jepa_batch(traj: dict, ks: np.ndarray, fut_offs: np.ndarray, dev: torch.device):
    """Build ego-at-k metric context & future target tensors strictly from raw LiDAR + odometry."""
    B = len(ks)
    h_idx = ks[:, None] - np.arange(N_HIST - 1, -1, -1, dtype=np.int32)[None, :]  # (B, H)
    f_idx = ks[:, None] + fut_offs                                                 # (B, K)

    hr = torch.from_numpy(traj['ranges'][h_idx]).to(dev, non_blocking=True).float()
    hv = torch.from_numpy(traj['valid'][h_idx]).to(dev, non_blocking=True)
    fr = torch.from_numpy(traj['ranges'][f_idx]).to(dev, non_blocking=True).float()
    fv = torch.from_numpy(traj['valid'][f_idx]).to(dev, non_blocking=True)

    p0 = traj['pose'][ks]                  # (B, 3)
    ph = traj['pose'][h_idx]               # (B, H, 3)
    pf = traj['pose'][f_idx]               # (B, K, 3)
    c = np.cos(-p0[:, 2])[:, None]
    s = np.sin(-p0[:, 2])[:, None]

    hdx, hdy = ph[..., 0] - p0[:, None, 0], ph[..., 1] - p0[:, None, 1]
    hxy = np.stack((c * hdx - s * hdy, s * hdx + c * hdy), axis=-1).astype(np.float32)
    hyaw = (((ph[..., 2] - p0[:, None, 2] + math.pi) % (2.0 * math.pi)) - math.pi).astype(np.float32)

    fdx, fdy = pf[..., 0] - p0[:, None, 0], pf[..., 1] - p0[:, None, 1]
    fxy = np.stack((c * fdx - s * fdy, s * fdx + c * fdy), axis=-1).astype(np.float32)
    fyaw = (((pf[..., 2] - p0[:, None, 2] + math.pi) % (2.0 * math.pi)) - math.pi).astype(np.float32)
    fdt = (fut_offs * CADENCE_S).astype(np.float32)
    hage = np.broadcast_to(np.linspace(CADENCE_S * (N_HIST - 1), 0.0, N_HIST, dtype=np.float32)[None], (B, N_HIST)).copy()

    return (
        hr, hv,
        torch.from_numpy(hxy).to(dev, non_blocking=True),
        torch.from_numpy(hyaw).to(dev, non_blocking=True),
        torch.from_numpy(hage).to(dev, non_blocking=True),
        fr, fv,
        torch.from_numpy(fxy).to(dev, non_blocking=True),
        torch.from_numpy(fyaw).to(dev, non_blocking=True),
        torch.from_numpy(fdt).to(dev, non_blocking=True),
    )


def _eval_jepa(model: PoseAlignedJEPA, dv_traj: dict, dv_anchors: np.ndarray, dev: torch.device,
               single_frame: bool = False):
    model.eval()
    eval_offs = np.array([2, 5, 12, 21], dtype=np.int32)  # 0.6, 1.5, 3.6, 6.3 s
    step = max(1, len(dv_anchors) // 1024)
    ks_all = dv_anchors[::step][:1024]
    cos_by_h = [[] for _ in range(len(eval_offs))]
    l1_all = []
    with torch.no_grad():
        for j in range(0, len(ks_all), 32):
            ks = ks_all[j:j + 32]
            fo = np.broadcast_to(eval_offs[None], (len(ks), len(eval_offs)))
            hr, hv, hxy, hyaw, hage, fr, fv, fxy, fyaw, fdt = _slice_jepa_batch(dv_traj, ks, fo, dev)
            hmask = None
            if single_frame:
                hmask = torch.zeros((len(ks), N_HIST), dtype=torch.bool, device=dev)
                hmask[:, -1] = True
            with torch.autocast('cuda', dtype=torch.bfloat16):
                zh_in = model.encoder(hr, hv)
                ctx = model.encode_context(zh_in, hxy, hyaw, hage, hist_mask=hmask)
                z_hat = model.predict_from_context(ctx, fxy, fyaw, fdt)
                z_tgt = model.target_encoder(fr, fv)
            zh, zt = z_hat.float(), z_tgt.float()
            l1_all.append(float(F.smooth_l1_loss(zh, zt, beta=0.5)))
            cs = F.cosine_similarity(zh, zt, dim=-1, eps=1e-6)  # (B, K, 72)
            for hi in range(len(eval_offs)):
                cos_by_h[hi].append(float(cs[:, hi].mean()))
    return dict(
        val_l1=round(float(np.mean(l1_all)), 4),
        cos_06s=round(float(np.mean(cos_by_h[0])), 4),
        cos_15s=round(float(np.mean(cos_by_h[1])), 4),
        cos_36s=round(float(np.mean(cos_by_h[2])), 4),
        cos_63s=round(float(np.mean(cos_by_h[3])), 4),
    )


def train_jepa(data_dir: str, out_dir: str, epochs: int = 30, steps_per_epoch: int = 500,
               batch_size: int = 32, lr: float = 4e-4, d_model: int = 192, seed: int = 0):
    """Stage 1: 100% pure JEPA pretraining strictly in latent space (zero task labels!)."""
    dev = torch.device('cuda')
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.manual_seed(seed)
    np.random.seed(seed)

    tr = dict(np.load(Path(data_dir) / 'train_traj.npz'))
    dv = dict(np.load(Path(data_dir) / 'dev_traj.npz'))
    tr_anc = _valid_jepa_anchors(tr['ep_ptr'])
    dv_anc = _valid_jepa_anchors(dv['ep_ptr'])

    cfg = PoseAlignedJEPAConfig(n_hist=N_HIST, d_model=int(d_model))
    model = PoseAlignedJEPA(cfg).to(dev)
    n_p = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'PoseAlignedJEPA params={n_p/1e6:.2f}M tr_anchors={len(tr_anc)} dv_anchors={len(dv_anc)} '
          f'epochs={epochs} steps/ep={steps_per_epoch}', flush=True)

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=1e-3)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    best_score = -1e9
    log = []
    t0 = time.time()
    total_steps = epochs * steps_per_epoch
    gstep = 0

    for ep in range(1, epochs + 1):
        model.train()
        if ep <= 2:
            lr_e = lr * (ep / 2.0)
        else:
            lr_e = lr * (0.05 + 0.475 * (1.0 + math.cos(math.pi * (ep - 2) / max(epochs - 2, 1))))
        for pg in opt.param_groups:
            pg['lr'] = lr_e
        l_acc, sig_acc, cos_acc = [], [], []
        for _ in range(steps_per_epoch):
            ks = tr_anc[rng.integers(len(tr_anc), size=batch_size)]
            # Sample 4 multi-horizon targets per anchor spanning 0.3..6.3 s
            f0 = rng.integers(1, 4, size=(batch_size, 1), dtype=np.int32)
            f1 = rng.integers(4, 9, size=(batch_size, 1), dtype=np.int32)
            f2 = rng.integers(9, 15, size=(batch_size, 1), dtype=np.int32)
            f3 = rng.integers(15, MAX_FUT_STEP + 1, size=(batch_size, 1), dtype=np.int32)
            fo = np.concatenate((f0, f1, f2, f3), axis=1)

            hr, hv, hxy, hyaw, hage, fr, fv, fxy, fyaw, fdt = _slice_jepa_batch(tr, ks, fo, dev)
            hmask = torch.ones((batch_size, N_HIST), dtype=torch.bool, device=dev)
            drop_b = rng.random(batch_size) < 0.12
            if drop_b.any():
                for bi in np.flatnonzero(drop_b):
                    hmask[bi, :int(rng.integers(1, N_HIST))] = False

            with torch.autocast('cuda', dtype=torch.bfloat16):
                terms = model.jepa_loss(hr, hv, hxy, hyaw, hage, fr, fv, fxy, fyaw, fdt, hist_mask=hmask)
            loss = terms['total']
            if not torch.isfinite(loss):
                raise RuntimeError(f'Non-finite JEPA loss at ep {ep} step {gstep}')
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            opt.step()

            gstep += 1
            tau = cfg.ema_tau + (0.9995 - cfg.ema_tau) * (gstep / max(total_steps, 1))
            model.update_ema(tau)
            l_acc.append(float(terms['pred'].detach()))
            sig_acc.append(float(terms['sigreg'].detach()))
            cos_acc.append(terms['cos_sim'])

        if ep % 5 == 0 or ep == 1 or ep == epochs:
            dv_m = _eval_jepa(model, dv, dv_anc, dev)
            score = 0.25 * (dv_m['cos_06s'] + dv_m['cos_15s'] + dv_m['cos_36s'] + dv_m['cos_63s']) - 0.5 * dv_m['val_l1']
            row = dict(epoch=ep, elapsed_s=round(time.time() - t0, 1),
                       tr_pred=round(float(np.mean(l_acc)), 4), tr_sig=round(float(np.mean(sig_acc)), 4),
                       tr_cos=round(float(np.mean(cos_acc)), 4), **dv_m)
            log.append(row)
            mark = ''
            if score > best_score:
                best_score = score
                torch.save(dict(config=cfg.to_dict(), model=model.state_dict(), epoch=ep, dev_metrics=dv_m),
                           out / 'world.pt')
                mark = ' *BEST*'
            print(f"ep {ep:2d}/{epochs} ({row['elapsed_s']:5.1f}s) tr_pred={row['tr_pred']:.4f} sig={row['tr_sig']:.3f} | "
                  f"DEV l1={dv_m['val_l1']:.4f} cos=[0.6s:{dv_m['cos_06s']:.3f} 1.5s:{dv_m['cos_15s']:.3f} "
                  f"3.6s:{dv_m['cos_36s']:.3f} 6.3s:{dv_m['cos_63s']:.3f}]{mark}", flush=True)

    ck = torch.load(out / 'world.pt', map_location='cpu', weights_only=False)
    model.load_state_dict(ck['model'])
    dv_8f = _eval_jepa(model, dv, dv_anc, dev, single_frame=False)
    dv_1f = _eval_jepa(model, dv, dv_anc, dev, single_frame=True)
    print(f"\n[JEPA CAUSAL ABLATION best ep {ck['epoch']}]", flush=True)
    print(f"  8-frame (-2.1..0s): {dv_8f}", flush=True)
    print(f"  1-frame (0.0s only): {dv_1f}", flush=True)
    (out / 'jepa_log.json').write_text(json.dumps(dict(log=log, dev_8f=dv_8f, dev_1f=dv_1f), indent=1) + '\n')


@torch.no_grad()
def _encode_all_scans(world: PoseAlignedJEPA, traj: dict, dev: torch.device, batch_size: int = 256) -> np.ndarray:
    """Pre-encode all raw scans in `traj` with FROZEN `world.encoder` -> `(N_steps, 72, D)` float16."""
    world.eval()
    n = len(traj['ranges'])
    out = np.empty((n, world.cfg.n_tokens, world.cfg.d_model), dtype=np.float16)
    for j in range(0, n, batch_size):
        r = torch.from_numpy(traj['ranges'][j:j + batch_size]).to(dev).float()
        v = torch.from_numpy(traj['valid'][j:j + batch_size]).to(dev)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            z = world.encoder(r, v)
        out[j:j + batch_size] = z.float().cpu().numpy().astype(np.float16)
    return out


def load_pose_aligned_jepa(world_path: str, device: torch.device):
    ck = torch.load(world_path, map_location='cpu', weights_only=False)
    cfg = PoseAlignedJEPAConfig(**ck['config'])
    model = PoseAlignedJEPA(cfg).to(device)
    model.load_state_dict(ck['model'])
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, cfg


def train_static_readout(world_path: str, data_dir: str, out_dir: str,
                         epochs: int = 25, batch_size: int = 32, lr: float = 5e-4, seed: int = 0):
    """Stage 2a: Train `FrozenJEPAStaticReadout` strictly on FROZEN `PoseAlignedJEPA` latents."""
    dev = torch.device('cuda')
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.manual_seed(seed)
    np.random.seed(seed)

    world, wcfg = load_pose_aligned_jepa(world_path, dev)
    t0 = time.time()
    tr_traj = dict(np.load(Path(data_dir) / 'train_traj.npz'))
    dv_traj = dict(np.load(Path(data_dir) / 'dev_traj.npz'))
    tr_z = _encode_all_scans(world, tr_traj, dev)
    dv_z = _encode_all_scans(world, dv_traj, dev)
    tr = dict(np.load(Path(data_dir) / 'train_static.npz'))
    dv = dict(np.load(Path(data_dir) / 'dev_static.npz'))
    print(f'Encoded frozen JEPA scans in {time.time()-t0:.1f}s | static tr={len(tr["q_xy"])} dv={len(dv["q_xy"])}', flush=True)

    cfg = FrozenStaticReadoutConfig(z_dim=wcfg.d_model, n_tokens=wcfg.n_tokens, n_mem=N_MEM_STAT, d_model=wcfg.d_model)
    ro = FrozenJEPAStaticReadout(cfg).to(dev)
    opt = torch.optim.AdamW(ro.parameters(), lr=lr, weight_decay=1e-3)
    rng = np.random.default_rng(seed)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    best_near = 1e9
    log = []

    def eval_dv():
        ro.eval()
        ea, en, wa, fp = [], [], [], []
        with torch.no_grad():
            for j in range(0, len(dv['q_xy']), 32):
                mz = torch.from_numpy(dv_z[dv['mem_steps'][j:j + 32]]).to(dev).float()
                mxy = torch.from_numpy(dv['mem_xy'][j:j + 32]).to(dev)
                myaw = torch.from_numpy(dv['mem_yaw'][j:j + 32]).to(dev)
                mm = torch.from_numpy(dv['mem_mask'][j:j + 32]).to(dev)
                qxy = torch.from_numpy(dv['q_xy'][j:j + 32]).to(dev)
                with torch.no_grad():
                    pred = ro(mz, mxy, myaw, qxy, mem_mask=mm)
                pc = pred['clear_m'].float().cpu().numpy()
                pw = torch.sigmoid(pred['wall_logit'].float()).cpu().numpy()
                yc, yw = dv['q_clr'][j:j + 32], dv['q_wall'][j:j + 32]
                ae = np.abs(pc - yc)
                ea.append(ae.reshape(-1))
                if (yc <= 0.35).any():
                    en.append(ae[yc <= 0.35])
                wa.append(((pw > 0.5) == (yw > 0.5)).astype(np.float32).reshape(-1))
                if (yc >= 0.20).any():
                    fp.append((pc[yc >= 0.20] < 0.08).astype(np.float32))
        return dict(
            mae_cm=round(100.0 * float(np.concatenate(ea).mean()), 2),
            near_mae_cm=round(100.0 * float(np.concatenate(en).mean()), 2),
            wall_acc=round(float(np.concatenate(wa).mean()), 4),
            open_fpr=round(float(np.concatenate(fp).mean()), 4),
        )

    n_tr = len(tr['q_xy'])
    for ep in range(1, epochs + 1):
        ro.train()
        lr_e = lr * (ep / 2.0) if ep <= 2 else lr * (0.05 + 0.475 * (1.0 + math.cos(math.pi * (ep - 2) / max(epochs - 2, 1))))
        for pg in opt.param_groups:
            pg['lr'] = lr_e
        perm = rng.permutation(n_tr)
        l_acc = []
        for j in range(0, n_tr, batch_size):
            idx = perm[j:j + batch_size]
            bs = len(idx)
            mz = torch.from_numpy(tr_z[tr['mem_steps'][idx]]).to(dev, non_blocking=True).float()
            mxy = torch.from_numpy(tr['mem_xy'][idx]).to(dev, non_blocking=True)
            myaw = torch.from_numpy(tr['mem_yaw'][idx]).to(dev, non_blocking=True)
            mm = torch.from_numpy(tr['mem_mask'][idx]).to(dev, non_blocking=True).clone()
            qxy = torch.from_numpy(tr['q_xy'][idx]).to(dev, non_blocking=True)
            yclr = torch.from_numpy(tr['q_clr'][idx]).to(dev, non_blocking=True)
            ywall = torch.from_numpy(tr['q_wall'][idx]).to(dev, non_blocking=True)
            drop_b = rng.random(bs) < 0.15
            if drop_b.any():
                for bi in np.flatnonzero(drop_b):
                    mm[bi, int(rng.integers(1, N_MEM_STAT)):] = False
            pred = ro(mz, mxy, myaw, qxy, mem_mask=mm)
            pc = pred['clear_m']
            wn = 1.0 + 2.0 * (yclr <= 0.35).float()
            l_clr = (F.smooth_l1_loss(pc, yclr, reduction='none', beta=0.08) * wn).sum() / wn.sum().clamp_min(1.0)
            l_wall = F.binary_cross_entropy_with_logits(pred['wall_logit'], ywall)
            loss = l_clr + 0.25 * l_wall
            if not torch.isfinite(loss):
                raise RuntimeError(f'Non-finite static loss at ep {ep} batch {j}')
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(ro.parameters(), 1.0)
            opt.step()
            l_acc.append(float(loss.detach()))
        if ep % 5 == 0 or ep in (1, 2) or ep == epochs:
            dv_m = eval_dv()
            row = dict(epoch=ep, elapsed_s=round(time.time() - t0, 1), tr_loss=round(float(np.mean(l_acc)), 4), **dv_m)
            log.append(row)
            mark = ''
            if dv_m['near_mae_cm'] < best_near:
                best_near = dv_m['near_mae_cm']
                torch.save(dict(config=cfg.to_dict(), model=ro.state_dict(), epoch=ep, dev_metrics=dv_m),
                           out / 'static_readout.pt')
                mark = ' *BEST*'
            print(f"static ep {ep:2d}/{epochs} ({row['elapsed_s']:5.1f}s) tr={row['tr_loss']:.4f} | "
                  f"DEV mae={dv_m['mae_cm']:.2f}cm near={dv_m['near_mae_cm']:.2f}cm "
                  f"wall_acc={dv_m['wall_acc']:.4f} open_fpr={dv_m['open_fpr']:.4f}{mark}", flush=True)
    (out / 'static_log.json').write_text(json.dumps(log, indent=1) + '\n')


@torch.no_grad()
def _predict_jepa_futures(world: PoseAlignedJEPA, z_all: np.ndarray, poses: np.ndarray,
                          step_ks: np.ndarray, dev: torch.device, batch_size: int = 48):
    """Run FROZEN `world.encode_context` + `world.predict_from_context` from ego pose `(0, 0, 0)`
    at all 8 future horizons `FUT_DT_S` -> `(N, 8, 72, D)` float16."""
    world.eval()
    n = len(step_ks)
    n_h = len(FUT_DT_S)
    dt_t = torch.tensor(FUT_DT_S, dtype=torch.float32, device=dev)
    age_base = torch.linspace(CADENCE_S * (N_HIST - 1), 0.0, N_HIST, device=dev)
    out = np.empty((n, n_h, world.cfg.n_tokens, world.cfg.d_model), dtype=np.float16)
    for j in range(0, n, batch_size):
        ks = step_ks[j:j + batch_size]
        bs = len(ks)
        h_idx = ks[:, None] - np.arange(N_HIST - 1, -1, -1, dtype=np.int32)[None, :]
        hz = torch.from_numpy(z_all[h_idx]).to(dev).float()
        p0 = poses[ks]
        ph = poses[h_idx]
        c, s = np.cos(-p0[:, 2])[:, None], np.sin(-p0[:, 2])[:, None]
        hdx, hdy = ph[..., 0] - p0[:, None, 0], ph[..., 1] - p0[:, None, 1]
        hxy = torch.from_numpy(np.stack((c * hdx - s * hdy, s * hdx + c * hdy), axis=-1).astype(np.float32)).to(dev)
        hyaw = torch.from_numpy((((ph[..., 2] - p0[:, None, 2] + math.pi) % (2.0 * math.pi)) - math.pi).astype(np.float32)).to(dev)
        hage = age_base[None].expand(bs, -1)
        zeros_xy = torch.zeros((bs, n_h, 2), dtype=torch.float32, device=dev)
        zeros_yaw = torch.zeros((bs, n_h), dtype=torch.float32, device=dev)
        fdt = dt_t[None].expand(bs, -1)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            ctx = world.encode_context(hz, hxy, hyaw, hage)
            z_hat = world.predict_from_context(ctx, zeros_xy, zeros_yaw, fdt)
        out[j:j + batch_size] = z_hat.float().cpu().numpy().astype(np.float16)
    return out


def train_dynamic_readout(world_path: str, data_dir: str, out_dir: str,
                          epochs: int = 25, batch_size: int = 64, lr: float = 5e-4, seed: int = 0):
    """Stage 2b: Train `FrozenJEPADynamicReadout` strictly on FROZEN JEPA `(z_t, z_hat_{t+dt})`."""
    dev = torch.device('cuda')
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.manual_seed(seed)
    np.random.seed(seed)

    world, wcfg = load_pose_aligned_jepa(world_path, dev)
    t0 = time.time()
    tr_traj = dict(np.load(Path(data_dir) / 'train_traj.npz'))
    dv_traj = dict(np.load(Path(data_dir) / 'dev_traj.npz'))
    tr_d = dict(np.load(Path(data_dir) / 'train_dynamic.npz'))
    dv_d = dict(np.load(Path(data_dir) / 'dev_dynamic.npz'))

    tr_z = _encode_all_scans(world, tr_traj, dev)
    dv_z = _encode_all_scans(world, dv_traj, dev)
    tr_zhat = _predict_jepa_futures(world, tr_z, tr_traj['pose'], tr_d['step_k'], dev)
    dv_zhat = _predict_jepa_futures(world, dv_z, dv_traj['pose'], dv_d['step_k'], dev)
    tr_znow = tr_z[tr_d['step_k']]
    dv_znow = dv_z[dv_d['step_k']]
    print(f'Precomputed frozen JEPA z_hat in {time.time()-t0:.1f}s | dyn tr={len(tr_znow)} dv={len(dv_znow)}', flush=True)

    cfg = FrozenDynamicReadoutConfig(z_dim=wcfg.d_model, n_tokens=wcfg.n_tokens, d_model=wcfg.d_model)
    ro = FrozenJEPADynamicReadout(cfg).to(dev)
    opt = torch.optim.AdamW(ro.parameters(), lr=lr, weight_decay=1e-3)
    rng = np.random.default_rng(seed)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    n_h = len(FUT_DT_S)
    dt_arr = np.asarray(FUT_DT_S, dtype=np.float32)

    def eval_dv(no_pred: bool = False):
        ro.eval()
        po_l, yo_l, pc_l, yc_l, dt_l, qw_l = [], [], [], [], [], []
        with torch.no_grad():
            for j in range(0, len(dv_znow), 32):
                bs = min(32, len(dv_znow) - j)
                zn = torch.from_numpy(dv_znow[j:j + bs]).to(dev).float()
                zf = zn[:, None].expand(bs, n_h, -1, -1) if no_pred else torch.from_numpy(dv_zhat[j:j + bs]).to(dev).float()
                zn_rep = zn[:, None].expand(bs, n_h, -1, -1).reshape(bs * n_h, wcfg.n_tokens, wcfg.d_model)
                zf_rep = zf.reshape(bs * n_h, wcfg.n_tokens, wcfg.d_model)
                dts = torch.from_numpy(np.tile(dt_arr, bs)).to(dev)
                qxy = torch.from_numpy(dv_d['q_xy'][j:j + bs]).to(dev).reshape(bs * n_h, Q_DYN_PER_H, 2)
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    pred = ro(zn_rep, zf_rep, dts, qxy)
                val = dv_d['q_val'][j:j + bs].reshape(-1)
                po_l.append(torch.sigmoid(pred['occ_logit'].float()).cpu().numpy().reshape(-1)[val])
                yo_l.append(dv_d['q_occ'][j:j + bs].reshape(-1)[val])
                pc_l.append(pred['clear_m'].float().cpu().numpy().reshape(-1)[val])
                yc_l.append(dv_d['q_clr'][j:j + bs].reshape(-1)[val])
                qw_l.append(dv_d['q_w'][j:j + bs].reshape(-1)[val])
                dt_l.append(np.repeat(np.tile(dt_arr, bs), Q_DYN_PER_H)[val])
        po, yo = np.concatenate(po_l), np.concatenate(yo_l)
        pc, yc = np.concatenate(pc_l), np.concatenate(yc_l)
        qw, dt = np.concatenate(qw_l), np.concatenate(dt_l)
        pos = yo > 0.5
        ws = max(float(qw.sum()), 1e-6)
        out_m = dict(
            auroc=round(_auroc(po, yo), 4),
            cal_pred=round(float(np.sum(qw * po) / ws), 4),
            cal_true=round(float(np.sum(qw * yo) / ws), 4),
            p_pos=round(float(po[pos].mean()), 4),
            p_neg=round(float(np.sum(qw[~pos] * po[~pos]) / max(float(qw[~pos].sum()), 1e-6)), 4),
            clr_mae=round(float(np.sum(qw * np.abs(pc - yc)) / ws), 4),
        )
        for lo, hi, tag in ((0.0, 1.6, '03_15s'), (1.6, 3.7, '24_36s'), (3.7, 6.5, '48_63s')):
            m = (dt >= lo) & (dt < hi)
            if m.any() and (yo[m] > 0.5).any() and (yo[m] < 0.5).any():
                out_m[f'auroc_{tag}'] = round(_auroc(po[m], yo[m]), 4)
        return out_m

    # Flatten (N, 8 horizons) into N*8 training pairs for fast balanced minibatching
    n_pairs = len(tr_znow) * n_h
    best_score = -1.0
    log = []
    for ep in range(1, epochs + 1):
        ro.train()
        lr_e = lr * (ep / 2.0) if ep <= 2 else lr * (0.05 + 0.475 * (1.0 + math.cos(math.pi * (ep - 2) / max(epochs - 2, 1))))
        for pg in opt.param_groups:
            pg['lr'] = lr_e
        perm = rng.permutation(n_pairs)
        l_acc = []
        for j in range(0, n_pairs, batch_size):
            pidx = perm[j:j + batch_size]
            si, hi = pidx // n_h, pidx % n_h
            zn = torch.from_numpy(tr_znow[si]).to(dev, non_blocking=True).float()
            zf = torch.from_numpy(tr_zhat[si, hi]).to(dev, non_blocking=True).float()
            dts = torch.from_numpy(dt_arr[hi]).to(dev, non_blocking=True)
            qxy = torch.from_numpy(tr_d['q_xy'][si, hi]).to(dev, non_blocking=True)
            yocc = torch.from_numpy(tr_d['q_occ'][si, hi]).to(dev, non_blocking=True)
            ysoft = torch.from_numpy(tr_d['q_soft'][si, hi]).to(dev, non_blocking=True)
            yclr = torch.from_numpy(tr_d['q_clr'][si, hi]).to(dev, non_blocking=True)
            qw = torch.from_numpy(tr_d['q_w'][si, hi]).to(dev, non_blocking=True)
            vm = torch.from_numpy(tr_d['q_val'][si, hi]).to(dev, non_blocking=True)

            pred = ro(zn, zf, dts, qxy)
            w = vm.float() * qw
            denom = w.sum().clamp_min(1.0)
            l_occ = (F.binary_cross_entropy_with_logits(pred['occ_logit'], yocc, reduction='none') * w).sum() / denom
            l_soft = (F.binary_cross_entropy_with_logits(pred['soft_logit'], ysoft, reduction='none') * w).sum() / denom
            l_clr = (F.smooth_l1_loss(pred['clear_m'], yclr, reduction='none', beta=0.15) * w).sum() / denom
            loss = l_occ + 0.5 * l_soft + 0.5 * l_clr
            if not torch.isfinite(loss):
                raise RuntimeError(f'Non-finite dynamic loss at ep {ep} batch {j}')
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(ro.parameters(), 1.0)
            opt.step()
            l_acc.append(float(loss.detach()))
        if ep % 5 == 0 or ep in (1, 2) or ep == epochs:
            dv_m = eval_dv(no_pred=False)
            score = 0.5 * dv_m['auroc'] + 0.25 * dv_m.get('auroc_24_36s', 0.0) + 0.25 * dv_m.get('auroc_48_63s', 0.0)
            row = dict(epoch=ep, elapsed_s=round(time.time() - t0, 1), tr_loss=round(float(np.mean(l_acc)), 4), **dv_m)
            log.append(row)
            mark = ''
            if score > best_score:
                best_score = score
                torch.save(dict(config=cfg.to_dict(), model=ro.state_dict(), epoch=ep, dev_metrics=dv_m),
                           out / 'dynamic_readout.pt')
                mark = ' *BEST*'
            print(f"dyn ep {ep:2d}/{epochs} ({row['elapsed_s']:5.1f}s) tr={row['tr_loss']:.4f} | "
                  f"DEV auroc={dv_m['auroc']:.4f} [0.3-1.5:{dv_m.get('auroc_03_15s',0):.3f} "
                  f"2.4-3.6:{dv_m.get('auroc_24_36s',0):.3f} 4.8-6.3:{dv_m.get('auroc_48_63s',0):.3f}] "
                  f"cal={dv_m['cal_pred']:.3f}/{dv_m['cal_true']:.3f} p+={dv_m['p_pos']:.3f}/p-={dv_m['p_neg']:.4f} "
                  f"mae={dv_m['clr_mae']:.3f}{mark}", flush=True)

    ck = torch.load(out / 'dynamic_readout.pt', map_location='cpu', weights_only=False)
    ro.load_state_dict(ck['model'])
    dv_pred = eval_dv(no_pred=False)
    dv_nop = eval_dv(no_pred=True)
    print(f"\n[DYNAMIC READOUT CAUSAL JEPA PREDICTOR ABLATION best ep {ck['epoch']}]", flush=True)
    print(f"  With JEPA z_hat_{'{t+dt}'}: {dv_pred}", flush=True)
    print(f"  No predictor (z_t only)  : {dv_nop}", flush=True)
    (out / 'dynamic_log.json').write_text(json.dumps(dict(log=log, with_pred=dv_pred, no_pred=dv_nop), indent=1) + '\n')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='cmd', required=True)

    b = sub.add_parser('build')
    b.add_argument('--out', required=True)
    b.add_argument('--eps-per-maze', type=int, default=5)
    b.add_argument('--max-frames', type=int, default=750)
    b.add_argument('--workers', type=int, default=8)
    b.add_argument('--seed', type=int, default=20261209)

    tj = sub.add_parser('train-jepa')
    tj.add_argument('--data', required=True)
    tj.add_argument('--out', required=True)
    tj.add_argument('--epochs', type=int, default=30)
    tj.add_argument('--steps-per-epoch', type=int, default=500)
    tj.add_argument('--batch-size', type=int, default=32)
    tj.add_argument('--lr', type=float, default=4e-4)
    tj.add_argument('--d-model', type=int, default=192)
    tj.add_argument('--seed', type=int, default=0)

    ts = sub.add_parser('train-static')
    ts.add_argument('--world', required=True)
    ts.add_argument('--data', required=True)
    ts.add_argument('--out', required=True)
    ts.add_argument('--epochs', type=int, default=25)
    ts.add_argument('--batch-size', type=int, default=32)
    ts.add_argument('--lr', type=float, default=5e-4)
    ts.add_argument('--seed', type=int, default=0)

    td = sub.add_parser('train-dynamic')
    td.add_argument('--world', required=True)
    td.add_argument('--data', required=True)
    td.add_argument('--out', required=True)
    td.add_argument('--epochs', type=int, default=25)
    td.add_argument('--batch-size', type=int, default=64)
    td.add_argument('--lr', type=float, default=5e-4)
    td.add_argument('--seed', type=int, default=0)

    a = p.parse_args()
    if a.cmd == 'build':
        for sp in ('train', 'dev'):
            build_dataset(a.out, split=sp, eps_per_maze=a.eps_per_maze,
                          max_frames=a.max_frames, workers=a.workers, seed=a.seed)
    elif a.cmd == 'train-jepa':
        train_jepa(a.data, a.out, epochs=a.epochs, steps_per_epoch=a.steps_per_epoch,
                   batch_size=a.batch_size, lr=a.lr, d_model=a.d_model, seed=a.seed)
    elif a.cmd == 'train-static':
        train_static_readout(a.world, a.data, a.out, epochs=a.epochs,
                             batch_size=a.batch_size, lr=a.lr, seed=a.seed)
    elif a.cmd == 'train-dynamic':
        train_dynamic_readout(a.world, a.data, a.out, epochs=a.epochs,
                              batch_size=a.batch_size, lr=a.lr, seed=a.seed)


if __name__ == '__main__':
    main()

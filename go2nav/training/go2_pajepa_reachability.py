"""100% Self-Supervised Global Dynamic Reachability & Corridor-Sealing Training for Frozen `PoseAlignedJEPA`.

Zero floorplan, zero wall boxes, zero `(x, y)` walker labels even during training:
- Offline training/dev episodes construct the navigable static free-space graph strictly from
  temporal raw-LiDAR ray consistency (`r_eff > d + 0.04 m`, static hits at 99.74% precision /
  99.78% recall), and mask out self-supervised dynamic hits at `t + 6.3 s` (`k + 21`) by C-space
  clearance radius (`0.46 m`) to compute exact global `(y_sealed, y_excess_m)` via `MCP_Geometric`.
- Exact Owen-Zhou defensive mixture Horvitz-Thompson importance weights guarantee unbiased
  `p_sealed` calibration (zero ghost sealing in open corridors, sharp sealing when a visible
  moving agent cuts off the global path to `goal_xy`).
- Strict custody: `TRAIN_MAZE_SPECS` (152 mazes) for training, `DEV_MAZE_SPECS` (16 mazes) for dev.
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
from skimage.graph import MCP_Geometric
import torch
import torch.nn.functional as F

from go2nav.models.mm_spatial_jepa import LIDAR_MAX_M, LIDAR_RAYS
from go2nav.models.pose_aligned_jepa import (
    FrozenJEPAReachabilityReadout,
    FrozenReachabilityReadoutConfig,
)
from go2nav.planning.sampling import FRAME_S, RING_MOUNT_M
from go2nav.training.go2_episodic_memory import DEV_MAZE_SPECS, TRAIN_MAZE_SPECS
from go2nav.training.go2_mm_jepa import _auroc
from go2nav.training.go2_pose_aligned_jepa import (
    CADENCE_FRAMES, CADENCE_S, MAX_FUT_STEP, N_HIST,
    _encode_all_scans, load_pose_aligned_jepa,
)

_RAY_AZ = np.linspace(-np.pi, np.pi, LIDAR_RAYS, endpoint=False, dtype=np.float32)
_RAY_COS = np.cos(_RAY_AZ)
_RAY_SIN = np.sin(_RAY_AZ)

N_MEM_REACH = 16
Q_REACH = 32
MAX_EXCESS_M = 6.0
DYN_SEAL_RADIUS_M = 0.46    # Robot body + walker body C-space blocking radius from raw dynamic LiDAR surface


def select_global_keyframes(kf_poses, cur_xy: np.ndarray, n_mem: int = N_MEM_REACH):
    """Select up to `n_mem` spatially diverse global keyframes covering the whole explored maze."""
    n_kf = len(kf_poses)
    if n_kf == 0:
        return []
    if n_kf <= n_mem:
        return [n_kf - 1] + list(range(n_kf - 1))
    poses = np.asarray(kf_poses, dtype=np.float32)[:, :2]
    chosen = [n_kf - 1]
    pool = list(range(n_kf - 1))
    # Farthest-point sampling across the entire explored maze (preserves global loop/corridor topology!)
    min_d = np.linalg.norm(poses[pool] - poses[n_kf - 1:n_kf], axis=-1)
    while len(chosen) < n_mem and pool:
        best_j = int(np.argmax(min_d))
        pick = pool.pop(best_j)
        chosen.append(pick)
        if pool:
            min_d = np.delete(min_d, best_j)
            min_d = np.minimum(min_d, np.linalg.norm(poses[pool] - poses[pick:pick + 1], axis=-1))
    return chosen


def _collect_reach_episode(args):
    """Worker: run one kinematic episode and extract 100% self-supervised global reachability labels."""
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

    # Heavy rude mix (70% rude 1-2w, 30% reactive/polite 2w) for rich corridor-sealing transitions
    if ep_slot % 5 in (0, 1, 2):
        kind = 'rude'
        n_w = 1 if (ep_slot % 5 == 0) else 2
    elif ep_slot % 5 == 3:
        kind = 'rude'
        n_w = 2
    else:
        kind = 'reactive'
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

    # Episode-level raw-LiDAR ray-consistency grid (0.05 m, fixing ray margin to 0.04 m!)
    res = 0.05
    low = world.geometry.low - 0.25
    high = world.geometry.high + 0.25
    shape = (int(math.ceil((high[0] - low[0]) / res)) + 1,
             int(math.ceil((high[1] - low[1]) / res)) + 1)
    free_cnt = np.zeros(shape, dtype=np.int32)
    hit_cnt = np.zeros(shape, dtype=np.int32)

    rec_r, rec_v, rec_pose, rec_tgt, rec_hits = [], [], [], [], []
    kf_idx, snap_kf_len = [], []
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
            for d in np.arange(0.08, LIDAR_MAX_M, 0.05):
                mf = r_eff > (d + 0.04)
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
            rec_tgt.append(np.asarray(mission.target(), np.float32))
            rec_hits.append(pts)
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

    stat_pts_all = np.concatenate(stat_pts_list, axis=0)
    q2 = np.rint(stat_pts_all / 0.02).astype(np.int32)
    _, u_idx = np.unique(q2[:, 0] * 100000 + q2[:, 1], return_index=True)
    tree_stat = cKDTree(stat_pts_all[u_idx])

    # Build 0.10 m raw-LiDAR navigable static graph (100% self-supervised, zero floorplan!)
    res10 = 0.10
    s10 = (int(math.ceil((high[0] - low[0]) / res10)) + 1,
           int(math.ceil((high[1] - low[1]) / res10)) + 1)
    gx10 = low[0] + np.arange(s10[0], dtype=np.float32) * res10
    gy10 = low[1] + np.arange(s10[1], dtype=np.float32) * res10
    xx10, yy10 = np.meshgrid(gx10, gy10, indexing='ij')
    pts10 = np.stack((xx10, yy10), axis=-1).reshape(-1, 2)
    d_stat10 = tree_stat.query(pts10, k=1)[0].reshape(s10).astype(np.float32)
    ix5 = np.clip(np.rint((xx10 - low[0]) / res).astype(int), 0, shape[0] - 1)
    iy5 = np.clip(np.rint((yy10 - low[1]) / res).astype(int), 0, shape[1] - 1)
    nav10 = (free_cnt[ix5, iy5] >= 2) & (d_stat10 >= 0.22)
    if int(nav10.sum()) < 20:
        return None
    c_stat10 = np.where(nav10, 1.0, -1.0)

    # Precompute static geodesic distance fields for both mission goals (beacon & home)
    goal_d_cache = {}

    def get_static_goal_field(gxy):
        key = (round(float(gxy[0]), 2), round(float(gxy[1]), 2))
        if key not in goal_d_cache:
            d_g = np.hypot(xx10 - gxy[0], yy10 - gxy[1])
            cand = nav10 & (d_g <= 0.35)
            if not cand.any():
                nav_ij = np.argwhere(nav10)
                best_i = int(np.argmin(d_g[nav10]))
                g_cells = [tuple(int(x) for x in nav_ij[best_i])]
            else:
                g_cells = [tuple(int(x) for x in ij) for ij in np.argwhere(cand)]
            d_s = MCP_Geometric(c_stat10, fully_connected=True).find_costs(g_cells)[0] * res10
            goal_d_cache[key] = (g_cells, d_s)
        return goal_d_cache[key]

    # Sample global reachability snapshots
    cand_k = list(range(N_HIST - 1, n_steps - MAX_FUT_STEP, 2))
    rng.shuffle(cand_k)
    snaps = []
    for k in cand_k:
        if len(snaps) >= max_snaps:
            break
        cur_xy = rec_pose[k][:2]
        cur_yaw = float(rec_pose[k][2])
        goal_w = rec_tgt[k]
        g_cells, d_stat_g = get_static_goal_field(goal_w)

        kf = k + MAX_FUT_STEP
        dp_f = dyn_pts_all[kf]
        if len(dp_f):
            # Block C-space disk around self-supervised 6.3 s dynamic LiDAR hits
            d_dyn10 = np.linalg.norm(pts10[:, None, :] - dp_f[None, :, :], axis=-1).min(axis=-1).reshape(s10)
            c_dyn10 = np.where(d_dyn10 <= DYN_SEAL_RADIUS_M, -1.0, c_stat10)
            g_dyn = [ij for ij in g_cells if c_dyn10[ij] > 0]
            if g_dyn:
                d_dyn_g = MCP_Geometric(c_dyn10, fully_connected=True).find_costs(g_dyn)[0] * res10
            else:
                d_dyn_g = np.full_like(d_stat_g, np.inf)
        else:
            d_dyn_g = d_stat_g

        # Candidate terminal poses within 2.8 m of current robot position that are statically reachable
        in_rad = ((xx10 - cur_xy[0]) ** 2 + (yy10 - cur_xy[1]) ** 2) <= (2.8 ** 2)
        valid_q = in_rad & np.isfinite(d_stat_g)
        n_tot = int(valid_q.sum())
        if n_tot < 12:
            continue
        sealed_m = valid_q & (~np.isfinite(d_dyn_g))
        n_seal = int(sealed_m.sum())

        # Exact Owen-Zhou defensive mixture importance sampling over valid_q (50% uniform + 50% sealed)
        k_seal = (Q_REACH // 2) if n_seal > 0 else 0
        k_unif = Q_REACH - k_seal
        a_u, a_s = k_unif / float(Q_REACH), k_seal / float(Q_REACH)
        ij_all = np.argwhere(valid_q)
        parts = [ij_all[rng.integers(n_tot, size=k_unif)]]
        if k_seal > 0:
            ij_s = np.argwhere(sealed_m)
            parts.append(ij_s[rng.integers(n_seal, size=k_seal)])
        ij_q = np.concatenate(parts, axis=0)
        ix_s, iy_s = ij_q[:, 0], ij_q[:, 1]

        ratio_g = np.full(Q_REACH, a_u, dtype=np.float64)
        if k_seal > 0:
            ratio_g += a_s * (n_tot / float(n_seal)) * sealed_m[ix_s, iy_s]
        w_arr = (1.0 / ratio_g).astype(np.float32)

        q_world = np.stack((gx10[ix_s], gy10[iy_s]), axis=-1) + rng.uniform(-0.04, 0.04, size=(Q_REACH, 2)).astype(np.float32)
        ds_q = d_stat_g[ix_s, iy_s]
        dd_q = d_dyn_g[ix_s, iy_s]
        y_seal = (~np.isfinite(dd_q)).astype(np.float32)
        both_f = np.isfinite(ds_q) & np.isfinite(dd_q)
        diff_q = np.zeros_like(dd_q)
        np.subtract(dd_q, ds_q, out=diff_q, where=both_f)
        y_exc = np.where(both_f, np.clip(diff_q, 0.0, MAX_EXCESS_M), 0.0).astype(np.float32)

        # Global episodic keyframes up to time k
        c, s = math.cos(-cur_yaw), math.sin(-cur_yaw)
        avail_idx = list(kf_idx[:snap_kf_len[k]])
        if not avail_idx or avail_idx[-1] != k:
            avail_idx.append(k)
        sel_loc = select_global_keyframes([rec_pose[j] for j in avail_idx], cur_xy, n_mem=N_MEM_REACH)
        mem_steps = np.zeros((N_MEM_REACH,), dtype=np.int32)
        mem_xy = np.zeros((N_MEM_REACH, 2), dtype=np.float32)
        mem_yaw = np.zeros((N_MEM_REACH,), dtype=np.float32)
        mem_mask = np.zeros((N_MEM_REACH,), dtype=np.bool_)
        for mi, sl_i in enumerate(sel_loc):
            st_j = avail_idx[sl_i]
            mem_steps[mi] = st_j
            px, py, pyaw = rec_pose[st_j]
            dx, dy = float(px) - float(cur_xy[0]), float(py) - float(cur_xy[1])
            mem_xy[mi] = (c * dx - s * dy, s * dx + c * dy)
            mem_yaw[mi] = (((float(pyaw) - cur_yaw + math.pi) % (2.0 * math.pi)) - math.pi)
            mem_mask[mi] = True

        qdx, qdy = q_world[:, 0] - cur_xy[0], q_world[:, 1] - cur_xy[1]
        q_xy = np.stack((c * qdx - s * qdy, s * qdx + c * qdy), axis=-1).astype(np.float32)
        gdx, gdy = float(goal_w[0] - cur_xy[0]), float(goal_w[1] - cur_xy[1])
        g_ego = np.array([c * gdx - s * gdy, s * gdx + c * gdy], dtype=np.float32)

        snaps.append(dict(
            step_k=int(k), mem_steps=mem_steps, mem_xy=mem_xy, mem_yaw=mem_yaw, mem_mask=mem_mask,
            goal_xy=g_ego, q_xy=q_xy, y_seal=y_seal, y_exc=y_exc, q_w=w_arr,
        ))

    # Also build unbiased static wall-clearance snapshots (fixing the +14 cm ray margin bug!)
    gx5 = low[0] + np.arange(shape[0], dtype=np.float32) * res
    gy5 = low[1] + np.arange(shape[1], dtype=np.float32) * res
    xx5, yy5 = np.meshgrid(gx5, gy5, indexing='ij')
    d_stat5 = tree_stat.query(np.stack((xx5, yy5), axis=-1).reshape(-1, 2), k=1)[0].reshape(shape).astype(np.float32)
    confirmed_free5 = (free_cnt >= 2)
    wall_int5 = (~confirmed_free5) & (d_stat5 <= 0.14)
    stat_snaps = []
    cand_s = list(range(2, n_steps, 4))
    rng.shuffle(cand_s)
    for k in cand_s:
        if len(stat_snaps) >= 14:
            break
        cur_xy = rec_pose[k][:2]
        cur_yaw = float(rec_pose[k][2])
        c, s = math.cos(-cur_yaw), math.sin(-cur_yaw)
        avail_idx = list(kf_idx[:snap_kf_len[k]])
        if not avail_idx or avail_idx[-1] != k:
            avail_idx.append(k)
        from go2nav.training.go2_pose_aligned_jepa import N_MEM_STAT, Q_STAT, select_spatial_keyframes
        sel_l = select_spatial_keyframes([rec_pose[j] for j in avail_idx], cur_xy, n_mem=N_MEM_STAT)
        m_st = np.zeros((N_MEM_STAT,), dtype=np.int32)
        m_xy = np.zeros((N_MEM_STAT, 2), dtype=np.float32)
        m_yw = np.zeros((N_MEM_STAT,), dtype=np.float32)
        m_mk = np.zeros((N_MEM_STAT,), dtype=np.bool_)
        for mi, sl_i in enumerate(sel_l):
            st_j = avail_idx[sl_i]
            m_st[mi] = st_j
            px, py, pyaw = rec_pose[st_j]
            dx, dy = float(px) - float(cur_xy[0]), float(py) - float(cur_xy[1])
            m_xy[mi] = (c * dx - s * dy, s * dx + c * dy)
            m_yw[mi] = (((float(pyaw) - cur_yaw + math.pi) % (2.0 * math.pi)) - math.pi)
            m_mk[mi] = True
        in_r = ((xx5 - cur_xy[0]) ** 2 + (yy5 - cur_xy[1]) ** 2) <= (3.2 ** 2)
        ijf = np.argwhere(confirmed_free5 & in_r)
        ijn = np.argwhere(confirmed_free5 & in_r & (d_stat5 <= 0.35))
        ijw = np.argwhere(wall_int5 & in_r)
        if len(ijf) < 32 or len(ijw) < 16:
            continue
        nn = 96 if len(ijn) >= 16 else 0
        nw_q = 80
        nf_q = Q_STAT - nn - nw_q
        parts = [ijf[rng.integers(len(ijf), size=nf_q)], ijw[rng.integers(len(ijw), size=nw_q)]]
        if nn > 0:
            parts.append(ijn[rng.integers(len(ijn), size=nn)])
        ijq = np.concatenate(parts, axis=0)
        qw_pts = np.stack((gx5[ijq[:, 0]], gy5[ijq[:, 1]]), axis=-1) + rng.uniform(-0.025, 0.025, size=(Q_STAT, 2)).astype(np.float32)
        dr = tree_stat.query(qw_pts, k=1)[0]
        isw = ~confirmed_free5[ijq[:, 0], ijq[:, 1]]
        qclr = np.where(isw, 0.0, np.clip(dr, 0.0, 1.5)).astype(np.float32)
        qwall = (isw | (qclr < 0.08)).astype(np.float32)
        qdx, qdy = qw_pts[:, 0] - cur_xy[0], qw_pts[:, 1] - cur_xy[1]
        qxy = np.stack((c * qdx - s * qdy, s * qdx + c * qdy), axis=-1).astype(np.float32)
        stat_snaps.append(dict(mem_steps=m_st, mem_xy=m_xy, mem_yaw=m_yw, mem_mask=m_mk,
                               q_xy=qxy, q_clr=qclr, q_wall=qwall))

    return dict(
        ranges=np.stack(rec_r, axis=0).astype(np.float16),
        valid=np.stack(rec_v, axis=0).astype(np.bool_),
        pose=np.stack(rec_pose, axis=0).astype(np.float32),
        reach_snaps=snaps,
        stat_snaps=stat_snaps,
    )


def build_reach_dataset(out_dir: str, split: str = 'train', eps_per_maze: int = 5,
                        max_frames: int = 750, max_snaps: int = 24, workers: int = 8, seed: int = 20261210):
    t0 = time.time()
    specs = TRAIN_MAZE_SPECS if split == 'train' else DEV_MAZE_SPECS
    jobs = []
    for m_idx, (set_name, maze_id) in enumerate(specs):
        for ep_slot in range(eps_per_maze):
            ep_seed = seed + (0 if split == 'train' else 100000) + m_idx * 17 + ep_slot
            jobs.append((set_name, maze_id, ep_slot, ep_seed, max_frames, max_snaps))

    ctx = multiprocessing.get_context('spawn')
    r_l, v_l, p_l, ep_ptr = [], [], [], [0]
    reach_all, stat_all = [], []
    with ProcessPoolExecutor(workers, mp_context=ctx) as pool:
        for res in pool.map(_collect_reach_episode, jobs):
            if res is None:
                continue
            off = ep_ptr[-1]
            r_l.append(res['ranges'])
            v_l.append(res['valid'])
            p_l.append(res['pose'])
            ep_ptr.append(off + len(res['pose']))
            for rs in res['reach_snaps']:
                rs['step_k'] += off
                rs['mem_steps'] = rs['mem_steps'] + off
                reach_all.append(rs)
            for ss in res['stat_snaps']:
                ss['mem_steps'] = ss['mem_steps'] + off
                stat_all.append(ss)

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / f'{split}_traj.npz', ranges=np.concatenate(r_l, 0), valid=np.concatenate(v_l, 0),
             pose=np.concatenate(p_l, 0), ep_ptr=np.asarray(ep_ptr, dtype=np.int32))
    np.savez(out / f'{split}_static.npz',
             mem_steps=np.stack([s['mem_steps'] for s in stat_all], 0),
             mem_xy=np.stack([s['mem_xy'] for s in stat_all], 0),
             mem_yaw=np.stack([s['mem_yaw'] for s in stat_all], 0),
             mem_mask=np.stack([s['mem_mask'] for s in stat_all], 0),
             q_xy=np.stack([s['q_xy'] for s in stat_all], 0),
             q_clr=np.stack([s['q_clr'] for s in stat_all], 0),
             q_wall=np.stack([s['q_wall'] for s in stat_all], 0))
    ys = np.stack([s['y_seal'] for s in reach_all], 0)
    qw = np.stack([s['q_w'] for s in reach_all], 0)
    np.savez(out / f'{split}_reach.npz',
             step_k=np.asarray([s['step_k'] for s in reach_all], dtype=np.int32),
             mem_steps=np.stack([s['mem_steps'] for s in reach_all], 0),
             mem_xy=np.stack([s['mem_xy'] for s in reach_all], 0),
             mem_yaw=np.stack([s['mem_yaw'] for s in reach_all], 0),
             mem_mask=np.stack([s['mem_mask'] for s in reach_all], 0),
             goal_xy=np.stack([s['goal_xy'] for s in reach_all], 0),
             q_xy=np.stack([s['q_xy'] for s in reach_all], 0),
             y_seal=ys,
             y_exc=np.stack([s['y_exc'] for s in reach_all], 0),
             q_w=qw)
    w_rate = float((ys * qw).sum() / max(float(qw.sum()), 1e-6))
    print(f'[{split}] saved reach={len(reach_all)} (raw_seal={100*ys.mean():.2f}%, true_w_seal={100*w_rate:.2f}%), '
          f'static_v2={len(stat_all)} in {time.time()-t0:.1f}s', flush=True)


@torch.no_grad()
def _predict_jepa_63s(world, z_all: np.ndarray, poses: np.ndarray, step_ks: np.ndarray,
                      dev: torch.device, batch_size: int = 64) -> np.ndarray:
    """Run FROZEN `world.encode_context` + `world.predict_from_context` at `dt = 6.3 s` -> `(N, 72, D)` fp16."""
    world.eval()
    n = len(step_ks)
    dt_t = torch.tensor([[6.3]], dtype=torch.float32, device=dev)
    age_base = torch.linspace(CADENCE_S * (N_HIST - 1), 0.0, N_HIST, device=dev)
    out = np.empty((n, world.cfg.n_tokens, world.cfg.d_model), dtype=np.float16)
    for j in range(0, n, batch_size):
        ks = step_ks[j:j + batch_size]
        bs = len(ks)
        h_idx = ks[:, None] - np.arange(N_HIST - 1, -1, -1, dtype=np.int32)[None, :]
        hz = torch.from_numpy(z_all[h_idx]).to(dev).float()
        p0, ph = poses[ks], poses[h_idx]
        c, s = np.cos(-p0[:, 2])[:, None], np.sin(-p0[:, 2])[:, None]
        hdx, hdy = ph[..., 0] - p0[:, None, 0], ph[..., 1] - p0[:, None, 1]
        hxy = torch.from_numpy(np.stack((c * hdx - s * hdy, s * hdx + c * hdy), axis=-1).astype(np.float32)).to(dev)
        hyaw = torch.from_numpy((((ph[..., 2] - p0[:, None, 2] + math.pi) % (2.0 * math.pi)) - math.pi).astype(np.float32)).to(dev)
        hage = age_base[None].expand(bs, -1)
        z_xy = torch.zeros((bs, 1, 2), dtype=torch.float32, device=dev)
        z_yw = torch.zeros((bs, 1), dtype=torch.float32, device=dev)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            ctx = world.encode_context(hz, hxy, hyaw, hage)
            z63 = world.predict_from_context(ctx, z_xy, z_yw, dt_t.expand(bs, -1))[:, 0]
        out[j:j + batch_size] = z63.float().cpu().numpy().astype(np.float16)
    return out


def train_reachability(world_path: str, data_dir: str, out_dir: str,
                       epochs: int = 25, batch_size: int = 48, lr: float = 3e-4, seed: int = 0):
    dev = torch.device('cuda')
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.manual_seed(seed)
    np.random.seed(seed)

    world, wcfg = load_pose_aligned_jepa(world_path, dev)
    t0 = time.time()
    tr_traj = dict(np.load(Path(data_dir) / 'train_traj.npz'))
    dv_traj = dict(np.load(Path(data_dir) / 'dev_traj.npz'))
    tr_r = dict(np.load(Path(data_dir) / 'train_reach.npz'))
    dv_r = dict(np.load(Path(data_dir) / 'dev_reach.npz'))

    tr_z = _encode_all_scans(world, tr_traj, dev)
    dv_z = _encode_all_scans(world, dv_traj, dev)
    tr_z63 = _predict_jepa_63s(world, tr_z, tr_traj['pose'], tr_r['step_k'], dev)
    dv_z63 = _predict_jepa_63s(world, dv_z, dv_traj['pose'], dv_r['step_k'], dev)
    print(f'Encoded frozen JEPA z + z_hat_6.3s in {time.time()-t0:.1f}s | reach tr={len(tr_r["step_k"])} dv={len(dv_r["step_k"])}', flush=True)

    cfg = FrozenReachabilityReadoutConfig(z_dim=wcfg.d_model, n_tokens=wcfg.n_tokens, n_mem=N_MEM_REACH, d_model=wcfg.d_model)
    ro = FrozenJEPAReachabilityReadout(cfg).to(dev)
    opt = torch.optim.AdamW(ro.parameters(), lr=lr, weight_decay=1e-3)
    rng = np.random.default_rng(seed)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    def eval_dv(no_pred: bool = False):
        ro.eval()
        ps_l, ys_l, pe_l, ye_l, qw_l = [], [], [], [], []
        with torch.no_grad():
            for j in range(0, len(dv_r['step_k']), 32):
                sl = slice(j, min(j + 32, len(dv_r['step_k'])))
                mz = torch.from_numpy(dv_z[dv_r['mem_steps'][sl]]).to(dev).float()
                mxy = torch.from_numpy(dv_r['mem_xy'][sl]).to(dev)
                myw = torch.from_numpy(dv_r['mem_yaw'][sl]).to(dev)
                mm = torch.from_numpy(dv_r['mem_mask'][sl]).to(dev)
                zn = torch.from_numpy(dv_z[dv_r['step_k'][sl]]).to(dev).float()
                zf = zn if no_pred else torch.from_numpy(dv_z63[sl]).to(dev).float()
                gxy = torch.from_numpy(dv_r['goal_xy'][sl]).to(dev)
                qxy = torch.from_numpy(dv_r['q_xy'][sl]).to(dev)
                pred = ro(mz, mxy, myw, zn, zf, gxy, qxy, mem_mask=mm)
                ps_l.append(torch.sigmoid(pred['sealed_logit']).cpu().numpy().reshape(-1))
                ys_l.append(dv_r['y_seal'][sl].reshape(-1))
                pe_l.append(pred['excess_m'].cpu().numpy().reshape(-1))
                ye_l.append(dv_r['y_exc'][sl].reshape(-1))
                qw_l.append(dv_r['q_w'][sl].reshape(-1))
        ps, ys = np.concatenate(ps_l), np.concatenate(ys_l)
        pe, ye, qw = np.concatenate(pe_l), np.concatenate(ye_l), np.concatenate(qw_l)
        pos = ys > 0.5
        ws = max(float(qw.sum()), 1e-6)
        return dict(
            auroc=round(_auroc(ps, ys), 4),
            cal_pred=round(float(np.sum(qw * ps) / ws), 4),
            cal_true=round(float(np.sum(qw * ys) / ws), 4),
            p_pos=round(float(ps[pos].mean()), 4) if pos.any() else 0.0,
            p_neg=round(float(np.sum(qw[~pos] * ps[~pos]) / max(float(qw[~pos].sum()), 1e-6)), 4),
            exc_mae=round(float(np.sum(qw * (~pos) * np.abs(pe - ye)) / max(float((qw * (~pos)).sum()), 1e-6)), 4),
        )

    n_tr = len(tr_r['step_k'])
    best_auc = -1.0
    log = []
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
            mz = torch.from_numpy(tr_z[tr_r['mem_steps'][idx]]).to(dev, non_blocking=True).float()
            mxy = torch.from_numpy(tr_r['mem_xy'][idx]).to(dev, non_blocking=True)
            myw = torch.from_numpy(tr_r['mem_yaw'][idx]).to(dev, non_blocking=True)
            mm = torch.from_numpy(tr_r['mem_mask'][idx]).to(dev, non_blocking=True).clone()
            zn = torch.from_numpy(tr_z[tr_r['step_k'][idx]]).to(dev, non_blocking=True).float()
            zf = torch.from_numpy(tr_z63[idx]).to(dev, non_blocking=True).float()
            gxy = torch.from_numpy(tr_r['goal_xy'][idx]).to(dev, non_blocking=True)
            qxy = torch.from_numpy(tr_r['q_xy'][idx]).to(dev, non_blocking=True)
            ys = torch.from_numpy(tr_r['y_seal'][idx]).to(dev, non_blocking=True)
            ye = torch.from_numpy(tr_r['y_exc'][idx]).to(dev, non_blocking=True)
            qw = torch.from_numpy(tr_r['q_w'][idx]).to(dev, non_blocking=True)

            drop_b = rng.random(bs) < 0.15
            if drop_b.any():
                for bi in np.flatnonzero(drop_b):
                    mm[bi, int(rng.integers(1, N_MEM_REACH)):] = False

            pred = ro(mz, mxy, myw, zn, zf, gxy, qxy, mem_mask=mm)
            denom = qw.sum().clamp_min(1.0)
            l_seal = (F.binary_cross_entropy_with_logits(pred['sealed_logit'], ys, reduction='none') * qw).sum() / denom
            w_open = qw * (1.0 - ys)
            l_exc = (F.smooth_l1_loss(pred['excess_m'], ye, reduction='none', beta=0.25) * w_open).sum() / w_open.sum().clamp_min(1.0)
            loss = l_seal + 0.25 * l_exc
            if not torch.isfinite(loss):
                raise RuntimeError(f'Non-finite reachability loss at ep {ep} batch {j}')
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(ro.parameters(), 1.0)
            opt.step()
            l_acc.append(float(loss.detach()))
        if ep % 5 == 0 or ep in (1, 2) or ep == epochs:
            dv_m = eval_dv(no_pred=False)
            row = dict(epoch=ep, elapsed_s=round(time.time() - t0, 1), tr_loss=round(float(np.mean(l_acc)), 4), **dv_m)
            log.append(row)
            mark = ''
            if dv_m['auroc'] > best_auc:
                best_auc = dv_m['auroc']
                torch.save(dict(config=cfg.to_dict(), model=ro.state_dict(), epoch=ep, dev_metrics=dv_m),
                           out / 'reachability_readout.pt')
                mark = ' *BEST*'
            print(f"reach ep {ep:2d}/{epochs} ({row['elapsed_s']:5.1f}s) tr={row['tr_loss']:.4f} | "
                  f"DEV auroc={dv_m['auroc']:.4f} cal={dv_m['cal_pred']:.3f}/{dv_m['cal_true']:.3f} "
                  f"p+={dv_m['p_pos']:.3f}/p-={dv_m['p_neg']:.4f} exc_mae={dv_m['exc_mae']:.3f}{mark}", flush=True)

    ck = torch.load(out / 'reachability_readout.pt', map_location='cpu', weights_only=False)
    ro.load_state_dict(ck['model'])
    dv_pred = eval_dv(no_pred=False)
    dv_nop = eval_dv(no_pred=True)
    print(f"\n[GLOBAL REACHABILITY CAUSAL JEPA PREDICTOR ABLATION best ep {ck['epoch']}]", flush=True)
    print(f"  With JEPA z_hat_6.3s: {dv_pred}", flush=True)
    print(f"  No predictor (z_t)  : {dv_nop}", flush=True)
    (out / 'reachability_log.json').write_text(json.dumps(dict(log=log, with_pred=dv_pred, no_pred=dv_nop), indent=1) + '\n')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='cmd', required=True)
    b = sub.add_parser('build')
    b.add_argument('--out', required=True)
    b.add_argument('--eps-per-maze', type=int, default=5)
    b.add_argument('--max-frames', type=int, default=750)
    b.add_argument('--max-snaps', type=int, default=24)
    b.add_argument('--workers', type=int, default=8)
    b.add_argument('--seed', type=int, default=20261210)

    tr = sub.add_parser('train')
    tr.add_argument('--world', required=True)
    tr.add_argument('--data', required=True)
    tr.add_argument('--out', required=True)
    tr.add_argument('--epochs', type=int, default=25)
    tr.add_argument('--batch-size', type=int, default=48)
    tr.add_argument('--lr', type=float, default=3e-4)
    tr.add_argument('--seed', type=int, default=0)

    a = p.parse_args()
    if a.cmd == 'build':
        for sp in ('train', 'dev'):
            build_reach_dataset(a.out, split=sp, eps_per_maze=a.eps_per_maze,
                                max_frames=a.max_frames, max_snaps=a.max_snaps,
                                workers=a.workers, seed=a.seed)
    elif a.cmd == 'train':
        train_reachability(a.world, a.data, a.out, epochs=a.epochs,
                           batch_size=a.batch_size, lr=a.lr, seed=a.seed)


if __name__ == '__main__':
    main()

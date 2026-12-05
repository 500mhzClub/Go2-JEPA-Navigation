"""Disjoint Dataset Generation & Training for Episodic Latent-Memory Value (`ELM-V`).

Strict custody & zero-leakage protocol:
- Training mazes come EXCLUSIVELY from 7 disjoint sets (`168` unique mazes total, verified `0`
  geometry overlap with `validation 20-29`, `prelim_test_v1 30-89`, and sealed `confirm`):
    * Train split (`152` mazes): `dev_tune 0-9`, `validation 10-19`, `stage2_sets_v1 0-39`,
      `c3v2_sets_v1 0-15`, `c3v3_sets_v1 0-31`, `loops_rooms_v1 0-26`, `offices_v1 0-16`
    * Internal dev-val split (`16` unseen mazes): `stage2_sets_v1 40-49`, `loops_rooms_v1 27-29`,
      `offices_v1 17-19`
- Every keyframe observation is encoded ONCE through the frozen pure-latent Spatial H-JEPA
  (`hjepa_3lvl_sg_motion_s0`) into `z_1 in R^{36 x 128}`.
- Labels `V*(q, g | O_{0:t})` are exact belief-state optimistic geodesic shortest-path distances
  computed strictly from the static walls ACTUALLY intersected by LiDAR rays up to time `t`
  (never future unseen walls!).

Usage:
    python -m go2nav.training.go2_episodic_memory generate \\
        --world outputs/paper2/go2_hjepa/hjepa_3lvl_sg_motion_s0/world.pt \\
        --readouts outputs/paper2/go2_hjepa/hjepa_3lvl_sg_motion_s0/readouts_total.pt \\
        --out outputs/paper2/go2_elm/dataset_v1 --episodes-per-maze 6 --workers 12
    python -m go2nav.training.go2_episodic_memory train \\
        --data outputs/paper2/go2_elm/dataset_v1 \\
        --out outputs/paper2/go2_elm/elm_v1_s0 --epochs 35 --batch 64
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import copy
import json
import math
import os
from pathlib import Path
import time

import numpy as np
from skimage.graph import MCP_Geometric
import torch
import torch.nn.functional as F

from go2nav.eval.mission import episode_spec
from go2nav.mazes.sets import MazeSet
from go2nav.models.episodic_memory import EpisodicLatentMemoryValue, EpisodicMemoryConfig
from go2nav.models.mm_spatial_jepa import LIDAR_MAX_M, LIDAR_RAYS, sectorize_lidar
from go2nav.planning.fields import WALKER_M
from go2nav.planning.sampling import (
    ALIGNED_RAD,
    FRAME_S,
    REVERSE_M_S,
    RING_MOUNT_M,
    SPEEDS,
    TURN_GAIN,
    advance,
    limit,
    wrap,
)
from go2nav.sim import obstacles as moving
from go2nav.sim.kinematic import World
from go2nav.training.go2_spatial_hjepa import STEP_FRAMES, load_spatial_hjepa

BELIEF_RES_M = 0.10
BELIEF_HARD_M = 0.20
BELIEF_SOFT_M = 0.30
BELIEF_SOFT_COST = 4.0
MAX_VALUE_M = 25.0
MAX_EXCESS_M = 8.0
N_QUERIES = 48
N_CF = 8
N_RECENT = 4

_RAY_AZ = np.linspace(-np.pi, np.pi, LIDAR_RAYS, endpoint=False, dtype=np.float32)
_RAY_COS = np.cos(_RAY_AZ)
_RAY_SIN = np.sin(_RAY_AZ)

# Strictly disjoint training & internal-dev maze registries (ZERO overlap with validation 20-29 or confirm)
TRAIN_MAZE_SPECS = (
    [('dev_tune', m) for m in range(10)]
    + [('validation', m) for m in range(10, 20)]
    + [('stage2_sets_v1', m) for m in range(40)]
    + [('c3v2_sets_v1', m) for m in range(16)]
    + [('c3v3_sets_v1', m) for m in range(32)]
    + [('loops_rooms_v1', m) for m in range(27)]
    + [('offices_v1', m) for m in range(17)]
)
DEV_MAZE_SPECS = (
    [('stage2_sets_v1', m) for m in range(40, 50)]
    + [('loops_rooms_v1', m) for m in range(27, 30)]
    + [('offices_v1', m) for m in range(17, 20)]
)


class _BeliefOracleGrid:
    """Offline-only belief-state optimistic geodesic labeler (used STRICTLY on training/dev mazes)."""

    def __init__(self, geometry, res_m: float = BELIEF_RES_M):
        self.geometry = geometry
        self.res = float(res_m)
        self.low = geometry.low.copy() - 0.10
        self.high = geometry.high.copy() + 0.10
        shape = np.ceil((self.high - self.low) / self.res).astype(int) + 1
        self.shape = (int(shape[0]), int(shape[1]))
        gx, gy = np.meshgrid(np.arange(self.shape[0]) * self.res,
                             np.arange(self.shape[1]) * self.res, indexing='ij')
        self.nodes = self.low + np.stack((gx, gy), axis=-1)            # (H, W, 2)
        self.true_wall_dist = geometry.wall_distance(self.nodes)       # (H, W)
        self.true_free = self.true_wall_dist >= BELIEF_HARD_M
        self.seen_wall_raw = np.zeros(self.shape, dtype=bool)
        self.seen_free = np.zeros(self.shape, dtype=bool)
        # Precompute dilation kernel offsets for BELIEF_HARD_M + BELIEF_SOFT_M
        rad_h = int(math.ceil(BELIEF_HARD_M / self.res))
        self._hard_offs = [(dx, dy) for dx in range(-rad_h, rad_h + 1)
                           for dy in range(-rad_h, rad_h + 1)
                           if (dx * self.res) ** 2 + (dy * self.res) ** 2 <= (BELIEF_HARD_M + 0.02) ** 2]
        rad_s = int(math.ceil(BELIEF_SOFT_M / self.res))
        self._soft_offs = [(dx, dy, math.hypot(dx * self.res, dy * self.res))
                           for dx in range(-rad_s, rad_s + 1)
                           for dy in range(-rad_s, rad_s + 1)
                           if BELIEF_HARD_M < math.hypot(dx * self.res, dy * self.res) <= BELIEF_SOFT_M]
        # Free cell centers for random goal / query sampling
        self.free_xy = self.nodes[self.true_wall_dist >= 0.32]

    def _to_idx(self, xy: np.ndarray):
        i = np.rint((xy - self.low) / self.res).astype(int)
        i[..., 0] = np.clip(i[..., 0], 0, self.shape[0] - 1)
        i[..., 1] = np.clip(i[..., 1], 0, self.shape[1] - 1)
        return i

    def integrate_scan(self, xy: np.ndarray, yaw: float, ranges_m: np.ndarray, valid: np.ndarray):
        """Update observed-so-far static walls and seen-free cells strictly from raw LiDAR rays."""
        c, s = math.cos(yaw), math.sin(yaw)
        mount = np.array([xy[0] + RING_MOUNT_M * c, xy[1] + RING_MOUNT_M * s], dtype=np.float32)
        sub = slice(None, None, 2)                                     # 360 rays (1-deg spacing)
        rm = np.asarray(ranges_m, np.float32)[sub]
        rv = np.asarray(valid, bool)[sub]
        az = _RAY_AZ[sub] + yaw
        ca, sa = np.cos(az), np.sin(az)

        # Mark cells along rays up to (hit - 0.15 m) as seen_free
        r_clip = np.where(rv, np.minimum(rm, LIDAR_MAX_M), LIDAR_MAX_M)
        # Sample along rays at 0.12 m steps (vectorized, fast!)
        max_r = float(r_clip.max())
        t_steps = np.arange(0.0, max(max_r - 0.12, 0.12), 0.12, dtype=np.float32)  # (S,)
        keep = t_steps[None, :] < (r_clip[:, None] - 0.15)
        rx = mount[0] + ca[:, None] * t_steps[None, :]
        ry = mount[1] + sa[:, None] * t_steps[None, :]
        pts_free = np.stack((rx[keep], ry[keep]), axis=-1)
        if len(pts_free):
            fi = self._to_idx(pts_free)
            self.seen_free[fi[:, 0], fi[:, 1]] = True

        # Mark cells at static-wall hits (true_wall_dist < 0.16 m so transient walkers never bake into permanent walls!)
        hit_m = rv & (rm < LIDAR_MAX_M - 0.05)
        if hit_m.any():
            hx = mount[0] + ca[hit_m] * rm[hit_m]
            hy = mount[1] + sa[hit_m] * rm[hit_m]
            hi = self._to_idx(np.stack((hx, hy), axis=-1))
            is_static = self.true_wall_dist[hi[:, 0], hi[:, 1]] < 0.16
            if is_static.any():
                self.seen_wall_raw[hi[is_static, 0], hi[is_static, 1]] = True

        # Mark immediate robot footprint as seen_free
        ri = self._to_idx(xy[None])[0]
        for dx in (-2, -1, 0, 1, 2):
            for dy in (-2, -1, 0, 1, 2):
                nx, ny = ri[0] + dx, ri[1] + dy
                if 0 <= nx < self.shape[0] and 0 <= ny < self.shape[1] and self.true_free[nx, ny]:
                    self.seen_free[nx, ny] = True

    def optimistic_field(self, goal_xy: np.ndarray, walkers_xy: np.ndarray = None):
        """Compute exact optimistic geodesic distance field `d_opt(cell, goal | O_{0:t})` via `MCP_Geometric`.

        When `walkers_xy` is supplied, also blocks cells within `WALKER_M` of those walkers (matching
        `Fields.with_walkers`), strictly over observed-so-far static walls!
        """
        h, w = self.shape
        blocked = np.zeros((h, w), dtype=bool)
        # Dilate observed static walls by HARD_M
        wx, wy = np.where(self.seen_wall_raw)
        if len(wx):
            for dx, dy in self._hard_offs:
                nx = np.clip(wx + dx, 0, h - 1)
                ny = np.clip(wy + dy, 0, w - 1)
                blocked[nx, ny] = True

        cost = np.ones((h, w), dtype=np.float32)
        if len(wx):
            for dx, dy, dist in self._soft_offs:
                nx = np.clip(wx + dx, 0, h - 1)
                ny = np.clip(wy + dy, 0, w - 1)
                pen = 1.0 + BELIEF_SOFT_COST * max((BELIEF_SOFT_M - dist) / (BELIEF_SOFT_M - BELIEF_HARD_M), 0.0)
                cost[nx, ny] = np.maximum(cost[nx, ny], pen)
        if walkers_xy is not None and len(walkers_xy):
            for wxy in np.asarray(walkers_xy, dtype=np.float32).reshape(-1, 2):
                near = np.linalg.norm(self.nodes - wxy[None, None, :], axis=-1) < float(WALKER_M)
                blocked |= near
        cost[blocked] = -1.0

        gi = tuple(int(v) for v in self._to_idx(goal_xy[None])[0])
        if cost[gi] < 0:
            # Find nearest unblocked cell to goal if goal sits slightly near a seen wall
            ux, uy = np.where(~blocked)
            if not len(ux):
                return np.full((h, w), np.inf, dtype=np.float32), blocked
            d2 = (ux - gi[0]) ** 2 + (uy - gi[1]) ** 2
            k = int(d2.argmin())
            gi = (int(ux[k]), int(uy[k]))
        dist = MCP_Geometric(cost, fully_connected=True).find_costs([gi])[0].astype(np.float32) * self.res
        return dist, blocked

    def query_field(self, field: np.ndarray, blocked: np.ndarray, pts_xy: np.ndarray):
        """Read `(v_star, seen_wall, seen_free)` at `pts_xy (Q, 2)`."""
        idx = self._to_idx(pts_xy)
        v = field[idx[:, 0], idx[:, 1]].copy()
        # Smooth 3x3 minimum for points right on a cell edge (matching Fields.value), unless inside blocked wall
        is_blk = blocked[idx[:, 0], idx[:, 1]]
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                nx = np.clip(idx[:, 0] + dx, 0, self.shape[0] - 1)
                ny = np.clip(idx[:, 1] + dy, 0, self.shape[1] - 1)
                v = np.where(is_blk, v, np.minimum(v, field[nx, ny]))
        sw = is_blk.astype(np.float32)
        sf = (self.seen_free[idx[:, 0], idx[:, 1]] & (~is_blk)).astype(np.float32)
        return v.astype(np.float32), sw, sf


def _body_odom_steps(poses: np.ndarray) -> np.ndarray:
    """Convert `(..., T+1, 3)` world poses into `(..., T, 3)` body-frame `(dx, dy, dyaw)`."""
    dx = poses[..., 1:, 0] - poses[..., :-1, 0]
    dy = poses[..., 1:, 1] - poses[..., :-1, 1]
    dyaw = (poses[..., 1:, 2] - poses[..., :-1, 2] + np.pi) % (2.0 * np.pi) - np.pi
    mid = poses[..., :-1, 2] + 0.5 * dyaw
    cm, sm = np.cos(mid), np.sin(mid)
    return np.stack((cm * dx + sm * dy, -sm * dx + cm * dy, dyaw), axis=-1).astype(np.float32)


def _roll_cf_tapes(snapshot: dict, target: np.ndarray, frames: int = 64) -> np.ndarray:
    """Build `N_CF = 8` diverse kinodynamic 6.4 s candidate tapes:
    `(hold, goal, backfull_180, dir_+90, dir_-90, dir_+180, backlturn_L, backlturn_R)`."""
    yaw0 = float(snapshot['yaw'])
    s_fast = SPEEDS[0]
    tf_turn = min(int(round(2.4 / FRAME_S)), frames)
    specs = [
        (yaw0, frames, frames, 0.0, False),                            # hold
        (None, frames, frames, 0.0, False),                            # goal
        (wrap(yaw0 + math.pi), frames, frames, 0.0, True),             # backfull_180
        (wrap(yaw0 + math.pi / 2.0), frames, frames, 0.0, False),      # dir_+90
        (wrap(yaw0 - math.pi / 2.0), frames, frames, 0.0, False),      # dir_-90
        (wrap(yaw0 + math.pi), frames, frames, 0.0, False),            # dir_+180
        (wrap(yaw0 + math.pi), frames, tf_turn, math.pi / 2.0, True),  # backlturn_L
        (wrap(yaw0 + math.pi), frames, tf_turn, -math.pi / 2.0, True), # backlturn_R
    ]
    count = len(specs)
    xy = np.tile(snapshot['xy'], (count, 1)).astype(float)
    yaw = np.full(count, yaw0, dtype=float)
    executed = np.tile(snapshot['executed'], (count, 1)).astype(float)
    requested = np.zeros((count, frames, 3), dtype=np.float32)

    use_goal = np.array([s[0] is None for s in specs], bool)
    bear0 = np.array([0.0 if s[0] is None else float(s[0]) for s in specs], float)
    waits = np.array([frames if i == 0 else 0 for i in range(count)], int)
    turn_at = np.array([int(s[2]) for s in specs], int)
    turn_dy = np.array([float(s[3]) for s in specs], float)
    backing = np.array([bool(s[4]) for s in specs], bool)

    for t in range(frames):
        off = target[None] - xy
        goal_b = np.arctan2(off[:, 1], off[:, 0])
        desired = np.where(use_goal, goal_b, np.where(t >= turn_at, wrap(bear0 + turn_dy), bear0))
        err = wrap(desired - yaw)
        back = backing & (np.abs(err) > 1.75)
        turn = np.where(back, wrap(err - np.pi), err)
        aligned = np.abs(turn) < ALIGNED_RAD
        fwd = np.where(back, -REVERSE_M_S, s_fast) * (np.cos(turn) ** 2) * aligned
        cmd = np.stack((fwd, np.zeros(count), np.clip(TURN_GAIN * turn, -0.8, 0.8)), axis=1)
        cmd[t < waits] = 0.0
        requested[:, t] = cmd
        executed = limit(cmd, executed)
        xy, yaw = advance(xy, yaw, executed)
    return requested


def _simulate_cf_labels(world: World, belief: _BeliefOracleGrid, field_static: np.ndarray,
                        blocked_static: np.ndarray, target: np.ndarray,
                        hist_poses_17: np.ndarray):
    """Roll out `N_CF=8` real counterfactual 6.4 s trajectories in `copy.deepcopy(world)` and compute
    exact belief-state `(cf_end_pose, cf_acts_20, cf_valid, cf_sealed, cf_excess_m)`."""
    snap = world.snapshot()
    tapes = _roll_cf_tapes(snap, target, frames=64)                     # (8, 64, 3)
    cf_end_pose = np.zeros((N_CF, 3), dtype=np.float32)
    cf_acts_20 = np.zeros((N_CF, 20, 3), dtype=np.float32)             # 4 hist (-1.6..0) + 16 fut (0..6.4)
    cf_valid = np.zeros(N_CF, dtype=np.float32)
    cf_sealed = np.zeros(N_CF, dtype=np.float32)
    cf_excess = np.zeros(N_CF, dtype=np.float32)

    ends_idx = np.arange(1, 17) * STEP_FRAMES - 1                      # 3, 7, ..., 63
    hist_5 = hist_poses_17[12:17]                                      # t = -1.6, -1.2, -0.8, -0.4, 0.0 s

    for ci in range(N_CF):
        w_sim = copy.deepcopy(world)
        fut_p = np.zeros((16, 3), dtype=np.float32)
        contacted = False
        for t in range(64):
            w_sim.step(tapes[ci, t])
            if (t + 1) % STEP_FRAMES == 0:
                fut_p[(t + 1) // STEP_FRAMES - 1] = [w_sim.xy[0], w_sim.xy[1], w_sim.yaw]
            if w_sim.contact is not None:
                contacted = True
                # Fill remaining poses with last pose for clean action shape
                rem = (t // STEP_FRAMES)
                fut_p[rem:] = [w_sim.xy[0], w_sim.xy[1], w_sim.yaw]
                break
        cf_end_pose[ci] = fut_p[-1]
        poses_21 = np.concatenate((hist_5, fut_p), axis=0)             # (21, 3)
        cf_acts_20[ci] = _body_odom_steps(poses_21)
        if contacted:
            continue
        v_st, sw_st, _ = belief.query_field(field_static, blocked_static, fut_p[-1:, :2])
        if sw_st[0] > 0.5 or not np.isfinite(v_st[0]):
            continue
        cf_valid[ci] = 1.0
        w_end = w_sim.walkers_xy()
        if len(w_end):
            f_dyn, b_dyn = belief.optimistic_field(target, walkers_xy=w_end)
            v_dyn, _, _ = belief.query_field(f_dyn, b_dyn, fut_p[-1:, :2])
            if not np.isfinite(v_dyn[0]):
                cf_sealed[ci] = 1.0
                cf_excess[ci] = float(MAX_EXCESS_M)
            else:
                cf_sealed[ci] = 0.0
                cf_excess[ci] = float(np.clip(v_dyn[0] - v_st[0], 0.0, MAX_EXCESS_M))
        else:
            cf_sealed[ci] = 0.0
            cf_excess[ci] = 0.0
    return cf_end_pose, cf_acts_20, cf_valid, cf_sealed, cf_excess


def _simulate_training_episode(args):
    """Run one blind-exploration episode on a disjoint training maze and extract keyframes + belief snapshots."""
    if len(args) == 8:
        set_name, maze_id, ep_slot, seed, n_walkers, kind, noisy_explore, dynamic = args
    else:
        set_name, maze_id, ep_slot, seed, n_walkers, kind, noisy_explore = args
        dynamic = False
    rng = np.random.default_rng(seed)

    ms = MazeSet(set_name)
    spec = ms.maze(maze_id)
    # Pick home & beacon: registered episode 0 for early slots (or slots 0..4 in dynamic mode), random for extra slots!
    try:
        ep = ms.episode(maze_id, 0)
        home_se2 = list(ep['home_se2_world'])
        beacon_xy = np.asarray(ep['beacon_xy_world'], dtype=float)
    except Exception:
        ep = None
        home_se2 = list(spec['geometry']['spawn_se2_world'])
        beacon_xy = None

    spec_run = spec | dict(procedural_seed=int(seed),
                           geometry=spec['geometry'] | dict(spawn_se2_world=home_se2))
    tmp_world = World(spec_run, home_se2, [])
    belief = _BeliefOracleGrid(tmp_world.geometry)
    use_rand_ep = (beacon_xy is None) or (ep_slot >= (5 if dynamic else 3))
    if use_rand_ep:
        # Sample well-separated random start & beacon inside the maze for maximum coverage!
        cands = belief.free_xy
        i0 = int(rng.integers(len(cands)))
        home_xy = cands[i0]
        home_se2 = [float(home_xy[0]), float(home_xy[1]), float(rng.uniform(-math.pi, math.pi))]
        dists = np.linalg.norm(cands - home_xy[None], axis=-1)
        far = np.where(dists >= max(2.2, float(dists.max()) * 0.55))[0]
        i1 = int(rng.choice(far)) if len(far) else int(dists.argmax())
        beacon_xy = cands[i1].astype(float)
        spec_run = spec | dict(procedural_seed=int(seed),
                               geometry=spec['geometry'] | dict(spawn_se2_world=home_se2))

    # Place real reactive/rude walkers (fixed in dynamic mode so rude slots 3..5 actually spawn walkers!)
    walkers_list = []
    if n_walkers > 0:
        ep_for_w = dict(home_se2_world=home_se2, beacon_xy_world=beacon_xy.tolist()) if (use_rand_ep or ep is None) else ep
        if dynamic or (ep is not None and ep_slot < 3):
            w_seed = moving.placement_seed(set_name, maze_id, 0, n_walkers) + int(ep_slot) * 997
            try:
                walkers_list = moving.place_obstacles(spec_run, ep_for_w, n_walkers, w_seed,
                                                      polite=(kind != 'rude'), reactive=(kind == 'reactive'))
            except Exception:
                walkers_list = []
    world = World(spec_run, home_se2, walkers_list)
    belief = _BeliefOracleGrid(world.geometry)
    home_xy = np.asarray(home_se2[:2], dtype=float)

    # Run blind optimistic-exploration round trip (outbound to beacon, then return to home)
    keyframes_sec = []                                                 # list of (36, 44) float32
    keyframes_pose = []                                                # list of (3,) float32
    keyframes_t = []                                                   # list of float32 seconds
    snapshots = []                                                     # list of dicts

    # Rolling 65-frame buffer for exact 0.4 s recent history & H-JEPA L2 macro-rollout encoding
    hist_sec_buf = []
    hist_pose_buf = []

    phase = 0                                                          # 0 = outbound -> beacon, 1 = inbound -> home
    target = beacon_xy.copy()
    last_kf_xy = None
    last_kf_yaw = None
    last_kf_frame = -999
    snap_stride_kf = 3
    next_snap_kf = 1
    detour_dir = None
    detour_until = -1
    last_standoff_snap_frame = -999

    max_frames = 1400                                                  # up to 140 s simulated
    field, blocked = None, None
    max_snaps = 28 if dynamic else 40

    for frame in range(max_frames):
        scan = world.scan()
        belief.integrate_scan(world.xy, world.yaw, scan[0], scan[1])
        sec_now = sectorize_lidar(scan[0], scan[1], n_sectors=36).astype(np.float32)
        pose_now = np.array([world.xy[0], world.xy[1], world.yaw], dtype=np.float32)
        if dynamic:
            hist_sec_buf.append(sec_now)
            hist_pose_buf.append(pose_now)
            if len(hist_sec_buf) > 65:
                del hist_sec_buf[:-65]
                del hist_pose_buf[:-65]

        # Record spatial keyframe (in dynamic mode, gate purely on motion/yaw so stationary stalls don't flood!)
        need_kf = (
            last_kf_xy is None
            or float(np.linalg.norm(world.xy - last_kf_xy)) >= 0.35
            or abs(wrap(world.yaw - last_kf_yaw)) >= math.radians(45.0)
            or ((not dynamic) and (frame - last_kf_frame) >= 16)
        )
        added_kf = False
        if need_kf and len(keyframes_sec) < 92:
            keyframes_sec.append(sec_now)
            keyframes_pose.append(pose_now)
            keyframes_t.append(float(frame * FRAME_S))
            last_kf_xy = world.xy.copy()
            last_kf_yaw = float(world.yaw)
            last_kf_frame = frame
            added_kf = True

        # Check if we should take a snapshot (normal spatial stride OR dynamic walker interaction/standoff!)
        w_xy_now = world.walkers_xy()
        near_walker = bool(len(w_xy_now) and float(np.linalg.norm(w_xy_now - world.xy[None], axis=-1).min()) < 2.2)
        standoff_trigger = (
            dynamic and near_walker and len(keyframes_sec) >= 1
            and (frame - last_standoff_snap_frame) >= 24
            and (world.waiting_frames > 0 or (kind == 'rude' and frame >= 16))
        )
        normal_trigger = added_kf and len(keyframes_sec) >= next_snap_kf
        if (normal_trigger or standoff_trigger) and len(snapshots) < max_snaps:
            if normal_trigger:
                next_snap_kf = len(keyframes_sec) + snap_stride_kf
            if standoff_trigger:
                last_standoff_snap_frame = frame

            field, blocked = belief.optimistic_field(target)
            # Sample 2 goals for static value (current target + 1 random goal in static mode; 1 target in dynamic mode to keep CF focused)
            goals_to_label = [(target.copy(), field, blocked, True)]
            if (not dynamic) or (len(snapshots) % 2 == 0 and not standoff_trigger):
                if len(belief.free_xy) >= 4:
                    g_rand = belief.free_xy[int(rng.integers(len(belief.free_xy)))].astype(float)
                    f_r, b_r = belief.optimistic_field(g_rand)
                    goals_to_label.append((g_rand, f_r, b_r, False))

            # Pre-gather recent 4 frames (-1.2, -0.8, -0.4, 0.0 s) & 17 L1 history poses (-6.4..0.0 s)
            if dynamic:
                def _hb(back_f):
                    i = max(len(hist_pose_buf) - 1 - back_f, 0)
                    return hist_sec_buf[i], hist_pose_buf[i]
                rec_secs = np.stack([_hb(b)[0] for b in (12, 8, 4, 0)], axis=0)          # (4, 36, 44)
                rec_poses = np.stack([_hb(b)[1] for b in (12, 8, 4, 0)], axis=0)         # (4, 3)
                l2_hist_secs = np.stack([_hb(16)[0], _hb(0)[0]], axis=0)                 # (2, 36, 44) for z2(-1.6), z2(0)
                hist_17 = np.stack([_hb(64 - 4 * i)[1] for i in range(17)], axis=0)      # (17, 3)

            for g_xy, f_g, b_g, is_primary in goals_to_label:
                q_list = [world.xy.copy()]
                angles = rng.uniform(-math.pi, math.pi, size=28)
                radii = rng.uniform(0.25, 2.60, size=28)
                loc_pts = world.xy[None] + np.stack((radii * np.cos(angles), radii * np.sin(angles)), axis=-1)
                loc_pts[:, 0] = np.clip(loc_pts[:, 0], belief.low[0] + 0.05, belief.high[0] - 0.05)
                loc_pts[:, 1] = np.clip(loc_pts[:, 1], belief.low[1] + 0.05, belief.high[1] - 0.05)
                q_list.extend(loc_pts)
                n_rem = N_QUERIES - len(q_list)
                n_free_q = n_rem // 2 + 2
                idx_f = rng.integers(len(belief.free_xy), size=n_free_q)
                q_list.extend(belief.free_xy[idx_f])
                n_any = N_QUERIES - len(q_list)
                any_pts = np.stack((
                    rng.uniform(belief.low[0] + 0.1, belief.high[0] - 0.1, size=n_any),
                    rng.uniform(belief.low[1] + 0.1, belief.high[1] - 0.1, size=n_any),
                ), axis=-1)
                q_list.extend(any_pts)
                q_xy = np.asarray(q_list[:N_QUERIES], dtype=np.float32)

                v_s, sw, sf = belief.query_field(f_g, b_g, q_xy)
                if not np.isfinite(v_s[0]):
                    continue
                snap_row = dict(
                    mem_len=len(keyframes_sec),
                    snap_t=float(frame * FRAME_S),
                    cur_pose=pose_now.copy(),
                    goal_xy=g_xy.astype(np.float32),
                    query_xy=q_xy,
                    v_star=np.where(np.isfinite(v_s), np.minimum(v_s, MAX_VALUE_M), -1.0).astype(np.float32),
                    seen_wall=sw,
                    seen_free=sf,
                )
                if dynamic:
                    cf_ep, cf_a20, cf_v, cf_sl, cf_ex = _simulate_cf_labels(world, belief, f_g, b_g, g_xy, hist_17)
                    snap_row.update(
                        rec_secs=rec_secs,
                        rec_poses=rec_poses,
                        l2_hist_secs=l2_hist_secs,
                        cf_end_pose=cf_ep,
                        cf_acts_20=cf_a20,
                        cf_valid=cf_v,
                        cf_sealed=cf_sl,
                        cf_excess=cf_ex,
                    )
                snapshots.append(snap_row)

        # Check arrival & switch outbound -> inbound
        if float(np.linalg.norm(world.xy - target)) < 0.35:
            if phase == 0:
                phase = 1
                target = home_xy.copy()
                field, blocked = belief.optimistic_field(target)
            else:
                break

        if len(keyframes_sec) >= 92:
            break

        # Recompute gradient every 4 frames (0.4 s) to steer blind explorer smoothly along belief-optimal path
        if field is None or frame % 4 == 0:
            # In dynamic mode, route around visible blocking walkers during offline data collection so rude episodes keep exploring!
            w_vis = w_xy_now if (dynamic and len(w_xy_now)) else None
            field, blocked = belief.optimistic_field(target, walkers_xy=w_vis)
            if w_vis is not None and not np.isfinite(belief.query_field(field, blocked, world.xy[None])[0][0]):
                field, blocked = belief.optimistic_field(target)

        # Optional noisy exploration detour (forces entering dead-ends & backtracking!)
        if noisy_explore and frame >= detour_until and rng.random() < 0.03:
            detour_dir = float(rng.uniform(-math.pi, math.pi))
            detour_until = frame + int(rng.integers(12, 30))

        # Choose safe local steering direction via steepest descent on optimistic field (strictly offline data gen!)
        best_b, best_score = world.yaw, float('inf')
        if noisy_explore and frame < detour_until and detour_dir is not None:
            cand_angles = [detour_dir, wrap(detour_dir + 0.4), wrap(detour_dir - 0.4)]
        else:
            cand_angles = np.linspace(-math.pi, math.pi, 24, endpoint=False)
        w_xy = w_xy_now
        for ang in cand_angles:
            ca, sa = math.cos(ang), math.sin(ang)
            probes = world.xy[None] + np.array([[0.22], [0.40], [0.58]]) * np.array([[ca, sa]])
            w_d = world.geometry.wall_distance(probes)
            if float(w_d.min()) < 0.27:
                continue
            if len(w_xy) and float(np.linalg.norm(w_xy[:, None] - probes[None], axis=-1).min()) < 0.62:
                continue
            v_p, sw_p, _ = belief.query_field(field, blocked, probes[1:2])
            if sw_p[0] > 0.5 or not np.isfinite(v_p[0]):
                continue
            # Mild centering preference so blind explorer hugs corridor centers cleanly
            sc = float(v_p[0]) + 0.35 * max(0.38 - float(w_d.min()), 0.0)
            if sc < best_score:
                best_score = sc
                best_b = float(ang)

        err = wrap(best_b - world.yaw)
        fwd = 0.38 * (math.cos(err) ** 2) * (1.0 if abs(err) < ALIGNED_RAD else 0.0)
        if not math.isfinite(best_score):
            fwd = 0.0
            err = 0.8
        cmd = np.array([fwd, 0.0, np.clip(TURN_GAIN * err, -0.8, 0.8)], dtype=np.float32)
        world.step(cmd)
        if world.contact is not None:
            break

    if not snapshots or len(keyframes_sec) < 3:
        return None
    return dict(
        set_name=set_name,
        maze_id=int(maze_id),
        ep_slot=int(ep_slot),
        sec=np.stack(keyframes_sec, axis=0),                           # (L, 36, 44) float32
        poses=np.stack(keyframes_pose, axis=0),                        # (L, 3) float32
        times=np.asarray(keyframes_t, dtype=np.float32),               # (L,) float32
        snapshots=snapshots,
    )


@torch.no_grad()
def _encode_split_dataset(maze_specs, *, world_path: str, readouts_path: str, out_dir: Path,
                          split_name: str, episodes_per_maze: int, workers: int, seed_base: int, device: torch.device):
    """Generate episodes in parallel on CPU, encode all keyframes once with frozen H-JEPA on GPU, and save."""
@torch.no_grad()
def _encode_split_dataset(maze_specs, *, world_path: str, readouts_path: str, out_dir: Path,
                          split_name: str, episodes_per_maze: int, workers: int, seed_base: int,
                          device: torch.device, dynamic: bool = False):
    """Generate episodes in parallel on CPU, encode all keyframes once with frozen H-JEPA on GPU, and save."""
    jobs = []
    for m_idx, (set_name, maze_id) in enumerate(maze_specs):
        for slot in range(episodes_per_maze):
            s = seed_base + m_idx * 100 + slot
            if dynamic:
                if slot == 0:
                    nw, kind, noisy = 0, 'none', False
                elif slot == 1:
                    nw, kind, noisy = 1, 'reactive', False
                elif slot == 2:
                    nw, kind, noisy = 2, 'reactive', False
                elif slot == 3:
                    nw, kind, noisy = 1, 'rude', False
                elif slot == 4:
                    nw, kind, noisy = 2, 'rude', False
                else:
                    nw, kind, noisy = 1, 'rude', True
                jobs.append((set_name, maze_id, slot, s, nw, kind, noisy, True))
            else:
                if slot % 3 == 0:
                    nw, kind = 0, 'none'
                elif slot % 3 == 1:
                    nw, kind = 1, 'reactive'
                else:
                    nw, kind = 2, ('rude' if slot >= 4 else 'reactive')
                noisy = (slot >= 3)
                jobs.append((set_name, maze_id, slot, s, nw, kind, noisy, False))

    t0 = time.time()
    episodes = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for res in ex.map(_simulate_training_episode, jobs, chunksize=4):
            if res is not None:
                episodes.append(res)
    t_sim = time.time() - t0

    # Encode all keyframes ONCE using frozen Spatial H-JEPA `encode_l1` (and L2 rollouts in dynamic mode)
    model, _ = load_spatial_hjepa(world_path, device)
    model.eval()
    rs = torch.load(readouts_path, map_location='cpu', weights_only=False)
    lid_mean = torch.from_numpy(rs['lid_mean'].astype(np.float32)).to(device)
    lid_spread = torch.from_numpy(rs['lid_spread'].astype(np.float32)).to(device)

    all_z1, all_poses, all_times = [], [], []
    ep_offsets = [0]
    snap_ep, snap_mem_len, snap_t = [], [], []
    snap_cur_pose, snap_goal, snap_qxy = [], [], []
    snap_v, snap_wall, snap_free = [], [], []
    snap_rec_z1, snap_rec_poses = [], []
    snap_cf_z2, snap_cf_pose, snap_cf_valid, snap_cf_sealed, snap_cf_excess = [], [], [], [], []

    def _enc_l1_np(sec_arr: np.ndarray) -> np.ndarray:
        sec_t = torch.from_numpy(sec_arr).to(device)
        xl = (sec_t - lid_mean) / lid_spread
        zs = []
        for j in range(0, len(xl), 64):
            chunk = xl[j:j + 64].unsqueeze(1)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
                z = model.encode_l1(chunk, target=False)[:, 0]
            zs.append(z.half().cpu().numpy())
        return np.concatenate(zs, axis=0)

    for ep_i, ep in enumerate(episodes):
        all_z1.append(_enc_l1_np(ep['sec']))
        all_poses.append(ep['poses'])
        all_times.append(ep['times'])
        ep_offsets.append(ep_offsets[-1] + len(ep['poses']))
        if not ep['snapshots']:
            continue

        if dynamic:
            n_sn = len(ep['snapshots'])
            # Batch encode all recent 4 frames for all snapshots in this episode
            rec_all = np.concatenate([sn['rec_secs'] for sn in ep['snapshots']], axis=0)      # (S*4, 36, 44)
            rec_z1_ep = _enc_l1_np(rec_all).reshape(n_sn, N_RECENT, 36, 128)
            # Batch encode L2 history z2(-1.6, 0.0) and roll out predicted ro2[:, -1] for all S*N_CF tapes
            l2_sec_all = np.concatenate([sn['l2_hist_secs'] for sn in ep['snapshots']], axis=0) # (S*2, 36, 44)
            l2_t = (torch.from_numpy(l2_sec_all).to(device) - lid_mean) / lid_spread
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
                z1_l2 = model.encode_l1(l2_t.unsqueeze(1), target=False)[:, 0]
                z2_l2 = model.l2.encode(z1_l2.unsqueeze(1), target=False)[:, 0]               # (S*2, 36, 128)
            z2_hist_ep = z2_l2.view(n_sn, 2, 36, 128)
            acts_ep = np.stack([sn['cf_acts_20'] for sn in ep['snapshots']], axis=0)          # (S, N_CF, 20, 3)
            z2_h_rep = z2_hist_ep.unsqueeze(1).expand(n_sn, N_CF, 2, 36, 128).reshape(n_sn * N_CF, 2, 36, 128)
            acts_flat = torch.from_numpy(acts_ep.reshape(n_sn * N_CF, 20, 3)).to(device)
            cf_z2_parts = []
            for j in range(0, len(acts_flat), 64):
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
                    m2 = model.l2.encode_macro(acts_flat[j:j + 64])
                    ro2 = model.l2.rollout(z2_h_rep[j:j + 64], m2, 4)[:, -1]                  # (B, 36, 128)
                cf_z2_parts.append(ro2.half().cpu().numpy())
            cf_z2_ep = np.concatenate(cf_z2_parts, axis=0).reshape(n_sn, N_CF, 36, 128)

        for si_loc, sn in enumerate(ep['snapshots']):
            snap_ep.append(ep_i)
            snap_mem_len.append(sn['mem_len'])
            snap_t.append(sn['snap_t'])
            snap_cur_pose.append(sn['cur_pose'])
            snap_goal.append(sn['goal_xy'])
            snap_qxy.append(sn['query_xy'])
            snap_v.append(sn['v_star'])
            snap_wall.append(sn['seen_wall'])
            snap_free.append(sn['seen_free'])
            if dynamic:
                snap_rec_z1.append(rec_z1_ep[si_loc])
                snap_rec_poses.append(sn['rec_poses'])
                snap_cf_z2.append(cf_z2_ep[si_loc])
                snap_cf_pose.append(sn['cf_end_pose'])
                snap_cf_valid.append(sn['cf_valid'])
                snap_cf_sealed.append(sn['cf_sealed'])
                snap_cf_excess.append(sn['cf_excess'])

    out_dir.mkdir(parents=True, exist_ok=True)
    z1_cat = np.concatenate(all_z1, axis=0)                            # (TotalKF, 36, 128) float16
    poses_cat = np.concatenate(all_poses, axis=0)                      # (TotalKF, 3) float32
    times_cat = np.concatenate(all_times, axis=0)                      # (TotalKF,) float32
    np.save(out_dir / f'{split_name}_z1.npy', z1_cat)
    meta = dict(
        ep_offsets=np.asarray(ep_offsets, dtype=np.int64),
        poses=poses_cat,
        times=times_cat,
        snap_ep=np.asarray(snap_ep, dtype=np.int32),
        snap_mem_len=np.asarray(snap_mem_len, dtype=np.int32),
        snap_t=np.asarray(snap_t, dtype=np.float32),
        snap_cur_pose=np.asarray(snap_cur_pose, dtype=np.float32),
        snap_goal=np.asarray(snap_goal, dtype=np.float32),
        snap_qxy=np.asarray(snap_qxy, dtype=np.float32),
        snap_v=np.asarray(snap_v, dtype=np.float32),
        snap_wall=np.asarray(snap_wall, dtype=np.float32),
        snap_free=np.asarray(snap_free, dtype=np.float32),
    )
    extra_info = {}
    if dynamic:
        rec_cat = np.stack(snap_rec_z1, axis=0)                        # (N_snap, 4, 36, 128) float16
        cf_z2_cat = np.stack(snap_cf_z2, axis=0)                       # (N_snap, 8, 36, 128) float16
        np.save(out_dir / f'{split_name}_rec_z1.npy', rec_cat)
        np.save(out_dir / f'{split_name}_cf_z2.npy', cf_z2_cat)
        cf_v_arr = np.asarray(snap_cf_valid, dtype=np.float32)
        cf_s_arr = np.asarray(snap_cf_sealed, dtype=np.float32)
        meta.update(
            snap_rec_poses=np.asarray(snap_rec_poses, dtype=np.float32),
            snap_cf_pose=np.asarray(snap_cf_pose, dtype=np.float32),
            snap_cf_valid=cf_v_arr,
            snap_cf_sealed=cf_s_arr,
            snap_cf_excess=np.asarray(snap_cf_excess, dtype=np.float32),
        )
        valid_mask = cf_v_arr > 0.5
        has_pair = ((cf_v_arr > 0.5) & (cf_s_arr > 0.5)).any(axis=1) & ((cf_v_arr > 0.5) & (cf_s_arr < 0.5)).any(axis=1)
        extra_info = dict(
            cf_valid_total=int(valid_mask.sum()),
            cf_sealed_rate=round(float(cf_s_arr[valid_mask].mean()), 4) if valid_mask.any() else 0.0,
            cf_contrast_snaps=int(has_pair.sum()),
        )
    np.savez(out_dir / f'{split_name}_meta.npz', **meta)
    info = dict(
        split=split_name,
        n_mazes=len(maze_specs),
        n_episodes=len(episodes),
        n_keyframes=int(len(z1_cat)),
        n_snapshots=int(len(snap_ep)),
        sim_s=round(t_sim, 1),
        total_s=round(time.time() - t0, 1),
        **extra_info,
    )
    print(json.dumps(info), flush=True)
    return info


class _SnapshotSplit:
    """GPU-resident `z1` (+ optional dynamic `rec_z1`/`cf_z2`) split loader with exact SO(2) rotation augmentation."""

    def __init__(self, data_dir: Path, split_name: str, device: torch.device, max_mem: int = 96):
        z1_np = np.load(data_dir / f'{split_name}_z1.npy')
        self.z1_dev = torch.from_numpy(z1_np).to(device)
        self.device = device
        m = np.load(data_dir / f'{split_name}_meta.npz')
        self.ep_offsets = m['ep_offsets']
        self.poses = m['poses']
        self.times = m['times'] if 'times' in m else None
        self.snap_ep = m['snap_ep']
        self.snap_mem_len = m['snap_mem_len']
        self.snap_t = m['snap_t'] if 'snap_t' in m else None
        self.snap_cur_pose = m['snap_cur_pose']
        self.snap_goal = m['snap_goal']
        self.snap_qxy = m['snap_qxy']
        self.snap_v = m['snap_v']
        self.snap_wall = m['snap_wall']
        self.snap_free = m['snap_free']
        self.max_mem = int(max_mem)
        self.n = int(len(self.snap_ep))

        cf_path = data_dir / f'{split_name}_cf_z2.npy'
        self.has_dynamic = cf_path.exists()
        if self.has_dynamic:
            self.rec_z1_dev = torch.from_numpy(np.load(data_dir / f'{split_name}_rec_z1.npy')).to(device)
            self.cf_z2_dev = torch.from_numpy(np.load(cf_path)).to(device)
            self.snap_rec_poses = m['snap_rec_poses']
            self.snap_cf_pose = m['snap_cf_pose']
            self.snap_cf_valid = m['snap_cf_valid']
            self.snap_cf_sealed = m['snap_cf_sealed']
            self.snap_cf_excess = m['snap_cf_excess']
        else:
            self.rec_z1_dev = None
            self.cf_z2_dev = None

    def collate(self, idxs: np.ndarray, rng: np.random.Generator, augment_rot: bool = True,
                only_last_mem: bool = False, include_dynamic: bool = False):
        bsz = len(idxs)
        lens = self.snap_mem_len[idxs]
        use_rec = bool(include_dynamic and self.has_dynamic)
        if only_last_mem:
            n_mem = N_RECENT if use_rec else 1
        else:
            extra_r = N_RECENT if use_rec else 0
            raw_m = int(min(self.max_mem, max(int(lens.max()) + extra_r, 1)))
            n_mem = int(min(self.max_mem, ((raw_m + 15) // 16) * 16))
        mem_idx = np.zeros((bsz, n_mem), dtype=np.int64)
        mem_is_rec = np.zeros((bsz, n_mem), dtype=bool)
        mem_rec_slot = np.zeros((bsz, n_mem), dtype=np.int64)
        mem_xy = np.zeros((bsz, n_mem, 2), dtype=np.float32)
        mem_yaw = np.zeros((bsz, n_mem), dtype=np.float32)
        mem_mask = np.zeros((bsz, n_mem), dtype=bool)
        mem_rec = np.zeros((bsz, n_mem), dtype=np.float32)
        mem_age = np.zeros((bsz, n_mem), dtype=np.float32)
        goal_xy = np.zeros((bsz, 2), dtype=np.float32)
        query_xy = np.zeros((bsz, N_QUERIES, 2), dtype=np.float32)
        v_star = self.snap_v[idxs].copy()
        s_wall = self.snap_wall[idxs].copy()
        s_free = self.snap_free[idxs].copy()

        if use_rec:
            cf_xy = np.zeros((bsz, N_CF, 2), dtype=np.float32)
            cf_yaw = np.zeros((bsz, N_CF), dtype=np.float32)
            cf_valid = self.snap_cf_valid[idxs].copy()
            cf_sealed = self.snap_cf_sealed[idxs].copy()
            cf_excess = self.snap_cf_excess[idxs].copy()

        rec_ages = np.array([1.2, 0.8, 0.4, 0.0], dtype=np.float32)

        for bi, si in enumerate(idxs):
            ep = int(self.snap_ep[si])
            off0 = int(self.ep_offsets[ep])
            mlen = int(self.snap_mem_len[si])
            cur = self.snap_cur_pose[si]
            phi = float(rng.uniform(-math.pi, math.pi)) if augment_rot else float(cur[2])
            c, s = math.cos(-phi), math.sin(-phi)

            if only_last_mem:
                if use_rec:
                    k_idxs = np.zeros((0,), dtype=np.int64)
                else:
                    k_idxs = np.array([off0 + mlen - 1], dtype=np.int64)
            else:
                cap_sp = (n_mem - N_RECENT) if use_rec else n_mem
                if mlen <= cap_sp:
                    k_idxs = np.arange(off0, off0 + mlen, dtype=np.int64)
                else:
                    k_idxs = np.linspace(off0, off0 + mlen - 1, cap_sp).round().astype(np.int64)

            k_len = len(k_idxs)
            tot_len = k_len + (N_RECENT if use_rec else 0)
            if k_len > 0:
                mem_idx[bi, :k_len] = k_idxs
                p_k = self.poses[k_idxs]
                dx = p_k[:, 0] - cur[0]
                dy = p_k[:, 1] - cur[1]
                mem_xy[bi, :k_len, 0] = c * dx - s * dy
                mem_xy[bi, :k_len, 1] = s * dx + c * dy
                mem_yaw[bi, :k_len] = ((p_k[:, 2] - phi + math.pi) % (2.0 * math.pi)) - math.pi
                if self.times is not None and self.snap_t is not None:
                    mem_age[bi, :k_len] = np.maximum(float(self.snap_t[si]) - self.times[k_idxs], 0.0)
            if use_rec:
                rp = self.snap_rec_poses[si]                           # (4, 3)
                rdx = rp[:, 0] - cur[0]
                rdy = rp[:, 1] - cur[1]
                mem_xy[bi, k_len:tot_len, 0] = c * rdx - s * rdy
                mem_xy[bi, k_len:tot_len, 1] = s * rdx + c * rdy
                mem_yaw[bi, k_len:tot_len] = ((rp[:, 2] - phi + math.pi) % (2.0 * math.pi)) - math.pi
                mem_age[bi, k_len:tot_len] = rec_ages
                mem_is_rec[bi, k_len:tot_len] = True
                mem_rec_slot[bi, k_len:tot_len] = np.arange(N_RECENT, dtype=np.int64)

            mem_mask[bi, :tot_len] = True
            mem_rec[bi, :tot_len] = np.linspace(0.0, 1.0, tot_len, dtype=np.float32) if tot_len > 1 else 1.0

            gdx = self.snap_goal[si, 0] - cur[0]
            gdy = self.snap_goal[si, 1] - cur[1]
            goal_xy[bi, 0] = c * gdx - s * gdy
            goal_xy[bi, 1] = s * gdx + c * gdy

            qdx = self.snap_qxy[si, :, 0] - cur[0]
            qdy = self.snap_qxy[si, :, 1] - cur[1]
            query_xy[bi, :, 0] = c * qdx - s * qdy
            query_xy[bi, :, 1] = s * qdx + c * qdy

            if use_rec:
                cp = self.snap_cf_pose[si]                             # (N_CF, 3)
                cdx = cp[:, 0] - cur[0]
                cdy = cp[:, 1] - cur[1]
                cf_xy[bi, :, 0] = c * cdx - s * cdy
                cf_xy[bi, :, 1] = s * cdx + c * cdy
                cf_yaw[bi, :] = ((cp[:, 2] - phi + math.pi) % (2.0 * math.pi)) - math.pi

        idx_t = torch.from_numpy(mem_idx).to(self.device)
        mem_z = self.z1_dev[idx_t].float()
        if use_rec:
            # Overlay the N_RECENT temporal latents in VRAM
            si_t = torch.from_numpy(idxs.astype(np.int64)).to(self.device)
            rec_z = self.rec_z1_dev[si_t].float()                      # (B, 4, 36, 128)
            is_r_t = torch.from_numpy(mem_is_rec).to(self.device)
            slot_t = torch.from_numpy(mem_rec_slot).to(self.device)
            b_idx = torch.arange(bsz, device=self.device)[:, None].expand(bsz, n_mem)
            mem_z = torch.where(is_r_t[:, :, None, None], rec_z[b_idx, slot_t], mem_z)
            cf_z2 = self.cf_z2_dev[si_t].float()                       # (B, N_CF, 36, 128)
            return (
                mem_z,
                torch.from_numpy(mem_xy).to(self.device),
                torch.from_numpy(mem_yaw).to(self.device),
                torch.from_numpy(mem_mask).to(self.device),
                torch.from_numpy(mem_rec).to(self.device),
                torch.from_numpy(mem_age).to(self.device),
                torch.from_numpy(goal_xy).to(self.device),
                torch.from_numpy(query_xy).to(self.device),
                torch.from_numpy(v_star).to(self.device),
                torch.from_numpy(s_wall).to(self.device),
                torch.from_numpy(s_free).to(self.device),
                torch.from_numpy(cf_xy).to(self.device),
                torch.from_numpy(cf_yaw).to(self.device),
                cf_z2,
                torch.from_numpy(cf_valid).to(self.device),
                torch.from_numpy(cf_sealed).to(self.device),
                torch.from_numpy(cf_excess).to(self.device),
            )
        return (
            mem_z,
            torch.from_numpy(mem_xy).to(self.device),
            torch.from_numpy(mem_yaw).to(self.device),
            torch.from_numpy(mem_mask).to(self.device),
            torch.from_numpy(mem_rec).to(self.device),
            torch.from_numpy(goal_xy).to(self.device),
            torch.from_numpy(query_xy).to(self.device),
            torch.from_numpy(v_star).to(self.device),
            torch.from_numpy(s_wall).to(self.device),
            torch.from_numpy(s_free).to(self.device),
        )


def _compute_losses(out: dict, query_xy: torch.Tensor, v_star: torch.Tensor,
                    s_wall: torch.Tensor, s_free: torch.Tensor):
    """Absolute belief-value loss + local advantage/ranking loss + auxiliary wall/free geometry loss."""
    v_hat = out['value_m']                                             # (B, Q)
    valid = v_star >= 0.0                                              # (B, Q)

    l_abs = F.smooth_l1_loss(v_hat[valid], v_star[valid], beta=0.25)

    dist_cur = torch.linalg.norm(query_xy, dim=-1)                     # (B, Q)
    loc_valid = valid & (dist_cur > 0.15) & (dist_cur <= 2.75) & valid[:, :1]
    adv_hat = v_hat - v_hat[:, :1]
    adv_tgt = v_star - v_star[:, :1]
    if loc_valid.any():
        l_adv = F.smooth_l1_loss(adv_hat[loc_valid], adv_tgt[loc_valid], beta=0.15)
    else:
        l_adv = torch.zeros((), device=v_hat.device)

    l_wall = F.binary_cross_entropy_with_logits(out['wall_logit'], s_wall)
    l_free = F.binary_cross_entropy_with_logits(out['free_logit'], s_free)
    loss = l_abs + 2.5 * l_adv + 0.25 * (l_wall + l_free)
    return loss, dict(l_abs=float(l_abs.item()), l_adv=float(l_adv.item()),
                      l_wall=float(l_wall.item()), l_free=float(l_free.item()))


def _compute_dynamic_losses(out_cf: dict, cf_valid: torch.Tensor, cf_sealed: torch.Tensor, cf_excess: torch.Tensor):
    """Counterfactual corridor-sealing BCE + within-snapshot sealed-vs-unsealed pairwise contrast + excess Huber."""
    valid = cf_valid > 0.5
    s_logit = out_cf['sealed_logit']                                   # (B, N_CF)
    exc_hat = out_cf['dyn_excess_m']                                   # (B, N_CF)
    zero = torch.zeros((), device=s_logit.device)

    l_seal = F.binary_cross_entropy_with_logits(s_logit[valid], cf_sealed[valid]) if valid.any() else zero
    unsealed = valid & (cf_sealed < 0.5)
    l_exc = F.smooth_l1_loss(exc_hat[unsealed], cf_excess[unsealed], beta=0.25) if unsealed.any() else zero

    # Within-snapshot pairwise counterfactual contrast: push sealed logits above unsealed logits!
    s_mask = valid & (cf_sealed > 0.5)
    u_mask = valid & (cf_sealed < 0.5)
    pair_m = s_mask[:, :, None] & u_mask[:, None, :]                   # (B, N_CF, N_CF)
    if pair_m.any():
        diff = s_logit[:, :, None] - s_logit[:, None, :]
        l_pair = F.softplus(1.5 - diff[pair_m]).mean()
    else:
        l_pair = zero

    loss = 1.5 * l_seal + 1.0 * l_pair + 0.5 * l_exc
    return loss, dict(l_seal=float(l_seal.item()), l_pair=float(l_pair.item()), l_exc=float(l_exc.item()))


def _binary_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    pos = y_true > 0.5
    n_pos, n_neg = int(pos.sum()), int((~pos).sum())
    if n_pos == 0 or n_neg == 0:
        return float('nan')
    order = np.argsort(y_score)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(y_score) + 1, dtype=np.float64)
    auc = (ranks[pos].sum() - n_pos * (n_pos + 1) / 2.0) / float(n_pos * n_neg)
    return float(auc)


@torch.no_grad()
def _eval_split(model: EpisodicLatentMemoryValue, split: _SnapshotSplit, device: torch.device,
                batch: int = 64, only_last_mem: bool = False) -> dict:
    model.eval()
    rng = np.random.default_rng(1234)
    abs_errs, adv_errs, v_trues, v_preds = [], [], [], []
    top1_ok, top1_tot = 0, 0
    wall_p, wall_y = [], []
    use_dyn = bool(model.cfg.use_dynamic_heads and split.has_dynamic)
    seal_p, seal_y, exc_errs = [], [], []
    pair_ok, pair_tot = 0, 0

    for j in range(0, split.n, batch):
        idxs = np.arange(j, min(j + batch, split.n))
        if use_dyn:
            (mz, mxy, myaw, mmask, mrec, mage, gxy, qxy, vs, sw, sf,
             cf_xy, cf_yaw, cf_z2, cf_v, cf_s, cf_ex) = split.collate(
                idxs, rng, augment_rot=False, only_last_mem=only_last_mem, include_dynamic=True,
            )
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
                ms = model.encode_memory(mz, mxy, myaw, mmask, gxy, mem_recency=mrec, mem_age_s=mage)
                out = model.decode_queries(ms, qxy, gxy)
                out_cf = model.decode_queries(ms, cf_xy, gxy, query_yaw=cf_yaw, query_z2=cf_z2)
            sp = torch.sigmoid(out_cf['sealed_logit'].float()).cpu().numpy()
            eh = out_cf['dyn_excess_m'].float().cpu().numpy()
            vn_cf = cf_v.cpu().numpy() > 0.5
            sy_cf = cf_s.cpu().numpy()
            ex_cf = cf_ex.cpu().numpy()
            if vn_cf.any():
                seal_p.append(sp[vn_cf])
                seal_y.append(sy_cf[vn_cf])
            un_cf = vn_cf & (sy_cf < 0.5)
            if un_cf.any():
                exc_errs.append(np.abs(eh[un_cf] - ex_cf[un_cf]))
            for bi in range(len(idxs)):
                sm = vn_cf[bi] & (sy_cf[bi] > 0.5)
                um = vn_cf[bi] & (sy_cf[bi] < 0.5)
                if sm.any() and um.any():
                    s_scores = sp[bi, sm][:, None]
                    u_scores = sp[bi, um][None, :]
                    pair_ok += int((s_scores > u_scores).sum())
                    pair_tot += int(sm.sum() * um.sum())
        else:
            mz, mxy, myaw, mmask, mrec, gxy, qxy, vs, sw, sf = split.collate(
                idxs, rng, augment_rot=False, only_last_mem=only_last_mem, include_dynamic=False,
            )
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
                out = model(mz, mxy, myaw, mmask, gxy, qxy, mem_recency=mrec)
        vh = out['value_m'].float().cpu().numpy()
        vn = vs.cpu().numpy()
        qn = qxy.cpu().numpy()
        wp = torch.sigmoid(out['wall_logit'].float()).cpu().numpy()

        valid = vn >= 0.0
        abs_errs.append(np.abs(vh[valid] - vn[valid]))
        v_trues.append(vn[valid])
        v_preds.append(vh[valid])
        wall_p.append(wp.reshape(-1))
        wall_y.append(sw.cpu().numpy().reshape(-1))

        d_cur = np.linalg.norm(qn, axis=-1)
        for bi in range(len(idxs)):
            loc = valid[bi] & (d_cur[bi] > 0.20) & (d_cur[bi] <= 2.75)
            if loc.sum() < 4 or not valid[bi, 0]:
                continue
            adv_h = vh[bi, loc] - vh[bi, 0]
            adv_t = vn[bi, loc] - vn[bi, 0]
            adv_errs.append(np.abs(adv_h - adv_t))
            pick = int(np.argmin(vh[bi, loc]))
            regret = float(vn[bi, loc][pick] - vn[bi, loc].min())
            top1_ok += int(regret <= 0.20)
            top1_tot += 1

    vt = np.concatenate(v_trues)
    vp = np.concatenate(v_preds)
    ss_res = float(np.sum((vt - vp) ** 2))
    ss_tot = float(np.sum((vt - vt.mean()) ** 2) + 1e-8)
    wp_all = np.concatenate(wall_p)
    wy_all = np.concatenate(wall_y)
    wall_acc = float(((wp_all > 0.5) == (wy_all > 0.5)).mean())
    res = dict(
        mae_m=round(float(np.concatenate(abs_errs).mean()), 4),
        r2=round(1.0 - ss_res / ss_tot, 4),
        adv_mae_m=round(float(np.concatenate(adv_errs).mean()), 4) if adv_errs else float('nan'),
        top1_acc=round(top1_ok / max(top1_tot, 1), 4),
        wall_acc=round(wall_acc, 4),
        n_snaps=split.n,
    )
    if use_dyn and seal_p:
        sp_all = np.concatenate(seal_p)
        sy_all = np.concatenate(seal_y)
        res.update(
            sealed_auroc=round(_binary_auroc(sy_all, sp_all), 4),
            sealed_pair_acc=round(pair_ok / max(pair_tot, 1), 4),
            sealed_pairs=int(pair_tot),
            sealed_rate=round(float(sy_all.mean()), 4),
            excess_mae_m=round(float(np.concatenate(exc_errs).mean()), 4) if exc_errs else float('nan'),
        )
    return res


def cmd_generate(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type == 'cuda':
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    tr = _encode_split_dataset(
        TRAIN_MAZE_SPECS, world_path=args.world, readouts_path=args.readouts, out_dir=out_dir,
        split_name='train', episodes_per_maze=args.episodes_per_maze, workers=args.workers,
        seed_base=10_000, device=device, dynamic=bool(args.dynamic),
    )
    dv = _encode_split_dataset(
        DEV_MAZE_SPECS, world_path=args.world, readouts_path=args.readouts, out_dir=out_dir,
        split_name='dev', episodes_per_maze=args.episodes_per_maze, workers=args.workers,
        seed_base=90_000, device=device, dynamic=bool(args.dynamic),
    )
    (out_dir / 'manifest.json').write_text(json.dumps(dict(
        world=args.world, readouts=args.readouts, dynamic=bool(args.dynamic), train=tr, dev=dv,
    ), indent=2) + '\n')


def cmd_train(args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type == 'cuda':
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)

    data_dir = Path(args.data)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    tr_split = _SnapshotSplit(data_dir, 'train', device=device, max_mem=args.max_mem)
    dv_split = _SnapshotSplit(data_dir, 'dev', device=device, max_mem=args.max_mem)
    use_dyn = bool(args.dynamic)
    if use_dyn and not tr_split.has_dynamic:
        raise ValueError(f'--dynamic requested but {data_dir} has no *_cf_z2.npy files')
    print(f'Loaded ELM dataset (dynamic={use_dyn}): train={tr_split.n} snaps ({len(tr_split.z1_dev)} kf), '
          f'dev={dv_split.n} snaps ({len(dv_split.z1_dev)} kf)', flush=True)

    cfg = EpisodicMemoryConfig(
        d_model=args.d_model, n_heads=args.n_heads,
        n_enc_layers=args.enc_layers, n_dec_layers=args.dec_layers,
        max_mem=args.max_mem, dropout=args.dropout,
        use_ray_index=bool(args.ray_index),
        use_time_age=use_dyn,
        use_dynamic_heads=use_dyn,
    )
    model = EpisodicLatentMemoryValue(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f'EpisodicLatentMemoryValue params={n_params/1e6:.2f}M cfg={cfg}', flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    steps_per_ep = max(1, (tr_split.n + args.batch - 1) // args.batch)
    total_steps = args.epochs * steps_per_ep
    warmup_steps = min(steps_per_ep * 2, total_steps // 10)

    def lr_fn(step):
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_fn)
    rng = np.random.default_rng(args.seed)
    best_score = float('inf')
    history = []
    t0 = time.time()

    for ep in range(1, args.epochs + 1):
        model.train()
        order = rng.permutation(tr_split.n)
        tr_loss_sum, tr_adv_sum, tr_seal_sum, n_b = 0.0, 0.0, 0.0, 0
        for j in range(0, tr_split.n, args.batch):
            idxs = order[j:j + args.batch]
            opt.zero_grad(set_to_none=True)
            if use_dyn:
                (mz, mxy, myaw, mmask, mrec, mage, gxy, qxy, vs, sw, sf,
                 cf_xy, cf_yaw, cf_z2, cf_v, cf_s, cf_ex) = tr_split.collate(
                    idxs, rng, augment_rot=True, include_dynamic=True,
                )
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
                    ms = model.encode_memory(mz, mxy, myaw, mmask, gxy, mem_recency=mrec, mem_age_s=mage)
                    out_st = model.decode_queries(ms, qxy, gxy)
                    out_cf = model.decode_queries(ms, cf_xy, gxy, query_yaw=cf_yaw, query_z2=cf_z2)
                    l_st, parts = _compute_losses(out_st, qxy, vs, sw, sf)
                    l_dyn, dparts = _compute_dynamic_losses(out_cf, cf_v, cf_s, cf_ex)
                    loss = l_st + float(args.dyn_weight) * l_dyn
                tr_seal_sum += dparts['l_seal']
            else:
                mz, mxy, myaw, mmask, mrec, gxy, qxy, vs, sw, sf = tr_split.collate(
                    idxs, rng, augment_rot=True, include_dynamic=False,
                )
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
                    out = model(mz, mxy, myaw, mmask, gxy, qxy, mem_recency=mrec)
                    loss, parts = _compute_losses(out, qxy, vs, sw, sf)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tr_loss_sum += float(loss.item())
            tr_adv_sum += parts['l_adv']
            n_b += 1

        if ep == 1 or ep % args.eval_every == 0 or ep == args.epochs:
            dv_m = _eval_split(model, dv_split, device, batch=args.batch, only_last_mem=False)
            dv_nomem = _eval_split(model, dv_split, device, batch=args.batch, only_last_mem=True)
            row = dict(
                epoch=ep, elapsed_s=round(time.time() - t0, 1),
                tr_loss=round(tr_loss_sum / max(n_b, 1), 4),
                tr_adv=round(tr_adv_sum / max(n_b, 1), 4),
                tr_seal=round(tr_seal_sum / max(n_b, 1), 4) if use_dyn else None,
                dev=dv_m, dev_no_memory=dv_nomem,
            )
            history.append(row)
            dyn_str = (f" | DYN auc={dv_m.get('sealed_auroc', float('nan')):.3f} "
                       f"pair={dv_m.get('sealed_pair_acc', float('nan')):.3f} "
                       f"exc={dv_m.get('excess_mae_m', float('nan')):.3f}m"
                       if use_dyn else '')
            print(f"ep={ep:02d} t={row['elapsed_s']:5.1f}s tr={row['tr_loss']:.3f} | "
                  f"DEV mae={dv_m['mae_m']:.3f}m r2={dv_m['r2']:.3f} adv={dv_m['adv_mae_m']:.3f}m "
                  f"top1={dv_m['top1_acc']:.3f} wall={dv_m['wall_acc']:.3f}{dyn_str} | "
                  f"NO_MEM mae={dv_nomem['mae_m']:.3f}m adv={dv_nomem['adv_mae_m']:.3f}m", flush=True)
            # Model selection: static adv_mae_m (+ dynamic sealing error if dynamic)
            score = dv_m['adv_mae_m'] + (0.4 * (1.0 - dv_m.get('sealed_pair_acc', 0.5)) if use_dyn else 0.0)
            if score < best_score:
                best_score = score
                torch.save(dict(config=model.config_dict(), model=model.state_dict(),
                                epoch=ep, best_dev=dv_m, dev_no_memory=dv_nomem, history=history),
                           out_dir / 'elm.pt')

    (out_dir / 'history.json').write_text(json.dumps(history, indent=2) + '\n')


def main():
    p = argparse.ArgumentParser(description='Disjoint dataset generation and training for ELM-V.')
    sub = p.add_subparsers(dest='cmd', required=True)

    g = sub.add_parser('generate')
    g.add_argument('--world', required=True)
    g.add_argument('--readouts', required=True)
    g.add_argument('--out', required=True)
    g.add_argument('--episodes-per-maze', type=int, default=6)
    g.add_argument('--workers', type=int, default=12)
    g.add_argument('--dynamic', action='store_true',
                   help='Generate v3 dynamic dataset with rude+reactive walkers, recent 0.4s frames, and CF L2 rollouts.')

    t = sub.add_parser('train')
    t.add_argument('--data', required=True)
    t.add_argument('--out', required=True)
    t.add_argument('--epochs', type=int, default=35)
    t.add_argument('--batch', type=int, default=64)
    t.add_argument('--lr', type=float, default=3e-4)
    t.add_argument('--d-model', type=int, default=192)
    t.add_argument('--n-heads', type=int, default=6)
    t.add_argument('--enc-layers', type=int, default=6)
    t.add_argument('--dec-layers', type=int, default=2)
    t.add_argument('--max-mem', type=int, default=96)
    t.add_argument('--dropout', type=float, default=0.05)
    t.add_argument('--ray-index', action='store_true')
    t.add_argument('--dynamic', action='store_true',
                   help='Train v3 dynamic heads (use_time_age + use_dynamic_heads) on dynamic dataset.')
    t.add_argument('--dyn-weight', type=float, default=0.6)
    t.add_argument('--eval-every', type=int, default=3)
    t.add_argument('--seed', type=int, default=0)

    args = p.parse_args()
    if args.cmd == 'generate':
        cmd_generate(args)
    else:
        cmd_train(args)


if __name__ == '__main__':
    main()

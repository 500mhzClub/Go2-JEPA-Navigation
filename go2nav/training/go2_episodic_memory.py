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
from go2nav.planning.sampling import ALIGNED_RAD, FRAME_S, RING_MOUNT_M, TURN_GAIN, wrap
from go2nav.sim import obstacles as moving
from go2nav.sim.kinematic import World
from go2nav.training.go2_spatial_hjepa import load_spatial_hjepa

BELIEF_RES_M = 0.10
BELIEF_HARD_M = 0.20
BELIEF_SOFT_M = 0.30
BELIEF_SOFT_COST = 4.0
MAX_VALUE_M = 25.0
N_QUERIES = 48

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

    def optimistic_field(self, goal_xy: np.ndarray):
        """Compute exact optimistic geodesic distance field `d_opt(cell, goal | O_{0:t})` via `MCP_Geometric`."""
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


def _simulate_training_episode(args):
    """Run one blind-exploration episode on a disjoint training maze and extract keyframes + belief snapshots."""
    set_name, maze_id, ep_slot, seed, n_walkers, kind, noisy_explore = args
    rng = np.random.default_rng(seed)

    ms = MazeSet(set_name)
    spec = ms.maze(maze_id)
    # Pick home & beacon: ep_slot 0..2 use registered episode 0, others sample random reachable start/beacon!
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
    if beacon_xy is None or ep_slot >= 3:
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

    # Place real reactive/rude walkers if requested (for realistic dynamic LiDAR latents!)
    walkers_list = []
    if n_walkers > 0 and ep is not None and ep_slot < 3:
        w_seed = moving.placement_seed(set_name, maze_id, 0, n_walkers) + int(ep_slot) * 997
        walkers_list = moving.place_obstacles(spec_run, ep, n_walkers, w_seed,
                                              polite=(kind != 'rude'), reactive=(kind == 'reactive'))
    world = World(spec_run, home_se2, walkers_list)
    belief = _BeliefOracleGrid(world.geometry)
    home_xy = np.asarray(home_se2[:2], dtype=float)

    # Run blind optimistic-exploration round trip (outbound to beacon, then return to home)
    keyframes_sec = []                                                 # list of (36, 44) float32
    keyframes_pose = []                                                # list of (3,) float32
    snapshots = []                                                     # list of dicts (mem_len, goal_xy, q_xy, v, w, f)

    phase = 0                                                          # 0 = outbound -> beacon, 1 = inbound -> home
    target = beacon_xy.copy()
    last_kf_xy = None
    last_kf_yaw = None
    last_kf_frame = -999
    snap_stride_kf = 3
    next_snap_kf = 1
    detour_dir = None
    detour_until = -1

    max_frames = 1400                                                  # up to 140 s simulated
    field, blocked = None, None

    for frame in range(max_frames):
        scan = world.scan()
        belief.integrate_scan(world.xy, world.yaw, scan[0], scan[1])

        # Record a keyframe every 0.35 m OR 45 deg OR 1.6 s (up to 96 keyframes)
        need_kf = (
            last_kf_xy is None
            or float(np.linalg.norm(world.xy - last_kf_xy)) >= 0.35
            or abs(wrap(world.yaw - last_kf_yaw)) >= math.radians(45.0)
            or (frame - last_kf_frame) >= 16
        )
        if need_kf and len(keyframes_sec) < 96:
            sec = sectorize_lidar(scan[0], scan[1], n_sectors=36).astype(np.float32)
            keyframes_sec.append(sec)
            keyframes_pose.append(np.array([world.xy[0], world.xy[1], world.yaw], dtype=np.float32))
            last_kf_xy = world.xy.copy()
            last_kf_yaw = float(world.yaw)
            last_kf_frame = frame

            # Recompute belief-state optimistic field for current target
            field, blocked = belief.optimistic_field(target)

            # Extract supervised belief-state snapshot every `snap_stride_kf` keyframes (outbound + inbound)!
            if len(keyframes_sec) >= next_snap_kf and len(snapshots) < 40:
                next_snap_kf = len(keyframes_sec) + snap_stride_kf
                # Sample 2 goals: actual current target + 1 random distant maze goal!
                goals_to_label = [(target.copy(), field, blocked)]
                if len(belief.free_xy) >= 4:
                    g_rand = belief.free_xy[int(rng.integers(len(belief.free_xy)))].astype(float)
                    f_r, b_r = belief.optimistic_field(g_rand)
                    goals_to_label.append((g_rand, f_r, b_r))

                for g_xy, f_g, b_g in goals_to_label:
                    # Build Q=48 queries: q[0]=current xy, 28 local (0.25..2.6m), 19 global maze points
                    q_list = [world.xy.copy()]
                    # Local ring/fan queries around current pose (matching 6.4s MPC endpoints!)
                    angles = rng.uniform(-math.pi, math.pi, size=28)
                    radii = rng.uniform(0.25, 2.60, size=28)
                    loc_pts = world.xy[None] + np.stack((radii * np.cos(angles), radii * np.sin(angles)), axis=-1)
                    loc_pts[:, 0] = np.clip(loc_pts[:, 0], belief.low[0] + 0.05, belief.high[0] - 0.05)
                    loc_pts[:, 1] = np.clip(loc_pts[:, 1], belief.low[1] + 0.05, belief.high[1] - 0.05)
                    q_list.extend(loc_pts)
                    # Global queries: mix of free cells + random maze cells (including seen walls!)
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
                    # Skip degenerate snapshots where current pose itself is disconnected
                    if not np.isfinite(v_s[0]):
                        continue
                    snapshots.append(dict(
                        mem_len=len(keyframes_sec),
                        cur_pose=np.array([world.xy[0], world.xy[1], world.yaw], dtype=np.float32),
                        goal_xy=g_xy.astype(np.float32),
                        query_xy=q_xy,
                        v_star=np.where(np.isfinite(v_s), np.minimum(v_s, MAX_VALUE_M), -1.0).astype(np.float32),
                        seen_wall=sw,
                        seen_free=sf,
                    ))

        # Check arrival & switch outbound -> inbound
        if float(np.linalg.norm(world.xy - target)) < 0.35:
            if phase == 0:
                phase = 1
                target = home_xy.copy()
                field, blocked = belief.optimistic_field(target)
            else:
                break

        if len(keyframes_sec) >= 96:
            break

        # Recompute gradient every 4 frames (0.4 s) to steer blind explorer smoothly along belief-optimal path
        if field is None or frame % 4 == 0:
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
        w_xy = world.walkers_xy()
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
        snapshots=snapshots,
    )


@torch.no_grad()
def _encode_split_dataset(maze_specs, *, world_path: str, readouts_path: str, out_dir: Path,
                          split_name: str, episodes_per_maze: int, workers: int, seed_base: int, device: torch.device):
    """Generate episodes in parallel on CPU, encode all keyframes once with frozen H-JEPA on GPU, and save."""
    jobs = []
    for m_idx, (set_name, maze_id) in enumerate(maze_specs):
        for slot in range(episodes_per_maze):
            s = seed_base + m_idx * 100 + slot
            if slot % 3 == 0:
                nw, kind = 0, 'none'
            elif slot % 3 == 1:
                nw, kind = 1, 'reactive'
            else:
                nw, kind = 2, ('rude' if slot >= 4 else 'reactive')
            noisy = (slot >= 3)
            jobs.append((set_name, maze_id, slot, s, nw, kind, noisy))

    t0 = time.time()
    episodes = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for res in ex.map(_simulate_training_episode, jobs, chunksize=4):
            if res is not None:
                episodes.append(res)
    t_sim = time.time() - t0

    # Encode all keyframes ONCE using frozen Spatial H-JEPA `encode_l1`
    model, _ = load_spatial_hjepa(world_path, device)
    model.eval()
    rs = torch.load(readouts_path, map_location='cpu', weights_only=False)
    lid_mean = torch.from_numpy(rs['lid_mean'].astype(np.float32)).to(device)
    lid_spread = torch.from_numpy(rs['lid_spread'].astype(np.float32)).to(device)

    all_z1 = []
    all_poses = []
    ep_offsets = [0]
    snap_ep = []
    snap_mem_len = []
    snap_cur_pose = []
    snap_goal = []
    snap_qxy = []
    snap_v = []
    snap_wall = []
    snap_free = []

    for ep_i, ep in enumerate(episodes):
        sec_t = torch.from_numpy(ep['sec']).to(device)                 # (L, 36, 44)
        xl = (sec_t - lid_mean) / lid_spread
        # Batch through encode_l1 in chunks of 64
        zs = []
        for j in range(0, len(xl), 64):
            chunk = xl[j:j + 64].unsqueeze(1)                          # (B, 1, 36, 44)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
                z = model.encode_l1(chunk, target=False)[:, 0]         # (B, 36, 128)
            zs.append(z.half().cpu().numpy())
        all_z1.append(np.concatenate(zs, axis=0))
        all_poses.append(ep['poses'])
        ep_offsets.append(ep_offsets[-1] + len(ep['poses']))
        for sn in ep['snapshots']:
            snap_ep.append(ep_i)
            snap_mem_len.append(sn['mem_len'])
            snap_cur_pose.append(sn['cur_pose'])
            snap_goal.append(sn['goal_xy'])
            snap_qxy.append(sn['query_xy'])
            snap_v.append(sn['v_star'])
            snap_wall.append(sn['seen_wall'])
            snap_free.append(sn['seen_free'])

    out_dir.mkdir(parents=True, exist_ok=True)
    z1_cat = np.concatenate(all_z1, axis=0)                            # (TotalKF, 36, 128) float16
    poses_cat = np.concatenate(all_poses, axis=0)                      # (TotalKF, 3) float32
    np.save(out_dir / f'{split_name}_z1.npy', z1_cat)
    np.savez(
        out_dir / f'{split_name}_meta.npz',
        ep_offsets=np.asarray(ep_offsets, dtype=np.int64),
        poses=poses_cat,
        snap_ep=np.asarray(snap_ep, dtype=np.int32),
        snap_mem_len=np.asarray(snap_mem_len, dtype=np.int32),
        snap_cur_pose=np.asarray(snap_cur_pose, dtype=np.float32),
        snap_goal=np.asarray(snap_goal, dtype=np.float32),
        snap_qxy=np.asarray(snap_qxy, dtype=np.float32),
        snap_v=np.asarray(snap_v, dtype=np.float32),
        snap_wall=np.asarray(snap_wall, dtype=np.float32),
        snap_free=np.asarray(snap_free, dtype=np.float32),
    )
    info = dict(
        split=split_name,
        n_mazes=len(maze_specs),
        n_episodes=len(episodes),
        n_keyframes=int(len(z1_cat)),
        n_snapshots=int(len(snap_ep)),
        sim_s=round(t_sim, 1),
        total_s=round(time.time() - t0, 1),
    )
    print(json.dumps(info), flush=True)
    return info


class _SnapshotSplit:
    """GPU-resident `z1` split loader with exact continuous SO(2) ego-frame rotation augmentation."""

    def __init__(self, data_dir: Path, split_name: str, device: torch.device, max_mem: int = 96):
        z1_np = np.load(data_dir / f'{split_name}_z1.npy')             # float16 (~325 MB train)
        self.z1_dev = torch.from_numpy(z1_np).to(device)               # keep directly in VRAM!
        self.device = device
        m = np.load(data_dir / f'{split_name}_meta.npz')
        self.ep_offsets = m['ep_offsets']
        self.poses = m['poses']
        self.snap_ep = m['snap_ep']
        self.snap_mem_len = m['snap_mem_len']
        self.snap_cur_pose = m['snap_cur_pose']
        self.snap_goal = m['snap_goal']
        self.snap_qxy = m['snap_qxy']
        self.snap_v = m['snap_v']
        self.snap_wall = m['snap_wall']
        self.snap_free = m['snap_free']
        self.max_mem = int(max_mem)
        self.n = int(len(self.snap_ep))

    def collate(self, idxs: np.ndarray, rng: np.random.Generator, augment_rot: bool = True,
                only_last_mem: bool = False):
        bsz = len(idxs)
        lens = self.snap_mem_len[idxs]
        if only_last_mem:
            n_mem = 1
        else:
            raw_m = int(min(self.max_mem, max(int(lens.max()), 1)))
            n_mem = int(min(self.max_mem, ((raw_m + 15) // 16) * 16))  # bucket to multiples of 16
        mem_idx = np.zeros((bsz, n_mem), dtype=np.int64)
        mem_xy = np.zeros((bsz, n_mem, 2), dtype=np.float32)
        mem_yaw = np.zeros((bsz, n_mem), dtype=np.float32)
        mem_mask = np.zeros((bsz, n_mem), dtype=bool)
        mem_rec = np.zeros((bsz, n_mem), dtype=np.float32)
        goal_xy = np.zeros((bsz, 2), dtype=np.float32)
        query_xy = np.zeros((bsz, N_QUERIES, 2), dtype=np.float32)
        v_star = self.snap_v[idxs].copy()
        s_wall = self.snap_wall[idxs].copy()
        s_free = self.snap_free[idxs].copy()

        for bi, si in enumerate(idxs):
            ep = int(self.snap_ep[si])
            off0 = int(self.ep_offsets[ep])
            mlen = int(self.snap_mem_len[si])
            cur = self.snap_cur_pose[si]
            phi = float(rng.uniform(-math.pi, math.pi)) if augment_rot else float(cur[2])
            c, s = math.cos(-phi), math.sin(-phi)

            if only_last_mem:
                k_idxs = np.array([off0 + mlen - 1], dtype=np.int64)
            elif mlen <= n_mem:
                k_idxs = np.arange(off0, off0 + mlen, dtype=np.int64)
            else:
                k_idxs = np.linspace(off0, off0 + mlen - 1, n_mem).round().astype(np.int64)

            k_len = len(k_idxs)
            mem_idx[bi, :k_len] = k_idxs
            p_k = self.poses[k_idxs]
            dx = p_k[:, 0] - cur[0]
            dy = p_k[:, 1] - cur[1]
            mem_xy[bi, :k_len, 0] = c * dx - s * dy
            mem_xy[bi, :k_len, 1] = s * dx + c * dy
            mem_yaw[bi, :k_len] = ((p_k[:, 2] - phi + math.pi) % (2.0 * math.pi)) - math.pi
            mem_mask[bi, :k_len] = True
            mem_rec[bi, :k_len] = np.linspace(0.0, 1.0, k_len, dtype=np.float32) if k_len > 1 else 1.0

            gdx = self.snap_goal[si, 0] - cur[0]
            gdy = self.snap_goal[si, 1] - cur[1]
            goal_xy[bi, 0] = c * gdx - s * gdy
            goal_xy[bi, 1] = s * gdx + c * gdy

            qdx = self.snap_qxy[si, :, 0] - cur[0]
            qdy = self.snap_qxy[si, :, 1] - cur[1]
            query_xy[bi, :, 0] = c * qdx - s * qdy
            query_xy[bi, :, 1] = s * qdx + c * qdy

        idx_t = torch.from_numpy(mem_idx).to(self.device)
        mem_z = self.z1_dev[idx_t].float()                             # zero-copy gather directly in VRAM!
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

    # 1. Absolute geodesic value Huber loss
    l_abs = F.smooth_l1_loss(v_hat[valid], v_star[valid], beta=0.25)

    # 2. Local progress / advantage loss relative to q[0] (current robot pose!) — directly sharpens MPC argmin!
    dist_cur = torch.linalg.norm(query_xy, dim=-1)                     # (B, Q)
    loc_valid = valid & (dist_cur > 0.15) & (dist_cur <= 2.75) & valid[:, :1]
    adv_hat = v_hat - v_hat[:, :1]
    adv_tgt = v_star - v_star[:, :1]
    if loc_valid.any():
        l_adv = F.smooth_l1_loss(adv_hat[loc_valid], adv_tgt[loc_valid], beta=0.15)
    else:
        l_adv = torch.zeros((), device=v_hat.device)

    # 3. Auxiliary wall/free geometry BCE (zero grid at inference, anchors frozen H-JEPA spatial decoding!)
    l_wall = F.binary_cross_entropy_with_logits(out['wall_logit'], s_wall)
    l_free = F.binary_cross_entropy_with_logits(out['free_logit'], s_free)
    loss = l_abs + 2.5 * l_adv + 0.25 * (l_wall + l_free)
    return loss, dict(l_abs=float(l_abs.item()), l_adv=float(l_adv.item()),
                      l_wall=float(l_wall.item()), l_free=float(l_free.item()))


@torch.no_grad()
def _eval_split(model: EpisodicLatentMemoryValue, split: _SnapshotSplit, device: torch.device,
                batch: int = 64, only_last_mem: bool = False) -> dict:
    model.eval()
    rng = np.random.default_rng(1234)
    abs_errs, adv_errs, v_trues, v_preds = [], [], [], []
    top1_ok, top1_tot = 0, 0
    wall_p, wall_y = [], []

    for j in range(0, split.n, batch):
        idxs = np.arange(j, min(j + batch, split.n))
        mz, mxy, myaw, mmask, mrec, gxy, qxy, vs, sw, sf = split.collate(
            idxs, rng, augment_rot=False, only_last_mem=only_last_mem,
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

        # Local advantage MAE & top-1 decision accuracy (is argmin_local V_hat within 0.20 m of optimal V*?)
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
    return dict(
        mae_m=round(float(np.concatenate(abs_errs).mean()), 4),
        r2=round(1.0 - ss_res / ss_tot, 4),
        adv_mae_m=round(float(np.concatenate(adv_errs).mean()), 4) if adv_errs else float('nan'),
        top1_acc=round(top1_ok / max(top1_tot, 1), 4),
        wall_acc=round(wall_acc, 4),
        n_snaps=split.n,
    )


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
        seed_base=10_000, device=device,
    )
    dv = _encode_split_dataset(
        DEV_MAZE_SPECS, world_path=args.world, readouts_path=args.readouts, out_dir=out_dir,
        split_name='dev', episodes_per_maze=args.episodes_per_maze, workers=args.workers,
        seed_base=90_000, device=device,
    )
    (out_dir / 'manifest.json').write_text(json.dumps(dict(
        world=args.world, readouts=args.readouts, train=tr, dev=dv,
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
    print(f'Loaded ELM dataset: train={tr_split.n} snaps ({len(tr_split.z1_dev)} kf), dev={dv_split.n} snaps ({len(dv_split.z1_dev)} kf)', flush=True)

    cfg = EpisodicMemoryConfig(
        d_model=args.d_model, n_heads=args.n_heads,
        n_enc_layers=args.enc_layers, n_dec_layers=args.dec_layers,
        max_mem=args.max_mem, dropout=args.dropout,
        use_ray_index=bool(args.ray_index),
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
    best_adv = float('inf')
    history = []
    t0 = time.time()

    for ep in range(1, args.epochs + 1):
        model.train()
        order = rng.permutation(tr_split.n)
        tr_loss_sum, tr_adv_sum, n_b = 0.0, 0.0, 0
        for j in range(0, tr_split.n, args.batch):
            idxs = order[j:j + args.batch]
            mz, mxy, myaw, mmask, mrec, gxy, qxy, vs, sw, sf = tr_split.collate(idxs, rng, augment_rot=True)

            opt.zero_grad(set_to_none=True)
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
                dev=dv_m, dev_no_memory=dv_nomem,
            )
            history.append(row)
            print(f"ep={ep:02d} t={row['elapsed_s']:5.1f}s tr={row['tr_loss']:.3f} | "
                  f"DEV mae={dv_m['mae_m']:.3f}m r2={dv_m['r2']:.3f} adv={dv_m['adv_mae_m']:.3f}m top1={dv_m['top1_acc']:.3f} wall={dv_m['wall_acc']:.3f} | "
                  f"NO_MEM mae={dv_nomem['mae_m']:.3f}m adv={dv_nomem['adv_mae_m']:.3f}m top1={dv_nomem['top1_acc']:.3f}", flush=True)
            if dv_m['adv_mae_m'] < best_adv:
                best_adv = dv_m['adv_mae_m']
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
    t.add_argument('--eval-every', type=int, default=3)
    t.add_argument('--seed', type=int, default=0)

    args = p.parse_args()
    if args.cmd == 'generate':
        cmd_generate(args)
    else:
        cmd_train(args)


if __name__ == '__main__':
    main()

"""Zero-Map, Zero-Grid Pure-Latent Spatial H-JEPA Planner (`mapfree_hjepa:`, `mapfree_hjepa_zeroact:`).

Strictly onboard sensors + robot odometry + `(target_xy)` goal coordinates:
- **ZERO prior floorplan** (never receives `world.geometry` or `Fields`),
- **ZERO occupancy grid & ZERO dense map**,
- **ZERO `(x, y)` walker labels even in the readout**: `TotalClearance360Readout` is trained 100%
  self-supervised on raw onboard 360° LiDAR minimum body-rectangle clearance `min(wall, walker)`,
- Exact `recover` rule on the instantaneous single-scan shield (preventing planner blinding when an
  obstacle is temporarily inside the safety margin),
- Lightweight **online topological waypoint graph** (`~10–30` visited odometry nodes + unexplored
  open-corridor stubs from instantaneous LiDAR) so the robot explores blind mazes systematically
  and returns home cleanly along traversed corridors — zero occupancy grid, zero prior map!
"""
import heapq
import math
import os
from pathlib import Path

import numpy as np
import torch

from go2nav.models.mm_spatial_jepa import (
    LIDAR_MAX_M,
    LIDAR_RAYS,
    lidar_sector_azimuths,
    sectorize_lidar,
)
from go2nav.planning.sampling import (
    ALIGNED_RAD,
    ARRIVE_M,
    CLEARANCE_RATE,
    FLOOR_M,
    FRAME_S,
    KNOT_FRAMES,
    MIN_APPROACH_M_S,
    NEAR_M,
    REPLAN_FRAMES,
    REVERSE_M_S,
    RING_MOUNT_M,
    SIGMA,
    SOFT_M,
    SPEEDS,
    TURN_GAIN,
    V_REF,
    advance,
    integrate,
    limit,
    wrap,
)
from go2nav.sim import kinematic as kin
from go2nav.training.go2_mm_jepa import GAP_CAP_M, Clearance360Readout
from go2nav.training.go2_spatial_hjepa import STEP_FRAMES, load_spatial_hjepa

_RAY_AZ = np.linspace(-np.pi, np.pi, LIDAR_RAYS, endpoint=False, dtype=np.float32)
_RAY_COS = np.cos(_RAY_AZ)
_RAY_SIN = np.sin(_RAY_AZ)


def lidar_total_clearance_from_raw(ranges_m: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """100% self-supervised total obstacle clearance `min(wall, walker)` directly from raw 360° LiDAR rays."""
    r = np.where(np.asarray(valid, bool), np.clip(np.asarray(ranges_m, np.float32), 0.08, LIDAR_MAX_M), LIDAR_MAX_M)
    orig = r.shape[:-1]
    pts = np.stack((RING_MOUNT_M + r * _RAY_COS, r * _RAY_SIN), axis=-1)
    zeros_xy = np.zeros((*orig, 1, 2), dtype=np.float32)
    zeros_y = np.zeros((*orig, 1), dtype=np.float32)
    gaps = kin.rectangle_gap(pts, zeros_xy, zeros_y)
    return np.clip(gaps.min(axis=-1), 0.0, GAP_CAP_M).astype(np.float32)


def lidar_total_clearance_from_norm(lid_norm: np.ndarray, lid_mean: np.ndarray, lid_spread: np.ndarray) -> np.ndarray:
    """100% self-supervised total obstacle clearance `min(wall, walker)` from normalized 36-sector LiDAR tensors."""
    raw = lid_norm.astype(np.float32) * lid_spread.astype(np.float32) + lid_mean.astype(np.float32)
    orig = raw.shape[:-2]
    r = np.clip(raw[..., 20:40], 0.0, 1.0).reshape(*orig, LIDAR_RAYS) * LIDAR_MAX_M
    pts = np.stack((RING_MOUNT_M + r * _RAY_COS, r * _RAY_SIN), axis=-1)
    zeros_xy = np.zeros((*orig, 1, 2), dtype=np.float32)
    zeros_y = np.zeros((*orig, 1), dtype=np.float32)
    gaps = kin.rectangle_gap(pts, zeros_xy, zeros_y)
    return np.clip(gaps.min(axis=-1), 0.0, GAP_CAP_M).astype(np.float32)


def _body_odom_batch(poses: np.ndarray) -> np.ndarray:
    dx = poses[..., 1:, 0] - poses[..., :-1, 0]
    dy = poses[..., 1:, 1] - poses[..., :-1, 1]
    dyaw = (poses[..., 1:, 2] - poses[..., :-1, 2] + np.pi) % (2.0 * np.pi) - np.pi
    mid = poses[..., :-1, 2] + 0.5 * dyaw
    cm, sm = np.cos(mid), np.sin(mid)
    return np.stack((cm * dx + sm * dy, -sm * dx + cm * dy, dyaw), axis=-1).astype(np.float32)


class OnlineTopologicalMemory:
    """Zero-grid online topological waypoint graph built strictly from robot odometry + current LiDAR rays.

    Stores only sparse visited poses (`~10–30` nodes per maze) + connected traversed edges + open-corridor
    frontier stubs seen from those nodes. Zero prior floorplan, zero occupancy grid!
    """

    def __init__(self, node_spacing_m: float = 0.70, frontier_clear_m: float = 0.48):
        self.node_spacing_m = float(node_spacing_m)
        self.frontier_clear_m = float(frontier_clear_m)
        self.nodes = []                                                # list of np.ndarray (2,)
        self.node_last_visit = []                                      # step counter when each node was last visited
        self.edges = []                                                # list of dict[int, float]
        self.frontiers = []                                            # list of dict(xy, parent, visited, cooldown, stalls)
        self.last_node = None
        self.tick = 0

    def _nearest_node(self, xy: np.ndarray):
        if not self.nodes:
            return None, float('inf')
        arr = np.asarray(self.nodes, dtype=float)
        dists = np.linalg.norm(arr - xy[None], axis=-1)
        idx = int(dists.argmin())
        return idx, float(dists[idx])

    def _add_edge(self, u: int, v: int):
        if u is None or v is None or u == v:
            return
        d = float(np.linalg.norm(self.nodes[u] - self.nodes[v]))
        self.edges[u][v] = min(self.edges[u].get(v, d), d)
        self.edges[v][u] = min(self.edges[v].get(u, d), d)

    def update(self, xy: np.ndarray, yaw: float, open_rays: list, ray_clear_fn=None, pt_clear_fn=None):
        """Update sparse topological graph with current odometry pose and open instantaneous-LiDAR rays.

        Args:
            xy: `(2,)` current robot odometry position.
            yaw: current robot heading.
            open_rays: list of `(world_bearing, range_m)` open corridor rays from current single LiDAR scan.
            ray_clear_fn: optional callable `(pt_xy) -> bool` checking line-of-sight in current scan.
            pt_clear_fn: optional callable `(pt_xy) -> bool` checking point body-clearance against current scan.
        """
        xy = np.asarray(xy, dtype=float)
        self.tick += 1
        # 1. Mark any frontier we have physically reached as explored
        for fr in self.frontiers:
            if not fr['visited'] and float(np.linalg.norm(fr['xy'] - xy)) < self.frontier_clear_m:
                fr['visited'] = True
            if fr['cooldown'] > 0:
                fr['cooldown'] -= 1

        # 2. Add or connect visited topological node
        near_i, near_d = self._nearest_node(xy)
        if near_i is None or near_d >= self.node_spacing_m:
            cur_i = len(self.nodes)
            self.nodes.append(xy.copy())
            self.node_last_visit.append(self.tick)
            self.edges.append({})
            self._add_edge(self.last_node, cur_i)
            # Connect to any other nearby node with clear current-scan line of sight (closes maze loops!)
            for j, n_xy in enumerate(self.nodes[:-1]):
                d_j = float(np.linalg.norm(n_xy - xy))
                if d_j < 1.35 and (ray_clear_fn is None or ray_clear_fn(n_xy)):
                    self._add_edge(cur_i, j)
            self.last_node = cur_i
        else:
            cur_i = near_i
            self.node_last_visit[cur_i] = self.tick
            self._add_edge(self.last_node, cur_i)
            self.last_node = cur_i

        # 2.5 Re-parent any active frontier to cur_i if cur_i is closer with clear line of sight (prevents ping-pong!)
        for fr in self.frontiers:
            if fr['visited']:
                continue
            d_cur = float(np.linalg.norm(fr['xy'] - self.nodes[cur_i]))
            d_par = float(np.linalg.norm(fr['xy'] - self.nodes[fr['parent']]))
            if d_cur + 0.05 < d_par and d_cur < 1.8 and (ray_clear_fn is None or ray_clear_fn(fr['xy'])):
                fr['parent'] = cur_i

        # 3. Register unexplored open-corridor frontier stubs visible right now from cur_i
        mount_xy = xy + RING_MOUNT_M * np.array([math.cos(yaw), math.sin(yaw)], dtype=float)
        for bearing, rng_m in open_rays:
            if rng_m < 0.95:
                continue
            # Place frontier ~0.6–1.30 m down the open hallway from LiDAR mount (stopping >=0.40m short of far wall)
            step_m = min(rng_m - 0.40, 1.30)
            if step_m < 0.55:
                continue
            f_xy = mount_xy + step_m * np.array([math.cos(bearing), math.sin(bearing)], dtype=float)
            if float(np.linalg.norm(f_xy - xy)) < self.frontier_clear_m + 0.12:
                continue
            # Reject grazing corner pockets where robot body (half-width 0.22m) cannot physically fit!
            if pt_clear_fn is not None and not pt_clear_fn(f_xy):
                continue
            # Skip if already near a visited node or an existing frontier
            _, dn = self._nearest_node(f_xy)
            if dn < self.frontier_clear_m + 0.05:
                continue
            if any(float(np.linalg.norm(fr['xy'] - f_xy)) < 0.60 for fr in self.frontiers):
                continue
            self.frontiers.append(dict(xy=f_xy, parent=cur_i, visited=False, cooldown=0, stalls=0))

    def shortest_path(self, start_i: int, goal_i: int):
        """Dijkstra on the tiny `~15–30` node topological graph; returns `(dist, [node_indices])`."""
        if start_i == goal_i:
            return 0.0, [start_i]
        pq = [(0.0, start_i)]
        dist = {start_i: 0.0}
        prev = {}
        while pq:
            d, u = heapq.heappop(pq)
            if d > dist.get(u, float('inf')):
                continue
            if u == goal_i:
                path = [u]
                while u in prev:
                    u = prev[u]
                    path.append(u)
                return d, path[::-1]
            for v, w in self.edges[u].items():
                nd = d + w
                if nd < dist.get(v, float('inf')):
                    dist[v] = nd
                    prev[v] = u
                    heapq.heappush(pq, (nd, v))
        return float('inf'), [start_i]

    def choose_subgoal(self, xy: np.ndarray, target: np.ndarray, direct_los: bool = False, ray_clear_fn=None):
        """Choose the next local waypoint `(subgoal_xy, is_final_target)` using only traversed topology."""
        xy = np.asarray(xy, dtype=float)
        target = np.asarray(target, dtype=float)
        if direct_los and float(np.linalg.norm(target - xy)) < 2.2:
            return target.copy(), True
        if not self.nodes:
            return target.copy(), True

        cur_i, _ = self._nearest_node(xy)
        # 1. If we have ALREADY visited near `target` (e.g., entire return leg to home!), route via G!
        tgt_i, tgt_d = self._nearest_node(target)
        if tgt_i is not None and tgt_d < 0.90:
            _, path = self.shortest_path(cur_i, tgt_i)
            if len(path) == 1:
                return target.copy(), True
            # Skip path[1] if robot already passed it or has direct LOS to path[2]
            if len(path) >= 3 and (float(np.linalg.norm(self.nodes[path[1]] - xy)) < 0.65
                                   or (ray_clear_fn is not None and ray_clear_fn(self.nodes[path[2]]))):
                nxt = path[2]
            else:
                nxt = path[1]
            return self.nodes[nxt].copy(), (nxt == tgt_i and tgt_d < 0.45)

        # 2. Otherwise, A* over unexplored open-corridor frontiers: minimize graph_dist + 1.35 * dist_to_target
        active = [fr for fr in self.frontiers if not fr['visited']]
        if not active:
            # All known frontiers visited yet target unreached (e.g., a doorway was occluded by a walker earlier):
            # patrol back to the least-recently-visited topological node to re-scan junctions!
            if len(self.nodes) >= 2:
                oldest_i = min((i for i in range(len(self.nodes)) if i != cur_i),
                               key=lambda i: self.node_last_visit[i])
                _, path = self.shortest_path(cur_i, oldest_i)
                if len(path) >= 2:
                    if len(path) >= 3 and (float(np.linalg.norm(self.nodes[path[1]] - xy)) < 0.65
                                           or (ray_clear_fn is not None and ray_clear_fn(self.nodes[path[2]]))):
                        nxt = path[2]
                    else:
                        nxt = path[1]
                    return self.nodes[nxt].copy(), False
            return target.copy(), True

        # Precompute single-source Dijkstra from cur_i
        pq = [(0.0, cur_i)]
        gdist = {cur_i: 0.0}
        prev = {}
        while pq:
            d, u = heapq.heappop(pq)
            if d > gdist.get(u, float('inf')):
                continue
            for v, w in self.edges[u].items():
                nd = d + w
                if nd < gdist.get(v, float('inf')):
                    gdist[v] = nd
                    prev[v] = u
                    heapq.heappush(pq, (nd, v))

        best_fr, best_score = None, float('inf')
        for fr in active:
            p_i = fr['parent']
            gd = gdist.get(p_i, float('inf'))
            d_direct = float(np.linalg.norm(fr['xy'] - xy))
            can_direct = d_direct < 1.8 and (ray_clear_fn is not None and ray_clear_fn(fr['xy']))
            if not math.isfinite(gd) and not can_direct:
                continue
            step_d = float(np.linalg.norm(fr['xy'] - self.nodes[p_i]))
            travel_d = min(d_direct, gd + step_d) if can_direct else (gd + step_d)
            h_d = float(np.linalg.norm(fr['xy'] - target))
            stall_pen = 12.0 * float(fr.get('stalls', 0)) + (10.0 if fr['cooldown'] > 0 else 0.0)
            score = travel_d + 1.35 * h_d + stall_pen
            if score < best_score:
                best_score = score
                best_fr = fr

        if best_fr is None:
            return target.copy(), True

        # If frontier is directly visible ahead, head straight to it (never backtrack to an old parent!)
        d_dir = float(np.linalg.norm(best_fr['xy'] - xy))
        if d_dir < 1.8 and (ray_clear_fn is not None and ray_clear_fn(best_fr['xy'])):
            return best_fr['xy'].copy(), False

        # Reconstruct path cur_i -> best_fr['parent'] -> best_fr['xy']
        p_i = best_fr['parent']
        if p_i == cur_i:
            return best_fr['xy'].copy(), False
        u = p_i
        path = [u]
        while u in prev:
            u = prev[u]
            path.append(u)
        path = path[::-1]
        if len(path) >= 2:
            if len(path) >= 3 and (float(np.linalg.norm(self.nodes[path[1]] - xy)) < 0.65
                                   or (ray_clear_fn is not None and ray_clear_fn(self.nodes[path[2]]))):
                nxt = path[2]
            else:
                nxt = path[1]
            return self.nodes[nxt].copy(), False
        return best_fr['xy'].copy(), False


class MapFreeHJEPAModel:
    """Frozen Spatial H-JEPA + self-supervised total-obstacle-clearance readouts (`L1` 0.4..3.2s, `L2` 1.6..6.4s)."""

    def __init__(self, world_path: str, readouts_path: str = None, mode: str = 'normal',
                 chunk: int = 64, device: str = None):
        self.device = torch.device(device or os.environ.get('LIFTED_DEVICE', 'cuda' if torch.cuda.is_available() else 'cpu'))
        if self.device.type == 'cuda':
            torch.backends.cuda.enable_flash_sdp(False)
            torch.backends.cuda.enable_mem_efficient_sdp(False)

        if '|' in str(world_path) and readouts_path is None:
            world_path, readouts_path = str(world_path).split('|', 1)
        world_p = Path(world_path)
        ro_p = Path(readouts_path) if readouts_path else world_p.parent / 'readouts_total_f11.pt'

        self.model, self.cfg = load_spatial_hjepa(str(world_p), self.device)
        for p in self.model.parameters():
            p.requires_grad_(False)

        rs = torch.load(ro_p, map_location='cpu', weights_only=False)
        n_tok, d_z = int(rs['n_tok']), int(rs['d_z'])
        self.n_sectors = int(rs['n_sectors'])
        self.sec_az = lidar_sector_azimuths(self.n_sectors)
        self.lid_mean = torch.from_numpy(rs['lid_mean'].astype(np.float32)).to(self.device)
        self.lid_spread = torch.from_numpy(rs['lid_spread'].astype(np.float32)).to(self.device)

        self.l1_total = Clearance360Readout(n_tok, d_z).to(self.device).eval()
        self.l1_total.load_state_dict(rs['l1_total'])
        self.l2_total = Clearance360Readout(n_tok, d_z).to(self.device).eval()
        self.l2_total.load_state_dict(rs['l2_total'])
        for net in (self.l1_total, self.l2_total):
            for p in net.parameters():
                p.requires_grad_(False)

        self.mode = mode
        self.chunk = int(chunk)
        self.buf_len = 16 * STEP_FRAMES + 1
        self.frames_buf = []
        self.last_scan_pts_world = np.zeros((0, 2), dtype=np.float32)
        self.last_sec_med = np.full(self.n_sectors, LIDAR_MAX_M, dtype=np.float32)
        self.last_sec_min = np.full(self.n_sectors, LIDAR_MAX_M, dtype=np.float32)
        self.last_gap_now = float(GAP_CAP_M)
        self.last_ro2_end = None

    @torch.no_grad()
    def observe(self, t, scan, xy, yaw, geometry=None):
        """Strictly onboard raw LiDAR + odometry (`geometry` is ignored)."""
        rm, rv = np.asarray(scan[0], np.float32), np.asarray(scan[1], bool)
        sec = sectorize_lidar(rm, rv, n_sectors=self.n_sectors)
        self.last_sec_min = sec[:, 40] * LIDAR_MAX_M
        self.last_sec_med = sec[:, 41] * LIDAR_MAX_M
        self.last_gap_now = float(lidar_total_clearance_from_raw(rm, rv))

        # Instantaneous single-scan obstacle points in world frame (strictly current frame, never accumulated!)
        sub = slice(None, None, 2)                                     # 360 rays (every 1 deg)
        v_sub = rv[sub] & (rm[sub] < LIDAR_MAX_M - 0.05)
        if v_sub.any():
            r_s = rm[sub][v_sub]
            az_s = _RAY_AZ[sub][v_sub]
            bx = RING_MOUNT_M + r_s * np.cos(az_s)
            by = r_s * np.sin(az_s)
            c, s = math.cos(float(yaw)), math.sin(float(yaw))
            wx = float(xy[0]) + c * bx - s * by
            wy = float(xy[1]) + s * bx + c * by
            self.last_scan_pts_world = np.stack((wx, wy), axis=-1).astype(np.float32)
        else:
            self.last_scan_pts_world = np.zeros((0, 2), dtype=np.float32)

        xl = ((torch.from_numpy(sec).to(self.device) - self.lid_mean) / self.lid_spread)[None, None]
        z1 = self.model.encode_l1(xl, target=False)[0, 0].float()
        z2 = self.model.l2.encode(z1[None, None], target=False)[0, 0].float()
        self.frames_buf.append(dict(
            z1=z1, z2=z2,
            pose=np.array([float(xy[0]), float(xy[1]), float(yaw)], np.float32),
        ))
        if len(self.frames_buf) > self.buf_len:
            self.frames_buf = self.frames_buf[-self.buf_len:]

    def record(self, requested):
        pass

    def _hist_frame(self, l1_back: int):
        idx = max(len(self.frames_buf) - 1 - l1_back * STEP_FRAMES, 0)
        return self.frames_buf[idx]

    @torch.no_grad()
    def total_risk(self, xy: np.ndarray, yaw: np.ndarray, start_xy: np.ndarray = None, start_yaw: float = None):
        """Predict total obstacle `(p_breach, p_soft, gap_m, hard_ref)` over `(K, T)` strictly from frozen H-JEPA."""
        count, horizon = xy.shape[:2]
        n_l1_fut = max(16, -(-horizon // STEP_FRAMES))

        hist_frames_17 = [self._hist_frame(16 - i) for i in range(17)]
        hist_poses_17 = np.stack([fr['pose'] for fr in hist_frames_17], axis=0)
        ends = np.minimum(np.arange(1, n_l1_fut + 1) * STEP_FRAMES - 1, horizon - 1)
        fut_poses = np.concatenate((xy[:, ends].astype(np.float32), yaw[:, ends, None].astype(np.float32)), axis=-1)
        all_poses = np.concatenate((np.broadcast_to(hist_poses_17[None], (count, 17, 3)), fut_poses), axis=1)
        all_acts = _body_odom_batch(all_poses)
        if self.mode == 'zero_act':
            all_acts[:, 16:] = 0.0

        z1_hist = torch.stack([hist_frames_17[13 + i]['z1'] for i in range(4)], dim=0)[None]
        z2_hist = torch.stack([hist_frames_17[12]['z2'], hist_frames_17[16]['z2']], dim=0)[None]
        act_t = torch.from_numpy(all_acts).to(self.device)

        g0, _, ls0 = self.l1_total(z1_hist[0, -1])
        g0_f = float(g0.item())
        ps0_f = float(torch.sigmoid(ls0).item())

        pb1_l, ps1_l, g1_l = [], [], []
        pb2_l, ps2_l, g2_l, ro2_end_l = [], [], [], []
        for j in range(0, count, self.chunk):
            bs = min(self.chunk, count - j)
            ab = act_t[j:j + bs]
            with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == 'cuda'):
                ro1 = self.model.l1.rollout_latent(z1_hist.expand(bs, -1, -1, -1), ab[:, 13:24], 8).float()
                m2 = self.model.l2.encode_macro(ab[:, 12:32])
                ro2 = self.model.l2.rollout(z2_hist.expand(bs, -1, -1, -1), m2, 4).float()
            ro2_end_l.append(ro2[:, -1].half())
            gk1, lb1, ls1 = self.l1_total(ro1)
            g1_l.append(gk1.cpu().numpy())
            pb1_l.append(torch.sigmoid(lb1).cpu().numpy())
            ps1_l.append(torch.sigmoid(ls1).cpu().numpy())

            gk2, lb2, ls2 = self.l2_total(ro2)
            g2_l.append(gk2.cpu().numpy())
            pb2_l.append(torch.sigmoid(lb2).cpu().numpy())
            ps2_l.append(torch.sigmoid(ls2).cpu().numpy())

        self.last_ro2_end = torch.cat(ro2_end_l, dim=0)
        pb1, ps1, g1 = np.concatenate(pb1_l), np.concatenate(ps1_l), np.concatenate(g1_l)
        pb2, ps2, g2 = np.concatenate(pb2_l), np.concatenate(ps2_l), np.concatenate(g2_l)

        use_coarse_br = os.environ.get('GO2NAV_COARSE_BREACH', '0') != '0'
        t_knots = np.array([0.0, 4.0, 8.0, 12.0, 16.0, 20.0, 24.0, 28.0, 32.0, 48.0, 64.0], dtype=np.float32)
        pb_l2_ext = pb2[:, 2:4] if use_coarse_br else np.zeros((count, 2), np.float32)
        pb_knots = np.concatenate((np.zeros((count, 1), np.float32), pb1, pb_l2_ext), axis=1)
        ps_knots = np.concatenate((np.full((count, 1), ps0_f, np.float32), ps1, ps2[:, 2:4]), axis=1)
        g_knots = np.concatenate((np.full((count, 1), g0_f, np.float32), g1, g2[:, 2:4]), axis=1)

        f_t = np.arange(1, horizon + 1, dtype=np.float32)
        pb_out = np.empty((count, horizon), dtype=np.float64)
        ps_out = np.empty((count, horizon), dtype=np.float64)
        gp_out = np.empty((count, horizon), dtype=np.float64)
        for ci in range(count):
            pb_out[ci] = np.interp(f_t, t_knots, pb_knots[ci])
            ps_out[ci] = np.interp(f_t, t_knots, ps_knots[ci])
            gp_out[ci] = np.interp(f_t, t_knots, g_knots[ci])

        # Exact recovery-aware 0.1..0.8 s instantaneous-scan shield (strictly current single scan, zero map!)
        hard_ref = np.zeros((count, horizon), dtype=bool)
        if os.environ.get('GO2NAV_SCAN_REFLEX', '1') != '0' and len(self.last_scan_pts_world):
            n_ref = min(8, horizon)
            # Exact spatial pre-filter: points >1.55m from start_xy cannot enter the 0.8s soft zone (max travel 0.32m + 0.55m)
            ref_xy = np.asarray(start_xy, np.float32) if start_xy is not None else xy[0, 0].astype(np.float32)
            near_mask = np.sum((self.last_scan_pts_world - ref_xy[None]) ** 2, axis=-1) <= (1.55 * 1.55)
            near_pts = self.last_scan_pts_world[near_mask]
            if len(near_pts):
                pts = near_pts[None, None]
                r_gaps = kin.rectangle_gap(pts, xy[:, :n_ref, None], yaw[:, :n_ref, None]).min(axis=-1)
                # Recovery rule (matching sampling.py:539): if already under safety floor at t=0, only hard-breach
                # trajectories that move CLOSER than (gap_now - 5mm) so escaping trajectories stay clean!
                if start_xy is not None and start_yaw is not None:
                    gap_now = float(kin.rectangle_gap(
                        near_pts, np.asarray(start_xy, float)[None], np.array([float(start_yaw)])
                    ).min())
                else:
                    gap_now = float(self.last_gap_now)
                ref_floor = min(FLOOR_M + 0.015, max(gap_now - 0.005, 0.0))
                gp_out[:, :n_ref] = np.minimum(gp_out[:, :n_ref], np.clip(r_gaps, 0.0, GAP_CAP_M))
                hard_ref[:, :n_ref] = r_gaps < ref_floor
                pb_out[:, :n_ref] = np.where(hard_ref[:, :n_ref], 1.0, pb_out[:, :n_ref])
                r_soft = np.clip((SOFT_M - r_gaps) / (SOFT_M - FLOOR_M), 0.0, 1.0)
                ps_out[:, :n_ref] = np.maximum(ps_out[:, :n_ref], r_soft)

        return pb_out, ps_out, gp_out, hard_ref


class MapFreeHJEPAPlanner:
    """Zero-map, zero-grid pure-latent H-JEPA planner with online topological waypoint memory."""

    def __init__(self, *, horizon_s: float = 6.4, seed: int = 0, model: str = None,
                 max_speed: float = None, lateral: bool = True, arrive_m: float = ARRIVE_M):
        self.frames = int(round(horizon_s / FRAME_S))
        if isinstance(model, str):
            prefix, _, path = model.partition(':')
            mode = 'zero_act' if 'zeroact' in prefix else 'normal'
            self.model = MapFreeHJEPAModel(path, mode=mode)
        else:
            self.model = model
        self.speeds = SPEEDS if max_speed is None else tuple(v * max_speed / SPEEDS[0] for v in SPEEDS)
        self.max_speed = max_speed
        self.lateral = lateral
        self.arrive_m = arrive_m
        self.rng = np.random.default_rng(seed)
        self.walker_price = float(os.environ.get('GO2NAV_WALKER_PRICE', '300.0'))
        self.previous = None
        self.target = None

        # Zero-grid online topological memory (persists across outbound->inbound so return leg knows traversed halls!)
        self.topo = OnlineTopologicalMemory(node_spacing_m=0.70, frontier_clear_m=0.48)
        self.subgoal = None
        self.subgoal_is_target = True
        self.subgoal_best_d = np.inf
        self.subgoal_stall = 0

    def _open_corridor_rays(self, yaw: float, max_k: int = 4) -> list:
        """Return up to `max_k` `(world_bearing, smoothed_range_m)` open hallways strictly from current LiDAR scan."""
        med = self.model.last_sec_med
        n = len(med)
        sm = 0.25 * np.roll(med, 1) + 0.50 * med + 0.25 * np.roll(med, -1)
        cand = []
        for i in range(n):
            if sm[i] >= sm[(i - 1) % n] and sm[i] >= sm[(i + 1) % n] and sm[i] > 0.85:
                cand.append((float(sm[i]), float(self.model.sec_az[i])))
        cand.sort(reverse=True)
        picked = []
        for rng_m, rel_az in cand:
            if all(abs(wrap(rel_az - p[1])) > 0.65 for p in picked):
                picked.append((rng_m, rel_az))
                if len(picked) >= max_k:
                    break
        return [(wrap(yaw + az), rng_m) for rng_m, az in picked]

    def _ray_clear_to_point(self, xy: np.ndarray, yaw: float, pt: np.ndarray) -> bool:
        """Check whether the straight ray from LiDAR mount to `pt` is unobstructed in the current raw LiDAR scan."""
        mount = np.asarray(xy, float) + RING_MOUNT_M * np.array([math.cos(float(yaw)), math.sin(float(yaw))])
        off = pt - mount
        dist = float(np.linalg.norm(off))
        if dist < 0.25:
            return True
        rel = wrap(math.atan2(float(off[1]), float(off[0])) - float(yaw))
        sec_idx = int(np.argmin(np.abs(wrap(self.model.sec_az - rel))))
        return float(self.model.last_sec_min[sec_idx]) > (dist - 0.15)

    def _point_clear_in_scan(self, pt: np.ndarray, min_r: float = 0.36) -> bool:
        """Check whether a candidate frontier `pt` has at least `min_r` clearance from all current-scan LiDAR hits."""
        pts = self.model.last_scan_pts_world
        if not len(pts):
            return True
        d2 = np.sum((pts - np.asarray(pt, np.float32)[None]) ** 2, axis=-1)
        return float(d2.min()) >= (min_r * min_r)

    def _roll_bearing_tapes(self, snapshot, specs, subgoal: np.ndarray, is_final: bool) -> np.ndarray:
        """Simulate kinodynamic bearing-following primitives
        `(world_bearing_or_None, wait_f, stop_at_f, turn_at_f, delta_yaw, backing, speed)`."""
        count, frames = len(specs), self.frames
        xy = np.tile(snapshot['xy'], (count, 1)).astype(float)
        yaw = np.full(count, float(snapshot['yaw']), dtype=float)
        executed = np.tile(snapshot['executed'], (count, 1)).astype(float)
        requested = np.zeros((count, frames, 3), dtype=float)

        use_goal = np.array([s[0] is None for s in specs], bool)
        bear0 = np.array([0.0 if s[0] is None else float(s[0]) for s in specs], float)
        waits = np.array([int(s[1]) for s in specs], int)
        stop_at = np.array([int(s[2]) for s in specs], int)
        turn_at = np.array([int(s[3]) for s in specs], int)
        turn_dy = np.array([float(s[4]) for s in specs], float)
        backing = np.array([bool(s[5]) for s in specs], bool)
        speed = np.array([float(s[6]) for s in specs], float)

        for t in range(frames):
            off = subgoal[None] - xy
            dist = np.linalg.norm(off, axis=1)
            goal_b = np.arctan2(off[:, 1], off[:, 0])
            desired = np.where(use_goal, goal_b, np.where(t >= turn_at, wrap(bear0 + turn_dy), bear0))

            err = wrap(desired - yaw)
            back = backing & (np.abs(err) > 1.75)
            turn = np.where(back, wrap(err - np.pi), err)
            aligned = np.abs(turn) < ALIGNED_RAD
            fwd = np.where(back, -REVERSE_M_S, speed) * (np.cos(turn) ** 2) * aligned
            cmd = np.stack((fwd, np.zeros(count), np.clip(TURN_GAIN * turn, -0.8, 0.8)), axis=1)

            close = use_goal & (dist < NEAR_M)
            if close.any():
                c, s = np.cos(yaw), np.sin(yaw)
                body = np.stack((c * off[:, 0] + s * off[:, 1], -s * off[:, 0] + c * off[:, 1]), axis=1)
                if self.lateral:
                    appr = np.stack((np.clip(2.0 * body[:, 0], -REVERSE_M_S, speed),
                                     np.clip(2.0 * body[:, 1], -0.2, 0.2),
                                     np.zeros(count)), axis=1)
                else:
                    b_loc = np.where(body[:, 0] >= 0.0, np.arctan2(body[:, 1], body[:, 0]),
                                     np.arctan2(-body[:, 1], -body[:, 0]))
                    closing = np.sign(body[:, 0]) * np.maximum(np.abs(2.0 * body[:, 0]), MIN_APPROACH_M_S)
                    appr = np.stack((np.clip(closing, -REVERSE_M_S, speed) * (np.cos(b_loc) ** 2),
                                     np.zeros(count),
                                     np.clip(TURN_GAIN * b_loc, -0.8, 0.8)), axis=1)
                    stop_r = self.arrive_m if is_final else 0.22
                    appr[dist < stop_r] = 0.0
                stop_r2 = (self.arrive_m / 2.0) if is_final else 0.18
                appr[dist < stop_r2] = 0.0
                cmd = np.where(close[:, None], appr, cmd)

            cmd[(t < waits) | (t >= stop_at)] = 0.0
            requested[:, t] = cmd
            executed = limit(cmd, executed)
            xy, yaw = advance(xy, yaw, executed)
        return requested

    def proposals(self, snapshot, subgoal: np.ndarray, is_final: bool, open_rays: list):
        """Generate `~90–105` map-free kinodynamic + LiDAR-corridor + wait-then-go + CEM proposals."""
        frames = self.frames
        s_fast, s_med = self.speeds[0], self.speeds[1]
        yaw0 = float(snapshot['yaw'])

        specs, names = [], []
        # 1. Hold (critical for yielding to walkers!)
        specs.append((yaw0, frames, frames, frames, 0.0, False, s_fast))
        names.append('hold')

        # 2. Direct subgoal-bearing approach (forward & backing, 3 speeds, plus wait-then-subgoal)
        for spd in self.speeds:
            for bk in (False, True):
                specs.append((None, 0, frames, frames, 0.0, bk, spd))
                names.append(f'subgoal{"_backing" if bk else ""}@{spd:g}')
        for w_s in (2.0, 4.0):
            wf = min(int(round(w_s / FRAME_S)), frames)
            specs.append((None, wf, frames, frames, 0.0, False, s_fast))
            names.append(f'subgoal_wait{w_s:g}')
            specs.append((None, wf, frames, frames, 0.0, True, s_fast))
            names.append(f'subgoal_wait{w_s:g}_backing')

        # 3. Instantaneous LiDAR open-corridor primitives (full, stop-at-junction, backing, wait-then-go, L-turns)
        for ci, (b, _) in enumerate(open_rays):
            specs.append((b, 0, frames, frames, 0.0, False, s_fast))
            names.append(f'corridor{ci}@{s_fast:g}')
            specs.append((b, 0, frames, frames, 0.0, True, s_fast))
            names.append(f'corridor{ci}_backing')
            for d_s in (1.6, 3.2):
                df = min(int(round(d_s / FRAME_S)), frames)
                specs.append((b, 0, df, frames, 0.0, False, s_fast))
                names.append(f'corridor{ci}_stop{d_s:g}')
                specs.append((b, 0, df, frames, 0.0, True, s_fast))
                names.append(f'corridor{ci}_stop{d_s:g}_backing')
            wf2 = min(int(round(2.4 / FRAME_S)), frames)
            specs.append((b, wf2, frames, frames, 0.0, False, s_fast))
            names.append(f'corridor{ci}_wait2.4')
            tf = int(round(2.0 / FRAME_S))
            for dy, side in ((math.pi / 2.0, 'L'), (-math.pi / 2.0, 'R')):
                specs.append((b, 0, frames, tf, dy, False, s_fast))
                names.append(f'corridor{ci}_t2_{side}')

        # 4. Ego-frame escape directions (±90°, 180°, stop after 2.0 s)
        df_ego = min(int(round(2.0 / FRAME_S)), frames)
        for deg, tag in ((90, 'L90'), (-90, 'R90'), (180, 'B180')):
            b_ego = wrap(yaw0 + math.radians(deg))
            specs.append((b_ego, 0, df_ego, frames, 0.0, False, s_med))
            names.append(f'ego_{tag}')
            specs.append((b_ego, 0, df_ego, frames, 0.0, True, s_fast))
            names.append(f'ego_{tag}_backing')

        tapes = [self._roll_bearing_tapes(snapshot, specs, subgoal, is_final)]

        # 5. Previous-plan warm start + 20 smooth Gaussian CEM perturbations
        bases = [tapes[0][1]]
        if len(open_rays):
            bases.append(tapes[0][11])                                 # corridor0@fast
        if self.previous is not None:
            shifted = np.concatenate((self.previous[REPLAN_FRAMES:], np.repeat(self.previous[-1:], REPLAN_FRAMES, 0)))
            tapes.append(shifted[None])
            names.append('previous')
            bases.insert(0, shifted)

        n_gauss = 20
        knots = np.arange(0, frames + KNOT_FRAMES, KNOT_FRAMES)
        noise = self.rng.normal(size=(n_gauss, len(knots), 3)) * SIGMA
        steps = np.arange(frames)
        smooth = np.stack([np.stack([np.interp(steps, knots, noise[g, :, a]) for a in range(3)], 1)
                           for g in range(n_gauss)])
        if not self.lateral:
            smooth[..., 1] = 0.0
        tapes.append(np.stack([bases[g % len(bases)] for g in range(n_gauss)]) + smooth)
        names += [f'gaussian{g}' for g in range(n_gauss)]

        requested = np.concatenate(tapes, axis=0)
        if self.max_speed is not None:
            requested[..., 0] = np.clip(requested[..., 0], -min(REVERSE_M_S, self.max_speed), self.max_speed)
        return requested, names

    def costs(self, snapshot, subgoal: np.ndarray, target: np.ndarray, is_final: bool, requested: np.ndarray):
        """Map-free expected-risk cost strictly over H-JEPA total obstacle risk + topological subgoal progress."""
        count, frames = requested.shape[:2]
        xy, yaw = integrate(snapshot, requested)
        r_out = self.model.total_risk(xy, yaw, start_xy=snapshot['xy'], start_yaw=float(snapshot['yaw']))
        if len(r_out) == 4:
            pb, ps, gp, hard_ref = r_out
        else:
            pb, ps, gp = r_out
            hard_ref = np.zeros((count, frames), dtype=bool)

        pb_c = np.clip(pb, 0.0, 1.0)
        ps_c = np.clip(ps, 0.0, 1.0)
        cum_breach = np.maximum.accumulate(pb_c, axis=1)
        survive = 1.0 - cum_breach
        before = np.concatenate((np.ones((count, 1)), survive[:, :-1]), axis=1)
        breach_at = np.clip(before - survive, 0.0, 1.0)
        late = (2.0 - np.arange(frames) / frames)[None]
        price_t = np.where(hard_ref, 2000.0, self.walker_price)
        discard = (price_t * breach_at * late).sum(axis=1)

        goal_ref = target if is_final else subgoal
        away = np.linalg.norm(xy - goal_ref[None, None], axis=-1) > (self.arrive_m if is_final else 0.25)
        time_c = (survive * away).sum(axis=1) * FRAME_S

        gap_soft = np.clip((SOFT_M - gp) / (SOFT_M - FLOOR_M), 0.0, 1.0)
        nearness = np.maximum(ps_c, gap_soft)
        soft_c = (survive * nearness).sum(axis=1) * FRAME_S * CLEARANCE_RATE

        # Clean bounded topological subgoal progress (NEVER overpowers collision risk!)
        dist_sub = np.linalg.norm(xy[:, -1] - subgoal[None], axis=-1)
        dist_tgt = np.linalg.norm(xy[:, -1] - target[None], axis=-1)
        progress = dist_sub / V_REF if is_final else (dist_sub / V_REF + 0.15 * dist_tgt / V_REF)

        # Danger-zone recovery tie-breaker ONLY below FLOOR_M + 4 cm (0.12 m): never penalizes brisk corridor turns!
        min_gp = gp.min(axis=1)
        escape_bonus = -20.0 * np.minimum(min_gp, FLOOR_M + 0.04)

        clean = survive[:, -1]
        breached = clean < 0.5
        total = time_c + soft_c + progress + discard + escape_bonus
        return total, dict(
            time=time_c, clearance=soft_c, progress=progress,
            sealed=np.zeros(count, bool), breached=breached,
            minimum_clearance=min_gp, clean=clean, terminal=progress,
        )

    def plan(self, snapshot, target):
        """Plan next `REPLAN_FRAMES` commands strictly without any prior floorplan or occupancy grid."""
        xy = np.asarray(snapshot['xy'], float)
        yaw = float(snapshot['yaw'])
        target = np.asarray(target, float)
        if self.target is None or not np.array_equal(target, self.target):
            self.previous = None
            self.target = target.copy()
            self.subgoal = None
            self.subgoal_best_d = np.inf
            self.subgoal_stall = 0

        open_rays = self._open_corridor_rays(yaw, max_k=4)
        ray_clear = lambda pt: self._ray_clear_to_point(xy, yaw, pt)
        pt_clear = lambda pt: self._point_clear_in_scan(pt, min_r=0.28)
        self.topo.update(xy, yaw, open_rays, ray_clear_fn=ray_clear, pt_clear_fn=pt_clear)

        direct_los = ray_clear(target)
        subgoal, is_final = self.topo.choose_subgoal(xy, target, direct_los=direct_los, ray_clear_fn=ray_clear)

        # If stuck trying to reach a specific frontier (e.g., blocked by walker or narrow corner), escalate soft penalty
        if self.subgoal is None or float(np.linalg.norm(subgoal - self.subgoal)) > 0.40:
            self.subgoal = subgoal.copy()
            self.subgoal_is_target = is_final
            self.subgoal_best_d = float(np.linalg.norm(subgoal - xy))
            self.subgoal_stall = 0
        else:
            d_sg = float(np.linalg.norm(subgoal - xy))
            if d_sg < self.subgoal_best_d - 0.15:
                self.subgoal_best_d = d_sg
                self.subgoal_stall = 0
            else:
                self.subgoal_stall += 1
                if self.subgoal_stall >= 16 and not is_final:
                    for fr in self.topo.frontiers:
                        if not fr['visited'] and float(np.linalg.norm(fr['xy'] - subgoal)) < 0.45:
                            fr['stalls'] = fr.get('stalls', 0) + 1
                            fr['cooldown'] = 100
                    self.subgoal_stall = 0
                    subgoal, is_final = self.topo.choose_subgoal(xy, target, direct_los=direct_los, ray_clear_fn=ray_clear)
                    self.subgoal = subgoal.copy()
                    self.subgoal_is_target = is_final

        requested, names = self.proposals(snapshot, subgoal, is_final, open_rays)
        total, terms = self.costs(snapshot, subgoal, target, is_final, requested)
        k = int(total.argmin())
        self.previous = requested[k]
        return requested[k, :REPLAN_FRAMES].astype(np.float32), dict(
            chosen=names[k], cost=float(total[k]), proposals=len(names), sealed=False,
            breached=bool(terms['breached'][k]), all_breached=bool(terms['breached'].all()),
            **{key: float(terms[key][k]) for key in ('time', 'clearance', 'progress')},
        )

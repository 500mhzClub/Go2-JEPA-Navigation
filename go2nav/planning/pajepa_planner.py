"""Zero-Map, Zero-Grid, Pure Pose-Aligned 72-Token Spatial JEPA Planner (`pajepa_elm:`).

Completely retires ego-polar 36-sector `L1 H-JEPA` from the closed-loop planner:
- **Static obstacle geometry:** Decoded strictly from frozen episodic 72-token `PoseAlignedJEPA`
  latents (`FrozenJEPAStaticReadout`) into a local continuous metric clearance field `d_stat(x, y)`,
  bilinearly queried at Go2's exact oriented rectangular chassis outline (`kin.body_points(xy, yaw)`)
  across all 64 rollout frames (0.1 s cadence) — invariant to robot turns, zero ego-polar blur.
- **Dynamic obstacle forecasting & corridor sealing:** Runs the frozen `PoseAlignedJEPA` latent
  predictor `P_phi` once per plan step across 8 future horizons (`0.3..6.3 s`) to imagine future
  72-token latents `z_hat_{t+dt}`, then decodes calibrated `(p_occ, p_soft, d_dyn)` strictly from
  `(z_t, z_hat_{t+dt})` (`FrozenJEPADynamicReadout`), plus `6.3 s` C-space neural geodesic corridor
  sealing on the local neural belief lattice.
- **Long-range goal value:** Frozen episodic `ELM-V` value field `V_theta(q, g)`.
- **Zero-map neural belief proposals (`NBF v3`):** Corridor-following goal & 10 farthest-point
  local passing-bay trajectories (`wait in {0.0, 2.0, 4.0, 6.4 s}`, forward & backing) driven
  purely by `(d_stat, V_theta)` — zero floorplan, zero occupancy grid, zero heuristics.

Model spec format:
    `pajepa_elm:<pa_world.pt>|<static_ro.pt>|<dynamic_ro.pt>|<elm_world.pt>|<elm_v2.pt>`
"""
from collections import deque
import math
import os
from pathlib import Path
import time

import numpy as np
from scipy.ndimage import maximum_filter
from skimage.graph import MCP_Geometric
import torch

from go2nav.models.episodic_memory import EpisodicLatentMemoryValue, EpisodicMemoryConfig
from go2nav.models.mm_spatial_jepa import LIDAR_MAX_M, sectorize_lidar
from go2nav.models.pose_aligned_jepa import (
    FrozenDynamicReadoutConfig,
    FrozenJEPADynamicReadout,
    FrozenJEPAReachabilityReadout,
    FrozenJEPAStaticReadout,
    FrozenReachabilityReadoutConfig,
    FrozenStaticReadoutConfig,
)
from go2nav.planning.sampling import (
    ALIGNED_RAD, ARRIVE_M, CLEARANCE_RATE, FLOOR_M, FRAME_S, KNOT_FRAMES, NEAR_M,
    REPLAN_FRAMES, REVERSE_M_S, SIGMA, SOFT_M, SPEEDS, TURN_GAIN, V_REF, integrate, wrap,
)
from go2nav.sim import kinematic as kin
from go2nav.training.go2_pose_aligned_jepa import (
    CADENCE_FRAMES, CADENCE_S, FUT_DT_S, N_HIST, N_MEM_STAT,
    load_pose_aligned_jepa, select_spatial_keyframes,
)
from go2nav.training.go2_pajepa_reachability import N_MEM_REACH, select_global_keyframes
from go2nav.training.go2_spatial_hjepa import load_spatial_hjepa


def _bilinear_sample_grid(grid: np.ndarray, low: np.ndarray, res: float, pts: np.ndarray,
                          fill_oob: float = 0.60) -> np.ndarray:
    """Fast vectorized bilinear interpolation of 2D lattice `(H, W)` at arbitrary `pts (..., 2)`."""
    h, w = grid.shape
    fx = (pts[..., 0] - low[0]) / res
    fy = (pts[..., 1] - low[1]) / res
    inb = (fx >= 0.0) & (fx <= h - 1.0001) & (fy >= 0.0) & (fy <= w - 1.0001)
    fx_c = np.clip(fx, 0.0, h - 1.0001)
    fy_c = np.clip(fy, 0.0, w - 1.0001)
    ix = np.floor(fx_c).astype(np.int32)
    iy = np.floor(fy_c).astype(np.int32)
    tx = fx_c - ix
    ty = fy_c - iy
    v00 = grid[ix, iy]
    v10 = grid[ix + 1, iy]
    v01 = grid[ix, iy + 1]
    v11 = grid[ix + 1, iy + 1]
    val = ((1.0 - tx) * (1.0 - ty) * v00 + tx * (1.0 - ty) * v10
           + (1.0 - tx) * ty * v01 + tx * ty * v11)
    return np.where(inb, val, fill_oob)


class PoseAlignedJEPAModel:
    """Online episodic memory + frozen PoseAlignedJEPA encoder/predictor + frozen-latent readouts."""

    def __init__(self, spec: str, device: str = None):
        parts = [p.strip() for p in spec.split('|')]
        if len(parts) not in (5, 6):
            raise ValueError(
                'pajepa_elm spec must be '
                '"pa_world.pt|static_ro.pt|dynamic_ro.pt|elm_world.pt|elm_v2.pt[|reachability_ro.pt]", '
                f'got: {spec}'
            )
        pa_world_p, static_p, dynamic_p, elm_world_p, elm_p = parts[:5]
        reach_p = parts[5] if len(parts) == 6 else None
        self.device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
        if self.device.type == 'cuda':
            torch.backends.cuda.enable_flash_sdp(False)
            torch.backends.cuda.enable_mem_efficient_sdp(False)

        # 1. Frozen pure PoseAlignedJEPA (E_theta + P_phi)
        self.pa_world, self.pa_cfg = load_pose_aligned_jepa(pa_world_p, self.device)

        # 2. Frozen-JEPA Static Wall-Clearance Readout
        sck = torch.load(static_p, map_location='cpu', weights_only=False)
        self.static_cfg = FrozenStaticReadoutConfig(**sck['config'])
        self.static_ro = FrozenJEPAStaticReadout(self.static_cfg).to(self.device).eval()
        self.static_ro.load_state_dict(sck['model'])
        for p in self.static_ro.parameters():
            p.requires_grad_(False)

        # 3. Frozen-JEPA Dynamic Occupancy & Clearance Readout
        dck = torch.load(dynamic_p, map_location='cpu', weights_only=False)
        self.dynamic_cfg = FrozenDynamicReadoutConfig(**dck['config'])
        self.dynamic_ro = FrozenJEPADynamicReadout(self.dynamic_cfg).to(self.device).eval()
        self.dynamic_ro.load_state_dict(dck['model'])
        for p in self.dynamic_ro.parameters():
            p.requires_grad_(False)

        # 3b. Optional Frozen-JEPA Global Dynamic Reachability & Sealing Readout
        self.reach_ro = None
        if reach_p:
            rck = torch.load(reach_p, map_location='cpu', weights_only=False)
            self.reach_cfg = FrozenReachabilityReadoutConfig(**rck['config'])
            self.reach_ro = FrozenJEPAReachabilityReadout(self.reach_cfg).to(self.device).eval()
            self.reach_ro.load_state_dict(rck['model'])
            for p in self.reach_ro.parameters():
                p.requires_grad_(False)

        # 4. Frozen ELM-V for long-range static goal value V_theta(q, g)
        self.elm_world, _ = load_spatial_hjepa(elm_world_p, self.device)
        self.elm_world.eval()
        for p in self.elm_world.parameters():
            p.requires_grad_(False)
        norm_p = Path(elm_world_p).with_name('readouts_total.pt')
        nck = torch.load(norm_p, map_location='cpu', weights_only=False)
        self.lid_mean = torch.from_numpy(nck['lid_mean'].astype(np.float32)).to(self.device)
        self.lid_spread = torch.from_numpy(nck['lid_spread'].astype(np.float32)).to(self.device)
        eck = torch.load(elm_p, map_location='cpu', weights_only=False)
        self.elm_cfg = EpisodicMemoryConfig(**eck['config'])
        self.elm = EpisodicLatentMemoryValue(self.elm_cfg).to(self.device).eval()
        self.elm.load_state_dict(eck['model'])
        for p in self.elm.parameters():
            p.requires_grad_(False)

        self.reset()

    def reset(self):
        self.pa_frames = deque(maxlen=40)       # recent frames at 0.1 s for exact 0.3 s cadence history
        self.pa_kfs = []                        # spatially deduped episodic frozen JEPA keyframes
        self.elm_kfs = []                       # spatially deduped episodic ELM-V keyframes
        self.elm_cur = None
        self._cur_t = -1.0
        self._cache_key = None
        self._elm_mem_cache = None
        self._zhat_cache = None
        self._stat_grid_cache = None
        self._reach_cache = None

    @torch.no_grad()
    def observe(self, time_s: float, scan, robot_xy, robot_yaw: float, geometry=None):
        """Encode raw 720-ray LiDAR scan strictly into frozen JEPA latents (zero raw scan retention)."""
        self._cur_t = float(time_s)
        rm = np.asarray(scan[0], dtype=np.float32)
        rv = np.asarray(scan[1], dtype=bool)
        pose = np.array([float(robot_xy[0]), float(robot_xy[1]), float(robot_yaw)], dtype=np.float32)

        # Encode with frozen PoseAlignedJEPA encoder E_theta -> (72, 192)
        rt = torch.from_numpy(rm[None]).to(self.device)
        vt = torch.from_numpy(rv[None]).to(self.device)
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == 'cuda'):
            z_pa = self.pa_world.encoder(rt, vt)[0].float().cpu()
        self.pa_frames.append(dict(t=self._cur_t, pose=pose, z=z_pa))

        # Spatial keyframe dedup for static wall-clearance episodic memory
        add_pa = len(self.pa_kfs) == 0
        if not add_pa:
            d_min = min(math.hypot(pose[0] - k['pose'][0], pose[1] - k['pose'][1]) for k in self.pa_kfs)
            a_min = min(abs(((pose[2] - k['pose'][2] + math.pi) % (2.0 * math.pi)) - math.pi) for k in self.pa_kfs[-4:])
            add_pa = (d_min >= 0.35) or (a_min >= 0.40)
        if add_pa:
            self.pa_kfs.append(dict(pose=pose, z=z_pa))
            if len(self.pa_kfs) > 96:
                self.pa_kfs.pop(0)

        # Encode frozen 36-sector z1 for ELM-V goal value V_theta (exact normalized input!)
        sec = sectorize_lidar(rm, rv, n_sectors=36)
        xl = ((torch.from_numpy(sec).to(self.device) - self.lid_mean) / self.lid_spread)[None, None]
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == 'cuda'):
            z1_elm = self.elm_world.encode_l1(xl, target=False)[0, 0].float().cpu()
        self.elm_cur = dict(pose=pose, z1=z1_elm)
        add_elm = len(self.elm_kfs) == 0
        if not add_elm:
            d_min = min(math.hypot(pose[0] - k['pose'][0], pose[1] - k['pose'][1]) for k in self.elm_kfs)
            a_min = min(abs(((pose[2] - k['pose'][2] + math.pi) % (2.0 * math.pi)) - math.pi) for k in self.elm_kfs[-4:])
            add_elm = (d_min >= 0.35) or (a_min >= 0.35)
        if add_elm:
            self.elm_kfs.append(dict(pose=pose, z1=z1_elm))
            if len(self.elm_kfs) > int(self.elm_cfg.max_mem) - 1:
                # Keep spatially diverse subset
                self.elm_kfs.pop(0)

    def _key(self, cur_xy, cur_yaw):
        return (round(float(cur_xy[0]), 4), round(float(cur_xy[1]), 4),
                round(float(cur_yaw), 4), round(self._cur_t, 3), len(self.pa_frames))

    @torch.no_grad()
    def static_clearance_grid(self, cur_xy: np.ndarray, cur_yaw: float,
                              half_m: float = 2.8, res: float = 0.07):
        """Evaluate frozen-JEPA continuous static clearance `d_stat(x, y)` once per plan on a local lattice."""
        key = (self._key(cur_xy, cur_yaw), half_m, res)
        if self._stat_grid_cache is not None and self._stat_grid_cache[0] == key:
            return self._stat_grid_cache[1]

        cur_xy = np.asarray(cur_xy, dtype=np.float32)
        cur_yaw = float(cur_yaw)
        avail = list(self.pa_kfs)
        if self.pa_frames:
            latest = self.pa_frames[-1]
            if not avail or math.hypot(avail[-1]['pose'][0] - latest['pose'][0],
                                       avail[-1]['pose'][1] - latest['pose'][1]) > 0.02:
                avail.append(dict(pose=latest['pose'], z=latest['z']))
        poses = [k['pose'] for k in avail]
        sel = select_spatial_keyframes(poses, cur_xy, n_mem=N_MEM_STAT)

        n_m = N_MEM_STAT
        mz = torch.zeros((1, n_m, self.pa_cfg.n_tokens, self.pa_cfg.d_model), dtype=torch.float32, device=self.device)
        mxy = np.zeros((1, n_m, 2), dtype=np.float32)
        myaw = np.zeros((1, n_m), dtype=np.float32)
        mm = np.zeros((1, n_m), dtype=bool)
        c, s = math.cos(-cur_yaw), math.sin(-cur_yaw)
        for mi, si in enumerate(sel):
            mz[0, mi] = avail[si]['z'].to(self.device)
            px, py, pyaw = avail[si]['pose']
            dx, dy = float(px) - float(cur_xy[0]), float(py) - float(cur_xy[1])
            mxy[0, mi] = (c * dx - s * dy, s * dx + c * dy)
            myaw[0, mi] = (((float(pyaw) - cur_yaw + math.pi) % (2.0 * math.pi)) - math.pi)
            mm[0, mi] = True

        mem_state = self.static_ro.encode_memory(
            mz, torch.from_numpy(mxy).to(self.device),
            torch.from_numpy(myaw).to(self.device),
            mem_mask=torch.from_numpy(mm).to(self.device),
        )

        n_g = int(round(2.0 * half_m / res)) + 1
        offs = np.linspace(-half_m, half_m, n_g, dtype=np.float32)
        gx, gy = np.meshgrid(cur_xy[0] + offs, cur_xy[1] + offs, indexing='ij')
        pts_w = np.stack((gx, gy), axis=-1).reshape(-1, 2)
        qdx, qdy = pts_w[:, 0] - cur_xy[0], pts_w[:, 1] - cur_xy[1]
        q_ego = np.stack((c * qdx - s * qdy, s * qdx + c * qdy), axis=-1).astype(np.float32)

        clr_l, pw_l = [], []
        chunk = 1024
        for j in range(0, len(q_ego), chunk):
            qt = torch.from_numpy(q_ego[None, j:j + chunk]).to(self.device)
            out = self.static_ro.decode_queries(mem_state, qt)
            clr_l.append(out['clear_m'][0].cpu().numpy())
            pw_l.append(torch.sigmoid(out['wall_logit'][0]).cpu().numpy())
        clr_g = np.concatenate(clr_l, axis=0).reshape(n_g, n_g)
        pw_g = np.concatenate(pw_l, axis=0).reshape(n_g, n_g)
        res_d = dict(clr_grid=clr_g, pw_grid=pw_g, low=np.array([cur_xy[0] - half_m, cur_xy[1] - half_m], dtype=np.float32),
                     res=float(res), n_g=n_g, pts_w=pts_w)
        self._stat_grid_cache = (key, res_d)
        return res_d

    @torch.no_grad()
    def predict_jepa_futures(self, cur_xy: np.ndarray, cur_yaw: float):
        """Run frozen `PoseAlignedJEPA` predictor `P_phi` once per plan across all 8 future horizons."""
        key = self._key(cur_xy, cur_yaw)
        if self._zhat_cache is not None and self._zhat_cache[0] == key:
            return self._zhat_cache[1]

        n_buf = len(self.pa_frames)
        frames_h, valid_h = [], []
        for bi in range(N_HIST - 1, -1, -1):
            idx = n_buf - 1 - bi * CADENCE_FRAMES
            frames_h.append(self.pa_frames[max(idx, 0)])
            valid_h.append(idx >= 0)
        valid_h[-1] = True

        hz = torch.stack([fr['z'] for fr in frames_h], dim=0).unsqueeze(0).to(self.device)
        p_arr = np.stack([fr['pose'] for fr in frames_h], axis=0).astype(np.float32)
        cur_xy = np.asarray(cur_xy, dtype=np.float32)
        cur_yaw = float(cur_yaw)
        c, s = math.cos(-cur_yaw), math.sin(-cur_yaw)
        dx, dy = p_arr[:, 0] - cur_xy[0], p_arr[:, 1] - cur_xy[1]
        h_xy = np.stack((c * dx - s * dy, s * dx + c * dy), axis=-1).astype(np.float32)
        h_yaw = (((p_arr[:, 2] - cur_yaw + math.pi) % (2.0 * math.pi)) - math.pi).astype(np.float32)
        h_age = np.linspace(CADENCE_S * (N_HIST - 1), 0.0, N_HIST, dtype=np.float32)

        n_h = len(FUT_DT_S)
        dt_t = torch.tensor(FUT_DT_S, dtype=torch.float32, device=self.device)[None]
        zeros_xy = torch.zeros((1, n_h, 2), dtype=torch.float32, device=self.device)
        zeros_yaw = torch.zeros((1, n_h), dtype=torch.float32, device=self.device)

        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == 'cuda'):
            ctx = self.pa_world.encode_context(
                hz,
                torch.from_numpy(h_xy[None]).to(self.device),
                torch.from_numpy(h_yaw[None]).to(self.device),
                torch.from_numpy(h_age[None]).to(self.device),
                hist_mask=torch.tensor([valid_h], dtype=torch.bool, device=self.device),
            )
            z_hat = self.pa_world.predict_from_context(ctx, zeros_xy, zeros_yaw, dt_t)[0].float()  # (8, 72, D)
        z_now = hz[0, -1].float()  # (72, D)
        val = (z_now, z_hat, c, s)
        self._zhat_cache = (key, val)
        return val

    @torch.no_grad()
    def dynamic_risk_at_horizons(self, cur_xy: np.ndarray, cur_yaw: float, pts_by_h: np.ndarray):
        """Decode dynamic `(p_occ, p_soft, clear_m)` for `pts_by_h (8, Q, 2)` strictly from frozen `(z_now, z_hat)`."""
        z_now, z_hat, c, s = self.predict_jepa_futures(cur_xy, cur_yaw)
        cur_xy = np.asarray(cur_xy, dtype=np.float32)
        n_h, n_q = pts_by_h.shape[:2]
        qdx = pts_by_h[..., 0] - cur_xy[0]
        qdy = pts_by_h[..., 1] - cur_xy[1]
        q_ego = np.stack((c * qdx - s * qdy, s * qdx + c * qdy), axis=-1).astype(np.float32)

        zn_rep = z_now.unsqueeze(0).expand(n_h, -1, -1)
        dts = torch.tensor(FUT_DT_S, dtype=torch.float32, device=self.device)
        po_l, ps_l, cl_l = [], [], []
        chunk = 512
        for j in range(0, n_q, chunk):
            qt = torch.from_numpy(q_ego[:, j:j + chunk]).to(self.device)
            out = self.dynamic_ro(zn_rep, z_hat, dts, qt)
            po_l.append(torch.sigmoid(out['occ_logit']).cpu().numpy())
            ps_l.append(torch.sigmoid(out['soft_logit']).cpu().numpy())
            cl_l.append(out['clear_m'].cpu().numpy())
        return np.concatenate(po_l, axis=1), np.concatenate(ps_l, axis=1), np.concatenate(cl_l, axis=1)

    @torch.no_grad()
    def dynamic_risk_horizon_idx(self, cur_xy: np.ndarray, cur_yaw: float, pts_w: np.ndarray, h_idx: int = 7):
        """Decode dynamic `(p_occ, p_soft, clear_m)` for a single horizon index (e.g. `h_idx=7 -> 6.3 s`)."""
        z_now, z_hat, c, s = self.predict_jepa_futures(cur_xy, cur_yaw)
        cur_xy = np.asarray(cur_xy, dtype=np.float32)
        qdx, qdy = pts_w[:, 0] - cur_xy[0], pts_w[:, 1] - cur_xy[1]
        q_ego = np.stack((c * qdx - s * qdy, s * qdx + c * qdy), axis=-1).astype(np.float32)
        zn = z_now.unsqueeze(0)
        zf = z_hat[h_idx:h_idx + 1]
        dt = torch.tensor([FUT_DT_S[h_idx]], dtype=torch.float32, device=self.device)
        po_l, ps_l, cl_l = [], [], []
        chunk = 1024
        for j in range(0, len(q_ego), chunk):
            qt = torch.from_numpy(q_ego[None, j:j + chunk]).to(self.device)
            out = self.dynamic_ro(zn, zf, dt, qt)
            po_l.append(torch.sigmoid(out['occ_logit'][0]).cpu().numpy())
            ps_l.append(torch.sigmoid(out['soft_logit'][0]).cpu().numpy())
            cl_l.append(out['clear_m'][0].cpu().numpy())
        return np.concatenate(po_l, axis=0), np.concatenate(ps_l, axis=0), np.concatenate(cl_l, axis=0)

    @torch.no_grad()
    def global_reachability(self, cur_xy: np.ndarray, cur_yaw: float,
                            target_xy: np.ndarray, query_xy: np.ndarray):
        """Evaluate global 6.3 s `(p_sealed, excess_m)` strictly from frozen global episodic JEPA memory + `z_hat_6.3s`."""
        cur_xy = np.asarray(cur_xy, dtype=np.float32)
        cur_yaw = float(cur_yaw)
        target_xy = np.asarray(target_xy, dtype=np.float32)
        key = (self._key(cur_xy, cur_yaw), round(float(target_xy[0]), 3), round(float(target_xy[1]), 3))
        if self._reach_cache is None or self._reach_cache[0] != key:
            z_now, z_hat, c, s = self.predict_jepa_futures(cur_xy, cur_yaw)
            z63 = z_hat[-1]
            avail = list(self.pa_kfs)
            if self.pa_frames:
                latest = self.pa_frames[-1]
                if not avail or math.hypot(avail[-1]['pose'][0] - latest['pose'][0],
                                           avail[-1]['pose'][1] - latest['pose'][1]) > 0.02:
                    avail.append(dict(pose=latest['pose'], z=latest['z']))
            n_m = int(self.reach_cfg.n_mem)
            sel = select_global_keyframes([k['pose'] for k in avail], cur_xy, n_mem=n_m)
            mz = torch.zeros((1, n_m, self.pa_cfg.n_tokens, self.pa_cfg.d_model), dtype=torch.float32, device=self.device)
            mxy = np.zeros((1, n_m, 2), dtype=np.float32)
            myaw = np.zeros((1, n_m), dtype=np.float32)
            mm = np.zeros((1, n_m), dtype=bool)
            for mi, si in enumerate(sel):
                mz[0, mi] = avail[si]['z'].to(self.device)
                px, py, pyaw = avail[si]['pose']
                dx, dy = float(px) - float(cur_xy[0]), float(py) - float(cur_xy[1])
                mxy[0, mi] = (c * dx - s * dy, s * dx + c * dy)
                myaw[0, mi] = (((float(pyaw) - cur_yaw + math.pi) % (2.0 * math.pi)) - math.pi)
                mm[0, mi] = True
            gdx, gdy = float(target_xy[0] - cur_xy[0]), float(target_xy[1] - cur_xy[1])
            g_ego = torch.tensor([[c * gdx - s * gdy, s * gdx + c * gdy]], dtype=torch.float32, device=self.device)
            scene = self.reach_ro.encode_scene(
                mz, torch.from_numpy(mxy).to(self.device), torch.from_numpy(myaw).to(self.device),
                z_now.unsqueeze(0), z63.unsqueeze(0), g_ego, mem_mask=torch.from_numpy(mm).to(self.device),
            )
            self._reach_cache = (key, (scene, c, s))
        scene, c, s = self._reach_cache[1]
        qdx, qdy = query_xy[:, 0] - cur_xy[0], query_xy[:, 1] - cur_xy[1]
        q_ego = np.stack((c * qdx - s * qdy, s * qdx + c * qdy), axis=-1).astype(np.float32)
        out = self.reach_ro.decode_queries(scene, torch.from_numpy(q_ego[None]).to(self.device))
        return torch.sigmoid(out['sealed_logit'][0]).cpu().numpy(), out['excess_m'][0].cpu().numpy()

    @torch.no_grad()
    def belief_value(self, cur_xy: np.ndarray, cur_yaw: float, target_xy: np.ndarray, query_xy: np.ndarray):
        """Query frozen `ELM-V` static geodesic goal value `V_theta(q, g)`."""
        cur_xy = np.asarray(cur_xy, dtype=np.float32)
        cur_yaw = float(cur_yaw)
        target_xy = np.asarray(target_xy, dtype=np.float32)
        m_state, g_t, c, s = self._ensure_elm_memory(cur_xy, cur_yaw, target_xy)
        qdx, qdy = query_xy[:, 0] - cur_xy[0], query_xy[:, 1] - cur_xy[1]
        q_xy = np.stack((c * qdx - s * qdy, s * qdx + c * qdy), axis=-1).astype(np.float32)
        v_parts = []
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == 'cuda'):
            for j in range(0, len(q_xy), 2048):
                qt = torch.from_numpy(q_xy[None, j:j + 2048]).to(self.device)
                out = self.elm.decode_queries(m_state, qt, g_t)
                v_parts.append(out['value_m'][0].float().cpu().numpy())
        return np.concatenate(v_parts, axis=0)

    @torch.no_grad()
    def belief_wall_prob(self, cur_xy: np.ndarray, cur_yaw: float, target_xy: np.ndarray, query_xy: np.ndarray):
        """Query frozen `ELM-V` static wall probability `p_wall(q)` across the global neural belief lattice."""
        cur_xy = np.asarray(cur_xy, dtype=np.float32)
        cur_yaw = float(cur_yaw)
        target_xy = np.asarray(target_xy, dtype=np.float32)
        m_state, g_t, c, s = self._ensure_elm_memory(cur_xy, cur_yaw, target_xy)
        qdx, qdy = query_xy[:, 0] - cur_xy[0], query_xy[:, 1] - cur_xy[1]
        q_xy = np.stack((c * qdx - s * qdy, s * qdx + c * qdy), axis=-1).astype(np.float32)
        pw_parts = []
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == 'cuda'):
            for j in range(0, len(q_xy), 2048):
                qt = torch.from_numpy(q_xy[None, j:j + 2048]).to(self.device)
                out = self.elm.decode_queries(m_state, qt, g_t)
                pw_parts.append(torch.sigmoid(out['wall_logit'][0].float()).cpu().numpy())
        return np.concatenate(pw_parts, axis=0)

    @torch.no_grad()
    def _ensure_elm_memory(self, cur_xy: np.ndarray, cur_yaw: float, target_xy: np.ndarray):
        key = (self._key(cur_xy, cur_yaw), round(float(target_xy[0]), 3), round(float(target_xy[1]), 3))
        if self._elm_mem_cache is None or self._elm_mem_cache[0] != key:
            kfs = list(self.elm_kfs)
            if self.elm_cur is not None:
                if not kfs or math.hypot(kfs[-1]['pose'][0] - self.elm_cur['pose'][0],
                                         kfs[-1]['pose'][1] - self.elm_cur['pose'][1]) > 0.02:
                    kfs.append(self.elm_cur)
            max_k = int(self.elm_cfg.max_mem)
            if len(kfs) > max_k:
                kfs = kfs[-max_k:]
            c, s = math.cos(-cur_yaw), math.sin(-cur_yaw)
            z_stack = torch.stack([k['z1'] for k in kfs], dim=0).unsqueeze(0).to(self.device)
            p_arr = np.stack([k['pose'] for k in kfs], axis=0)
            dx, dy = p_arr[:, 0] - cur_xy[0], p_arr[:, 1] - cur_xy[1]
            m_xy = np.stack((c * dx - s * dy, s * dx + c * dy), axis=-1).astype(np.float32)
            m_yaw = (((p_arr[:, 2] - cur_yaw + math.pi) % (2.0 * math.pi)) - math.pi).astype(np.float32)
            gdx, gdy = float(target_xy[0] - cur_xy[0]), float(target_xy[1] - cur_xy[1])
            g_xy = np.array([[c * gdx - s * gdy, s * gdx + c * gdy]], dtype=np.float32)
            g_t = torch.from_numpy(g_xy).to(self.device)
            k_len = len(kfs)
            m_rec = np.linspace(0.0, 1.0, k_len, dtype=np.float32) if k_len > 1 else np.ones((1,), dtype=np.float32)
            with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == 'cuda'):
                m_state = self.elm.encode_memory(
                    z_stack,
                    torch.from_numpy(m_xy[None]).to(self.device),
                    torch.from_numpy(m_yaw[None]).to(self.device),
                    torch.ones((1, k_len), dtype=torch.bool, device=self.device),
                    g_t,
                    mem_recency=torch.from_numpy(m_rec[None]).to(self.device),
                )
            self._elm_mem_cache = (key, (m_state, g_t, c, s))
        return self._elm_mem_cache[1]


class PoseAlignedJEPAPlanner:
    """Zero-map, zero-grid, pure Pose-Aligned 72-Token JEPA MPC planner (zero ego-polar L1 H-JEPA)."""

    def __init__(self, *, horizon_s: float = 6.4, seed: int = 0, model: str = None,
                 max_speed: float = None, lateral: bool = True, arrive_m: float = ARRIVE_M):
        self.frames = int(round(horizon_s / FRAME_S))
        if isinstance(model, str):
            _, _, path = model.partition(':')
            self.model = PoseAlignedJEPAModel(path)
        else:
            self.model = model
        self.speeds = SPEEDS if max_speed is None else tuple(v * max_speed / SPEEDS[0] for v in SPEEDS)
        self.max_speed = max_speed
        self.lateral = lateral
        self.arrive_m = arrive_m
        self.rng = np.random.default_rng(seed)
        self.walker_price = float(os.environ.get('GO2NAV_WALKER_PRICE', '300.0'))
        self.wall_price = float(os.environ.get('GO2NAV_ELM_WALL_PRICE', '400.0'))
        self.sealed_price = float(os.environ.get('GO2NAV_SEALED_PRICE', '120.0'))
        self.st_occ_prior = float(os.environ.get('GO2NAV_PA_OCC_PRIOR', '0.12'))
        self.st_soft_prior = float(os.environ.get('GO2NAV_PA_SOFT_PRIOR', '0.18'))
        self.global_risk_prior = float(os.environ.get('GO2NAV_PA_GLOBAL_PRIOR', '0.14'))
        self.global_risk_lambda = float(os.environ.get('GO2NAV_PA_GLOBAL_LAMBDA', '100.0'))
        self.global_excess_cap = float(os.environ.get('GO2NAV_PA_EXCESS_CAP', '12.0'))
        self.body_wall_margin = float(os.environ.get('GO2NAV_PA_WALL_MARGIN', '0.02'))
        self._last_nbf = None
        self.previous = None
        self.target = None

    def _roll_bearing_tapes(self, snapshot, specs, target: np.ndarray) -> np.ndarray:
        count, frames = len(specs), self.frames
        xy = np.tile(snapshot['xy'], (count, 1)).astype(float)
        yaw = np.full(count, float(snapshot['yaw']), dtype=float)
        executed = np.tile(snapshot['executed'], (count, 1)).astype(float)
        requested = np.zeros((count, frames, 3), dtype=float)

        use_goal = np.array([s[0] is None for s in specs], bool)
        bear0 = np.array([0.0 if s[0] is None else float(s[0]) for s in specs], float)
        waits = np.array([int(s[1]) for s in specs], int)
        stop_at = np.array([int(s[2]) for s in specs], int)
        backing = np.array([bool(s[3]) for s in specs], bool)
        speed = np.array([float(s[4]) for s in specs], float)

        for t in range(frames):
            off = target[None] - xy
            dist = np.linalg.norm(off, axis=1)
            desired = np.where(use_goal, np.arctan2(off[:, 1], off[:, 0]), bear0)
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
                                     np.clip(2.0 * body[:, 1], -0.2, 0.2), np.zeros(count)), axis=1)
                else:
                    b_loc = np.where(body[:, 0] >= 0.0, np.arctan2(body[:, 1], body[:, 0]),
                                     np.arctan2(-body[:, 1], -body[:, 0]))
                    appr = np.stack((np.clip(2.0 * body[:, 0], -REVERSE_M_S, speed) * (np.cos(b_loc) ** 2),
                                     np.zeros(count), np.clip(TURN_GAIN * b_loc, -0.8, 0.8)), axis=1)
                cmd = np.where(close[:, None], appr, cmd)
            holding = (t < waits) | (t >= stop_at) | (use_goal & (dist <= self.arrive_m))
            cmd = np.where(holding[:, None], 0.0, cmd)
            requested[:, t] = cmd
            executed = kin.limit(cmd, executed)
            c, s = np.cos(yaw), np.sin(yaw)
            vx = c * executed[:, 0] - s * executed[:, 1]
            vy = s * executed[:, 0] + c * executed[:, 1]
            xy = xy + np.stack((vx, vy), axis=1) * FRAME_S
            yaw = wrap(yaw + executed[:, 2] * FRAME_S)
        return requested

    def _roll_belief_field_tapes(self, snapshot, target: np.ndarray):
        """Zero-map `NBF v3`: corridor-following goal + 10 FPS bay trajectories (`wait in {0, 2, 4, 6.4 s}`)."""
        cur_xy = np.asarray(snapshot['xy'], dtype=np.float32)
        cur_yaw = float(snapshot['yaw'])
        sg = self.model.static_clearance_grid(cur_xy, cur_yaw, half_m=2.8, res=0.07)
        # Downsample 81x81 -> 41x41 (res=0.14 m) for fast MCP bay & goal geodesic fields
        clr_41 = sg['clr_grid'][::2, ::2]
        n_g = clr_41.shape[0]
        res = sg['res'] * 2.0
        low = sg['low'].copy()
        offs = np.arange(n_g, dtype=np.float32) * res
        gx, gy = np.meshgrid(low[0] + offs, low[1] + offs, indexing='ij')
        pts_w = np.stack((gx, gy), axis=-1).reshape(-1, 2)
        v_grid = self.model.belief_value(cur_xy, cur_yaw, target, pts_w).reshape(n_g, n_g)

        # Free space strictly from continuous frozen-JEPA wall clearance (Go2 half-width ~0.22 m)
        mid = n_g // 2
        c_free = (clr_41 >= 0.22)
        cost = np.where(c_free, 1.0 + 3.0 * np.clip((0.36 - clr_41) / 0.14, 0.0, 1.0), -1.0)
        cost[mid, mid] = 1.0
        self._last_nbf = dict(low=low, res=res, n_g=n_g, pts_w=pts_w, v_grid=v_grid, clr_grid=clr_41, cost=cost)

        # Pick 10 spatially diverse local free-space bays via farthest-point sampling
        d_rob = np.linalg.norm(pts_w - cur_xy[None], axis=-1).reshape(n_g, n_g)
        bay_mask = (clr_41 >= 0.26) & (d_rob >= 0.55) & (d_rob <= 2.65)
        bay_ijs = np.argwhere(bay_mask)
        sel_bays = []
        if len(bay_ijs) > 0:
            bay_pts = low[None] + bay_ijs * res
            d_min = np.linalg.norm(bay_pts - cur_xy[None], axis=-1)
            for _ in range(min(10, len(bay_ijs))):
                bi = int(np.argmax(d_min))
                if float(d_min[bi]) < 0.40:
                    break
                sel_bays.append(tuple(int(x) for x in bay_ijs[bi]))
                d_min = np.minimum(d_min, np.linalg.norm(bay_pts - bay_pts[bi:bi + 1], axis=-1))

        # Build neural-field geodesic cost fields: index 0 = goal, indices 1..B = passing bays
        valid_c = cost > 0
        fields = [np.where(valid_c, v_grid + 2.5 * np.clip((0.34 - clr_41) / 0.14, 0.0, 1.0), 1e4)]
        bay_world_pts = []
        for ij in sel_bays:
            f_bay = MCP_Geometric(cost, fully_connected=True).find_costs([ij])[0] * res
            fields.append(np.where(np.isfinite(f_bay), f_bay, 1e4))
            bay_world_pts.append(low + np.asarray(ij, dtype=np.float32) * res)

        # Build program list: goal at 3 speeds (fwd & back) + 10 bays x waits {0, 2, 4, 6.4 s} (fwd & back)
        progs, names = [], []
        for spd in self.speeds:
            for bk in (False, True):
                progs.append((0, 0, bk, spd))
                names.append(f'nbf_goal{"_backing" if bk else ""}@{spd:g}')
        s_fast = self.speeds[0]
        for bi in range(len(sel_bays)):
            for w_s in (0.0, 2.0, 4.0, 6.4):
                wf = min(int(round(w_s / FRAME_S)), self.frames)
                for bk in (False, True):
                    progs.append((bi + 1, wf, bk, s_fast))
                    names.append(f'nbf_bay{bi}_w{w_s:g}{"_backing" if bk else ""}')

        count, frames = len(progs), self.frames
        xy = np.tile(cur_xy, (count, 1)).astype(float)
        yaw = np.full(count, cur_yaw, dtype=float)
        executed = np.tile(snapshot['executed'], (count, 1)).astype(float)
        requested = np.zeros((count, frames, 3), dtype=float)

        f_ids = np.array([p[0] for p in progs], int)
        waits = np.array([p[1] for p in progs], int)
        backing = np.array([p[2] for p in progs], bool)
        speed = np.array([p[3] for p in progs], float)
        mode = np.where(f_ids > 0, 0, 2)     # 0: drive to bay, 1: wait in bay, 2: drive to goal
        wait_rem = waits.copy()
        bay_xy_arr = np.zeros((count, 2), dtype=float)
        for ci, fi in enumerate(f_ids):
            if fi > 0:
                bay_xy_arr[ci] = bay_world_pts[fi - 1]

        ring_ang = np.linspace(-np.pi, np.pi, 16, endpoint=False)
        ring_off = np.stack((np.cos(ring_ang), np.sin(ring_ang)), axis=-1) * 0.30
        f_stack = np.stack(fields, axis=0)

        for t in range(frames):
            # Transition 0 -> 1 on arriving at bay (< 0.22 m); 1 -> 2 when wait finishes
            arr_bay = (mode == 0) & (np.linalg.norm(xy - bay_xy_arr, axis=-1) < 0.22)
            mode = np.where(arr_bay, np.where(wait_rem > 0, 1, 2), mode)
            holding = (mode == 1)
            wait_rem = np.where(holding, wait_rem - 1, wait_rem)
            mode = np.where(holding & (wait_rem <= 0), 2, mode)

            active_f = np.where(mode == 0, f_ids, 0)
            probe = xy[:, None, :] + ring_off[None, :, :]
            ix = np.clip(np.rint((probe[..., 0] - low[0]) / res).astype(int), 0, n_g - 1)
            iy = np.clip(np.rint((probe[..., 1] - low[1]) / res).astype(int), 0, n_g - 1)
            vals = f_stack[active_f[:, None], ix, iy]
            best_a = np.argmin(vals, axis=1)
            desired = ring_ang[best_a]

            off_t = target[None] - xy
            dist_t = np.linalg.norm(off_t, axis=-1)
            near_t = (mode == 2) & (dist_t < 0.70)
            desired = np.where(near_t, np.arctan2(off_t[:, 1], off_t[:, 0]), desired)

            err = wrap(desired - yaw)
            back = backing & (np.abs(err) > 1.75)
            turn = np.where(back, wrap(err - np.pi), err)
            aligned = np.abs(turn) < ALIGNED_RAD
            fwd = np.where(back, -REVERSE_M_S, speed) * (np.cos(turn) ** 2) * aligned
            cmd = np.stack((fwd, np.zeros(count), np.clip(TURN_GAIN * turn, -0.8, 0.8)), axis=1)
            cmd = np.where((holding | ((mode == 2) & (dist_t <= self.arrive_m)))[:, None], 0.0, cmd)

            requested[:, t] = cmd
            executed = kin.limit(cmd, executed)
            c, s = np.cos(yaw), np.sin(yaw)
            vx = c * executed[:, 0] - s * executed[:, 1]
            vy = s * executed[:, 0] + c * executed[:, 1]
            xy = xy + np.stack((vx, vy), axis=1) * FRAME_S
            yaw = wrap(yaw + executed[:, 2] * FRAME_S)
        return requested, names

    def proposals(self, snapshot, target: np.ndarray):
        frames = self.frames
        s_fast = self.speeds[0]
        yaw0 = float(snapshot['yaw'])
        specs, names, tapes = [], [], []

        # 1. Hold + direct goal approach (for exact <4 cm arrival) + cardinal short backing
        specs.append((yaw0, frames, frames, False, s_fast))
        names.append('hold')
        for spd in self.speeds:
            for bk in (False, True):
                specs.append((None, 0, frames, bk, spd))
                names.append(f'goal{"_backing" if bk else ""}@{spd:g}')
        df_short = min(int(round(2.4 / FRAME_S)), frames)
        for deg in (0, 90, -90, 180):
            b = wrap(yaw0 + math.radians(deg))
            specs.append((b, 0, df_short, True, s_fast))
            names.append(f'back_{deg:+d}')
            specs.append((b, 0, frames, False, s_fast))
            names.append(f'dir_{deg:+d}')

        base_tapes = self._roll_bearing_tapes(snapshot, specs, target)
        tapes.append(base_tapes)
        bases = [base_tapes[1]]

        if len(self.model.pa_frames) > 0:
            nbf_tapes, nbf_names = self._roll_belief_field_tapes(snapshot, target)
            tapes.append(nbf_tapes)
            names = names + nbf_names
            bases.insert(0, nbf_tapes[0])

        if self.previous is not None:
            shifted = np.concatenate((self.previous[REPLAN_FRAMES:], np.repeat(self.previous[-1:], REPLAN_FRAMES, 0)))
            tapes.append(shifted[None])
            names.append('previous')
            bases.insert(0, shifted)

        n_gauss = 24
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

    def costs(self, snapshot, target: np.ndarray, requested: np.ndarray):
        """Pure pose-aligned JEPA expected-risk Bellman objective (ZERO ego-polar L1 H-JEPA!)."""
        count, frames = requested.shape[:2]
        cur_xy = np.asarray(snapshot['xy'], dtype=np.float32)
        cur_yaw = float(snapshot['yaw'])
        xy, yaw = integrate(snapshot, requested)

        # 1. Oriented rectangular chassis static wall clearance across ALL 64 frames from frozen JEPA!
        sg = self.model.static_clearance_grid(cur_xy, cur_yaw, half_m=2.8, res=0.07)
        bpts = kin.body_points(xy, yaw)  # (K, T, n_outline, 2)
        wall_clr = _bilinear_sample_grid(sg['clr_grid'], sg['low'], sg['res'], bpts, fill_oob=0.60).min(axis=-1)
        wall_clr_eff = wall_clr - self.body_wall_margin
        pb_wall = np.clip((FLOOR_M - wall_clr_eff) / 0.04, 0.0, 1.0)
        ps_wall = np.clip((SOFT_M - wall_clr_eff) / (SOFT_M - FLOOR_M), 0.0, 1.0)

        # 2. Frozen-JEPA dynamic occupancy & clearance across all 8 predicted future horizons (0.3..6.3 s)
        h_frames = [min(int(round(dt / FRAME_S)) - 1, frames - 1) for dt in FUT_DT_S]
        # Query center + front/rear body tips (3 pts/candidate) so rectangular-body walker contacts are crisp
        c_y, s_y = np.cos(yaw), np.sin(yaw)
        pts_h_list = []
        for fi in h_frames:
            ctr = xy[:, fi]                                                                   # (K, 2)
            fwd = ctr + 0.24 * np.stack((c_y[:, fi], s_y[:, fi]), axis=-1)
            aft = ctr - 0.24 * np.stack((c_y[:, fi], s_y[:, fi]), axis=-1)
            pts_h_list.append(np.concatenate((ctr, fwd, aft), axis=0))                        # (3K, 2)
        pts_by_h = np.stack(pts_h_list, axis=0).astype(np.float32)                            # (8, 3K, 2)
        po_h, ps_h, cl_h = self.model.dynamic_risk_at_horizons(cur_xy, cur_yaw, pts_by_h)
        # Aggregate worst over the 3 body points -> (K, 8)
        po_k = po_h.reshape(len(h_frames), 3, count).max(axis=1).T
        ps_k = ps_h.reshape(len(h_frames), 3, count).max(axis=1).T
        cl_k = cl_h.reshape(len(h_frames), 3, count).min(axis=1).T

        po_eff_k = np.clip((po_k - self.st_occ_prior) / max(1.0 - self.st_occ_prior, 1e-3), 0.0, 1.0)
        ps_eff_k = np.clip((ps_k - self.st_soft_prior) / max(1.0 - self.st_soft_prior, 1e-3), 0.0, 1.0)
        po_t = np.zeros((count, frames), dtype=np.float64)
        ps_dyn_t = np.zeros((count, frames), dtype=np.float64)
        cl_dyn_t = np.full((count, frames), 3.0, dtype=np.float64)
        for hi, fi in enumerate(h_frames):
            lo = 0 if hi == 0 else (h_frames[hi - 1] + 1)
            hi_end = frames if hi == len(h_frames) - 1 else (fi + 1)
            po_t[:, lo:hi_end] = po_eff_k[:, hi:hi + 1]
            ps_dyn_t[:, lo:hi_end] = ps_eff_k[:, hi:hi + 1]
            cl_dyn_t[:, lo:hi_end] = cl_k[:, hi:hi + 1]

        # 3. Zero-map global continuous Bayes-cost neural belief lattice (4.8 s & 6.3 s frozen JEPA latents)
        away = np.linalg.norm(xy - target[None, None], axis=-1) > self.arrive_m
        arrived = (~away).any(axis=1)
        st_sealed = np.zeros(count, dtype=np.float64)
        st_excess = np.zeros(count, dtype=np.float64)
        if self.model.reach_ro is not None:
            p_sl, exc = self.model.global_reachability(cur_xy, cur_yaw, target, xy[:, -1].astype(np.float32))
            st_sealed = np.where(arrived, 0.0, np.clip(p_sl.astype(np.float64), 0.0, 1.0))
            st_excess = np.where(arrived, 0.0, np.clip(exc.astype(np.float64), 0.0, 6.0))
        elif len(self.model.pa_frames) > 0:
            res_g = 0.14
            lo_g = np.minimum(cur_xy, target.astype(np.float32)) - 1.8
            hi_g = np.maximum(cur_xy, target.astype(np.float32)) + 1.8
            nx = int(math.ceil(float(hi_g[0] - lo_g[0]) / res_g)) + 1
            ny = int(math.ceil(float(hi_g[1] - lo_g[1]) / res_g)) + 1
            gx, gy = np.meshgrid(lo_g[0] + np.arange(nx, dtype=np.float32) * res_g,
                                 lo_g[1] + np.arange(ny, dtype=np.float32) * res_g, indexing='ij')
            pts_g = np.stack((gx, gy), axis=-1).reshape(-1, 2)
            pw_g = maximum_filter(
                self.model.belief_wall_prob(cur_xy, cur_yaw, target, pts_g).reshape(nx, ny), size=3,
            )
            c_stat = np.where(pw_g < 0.35, 1.0, -1.0)
            t_ij = (int(np.clip(round(float(target[0] - lo_g[0]) / res_g), 0, nx - 1)),
                    int(np.clip(round(float(target[1] - lo_g[1]) / res_g), 0, ny - 1)))
            c_stat[t_ij] = 1.0
            d_stat = MCP_Geometric(c_stat, fully_connected=True).find_costs([t_ij])[0] * res_g

            in_r = np.linalg.norm(pts_g - cur_xy[None], axis=-1) <= 4.5
            p_g = np.zeros((nx, ny), dtype=np.float32)
            if in_r.any():
                p48, _, _ = self.model.dynamic_risk_horizon_idx(cur_xy, cur_yaw, pts_g[in_r], h_idx=len(FUT_DT_S) - 2)
                p63, _, _ = self.model.dynamic_risk_horizon_idx(cur_xy, cur_yaw, pts_g[in_r], h_idx=len(FUT_DT_S) - 1)
                val = np.zeros(len(pts_g), dtype=np.float32)
                val[in_r] = np.maximum(p48, p63)
                p_g = maximum_filter(val.reshape(nx, ny), size=3)

            p_eff = np.clip((p_g - self.global_risk_prior) / max(1.0 - self.global_risk_prior, 1e-3), 0.0, 1.0)
            c_dyn = np.where(c_stat > 0, 1.0 + self.global_risk_lambda * p_eff, -1.0)
            c_dyn[t_ij] = 1.0
            d_dyn = MCP_Geometric(c_dyn, fully_connected=True).find_costs([t_ij])[0] * res_g

            eij = np.stack((
                np.clip(np.rint((xy[:, -1, 0] - lo_g[0]) / res_g).astype(int), 0, nx - 1),
                np.clip(np.rint((xy[:, -1, 1] - lo_g[1]) / res_g).astype(int), 0, ny - 1),
            ), axis=-1)
            ds_end = np.full(count, np.inf)
            dd_end = np.full(count, np.inf)
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    ix = np.clip(eij[:, 0] + dx, 0, nx - 1)
                    iy = np.clip(eij[:, 1] + dy, 0, ny - 1)
                    ds_end = np.minimum(ds_end, d_stat[ix, iy])
                    dd_end = np.minimum(dd_end, d_dyn[ix, iy])
            st_sealed = np.where(arrived, 0.0, (np.isfinite(ds_end) & (~np.isfinite(dd_end))).astype(np.float64))
            both_fin = np.isfinite(ds_end) & np.isfinite(dd_end)
            diff_end = np.zeros_like(dd_end)
            np.subtract(dd_end, ds_end, out=diff_end, where=both_fin)
            st_excess = np.where(arrived, 0.0, np.where(both_fin, np.clip(diff_end, 0.0, self.global_excess_cap), 0.0))

        # 4. Exact expected-risk Bellman objective
        pb_comb = 1.0 - (1.0 - pb_wall) * (1.0 - po_t)
        cum_breach = np.maximum.accumulate(pb_comb, axis=1)
        survive = 1.0 - cum_breach
        before = np.concatenate((np.ones((count, 1)), survive[:, :-1]), axis=1)
        breach_at = np.clip(before - survive, 0.0, 1.0)
        late = (2.0 - np.arange(frames) / frames)[None]
        price_t = np.where(pb_wall > 0.35, self.wall_price, self.walker_price)
        discard = (price_t * breach_at * late).sum(axis=1)

        time_c = (survive * away).sum(axis=1) * FRAME_S

        gp = np.minimum(wall_clr_eff, cl_dyn_t)
        gap_soft = np.clip((SOFT_M - gp) / (SOFT_M - FLOOR_M), 0.0, 1.0)
        soft_c = (survive * np.maximum(np.maximum(ps_wall, ps_dyn_t), gap_soft)).sum(axis=1) * FRAME_S * CLEARANCE_RATE

        v_end = self.model.belief_value(cur_xy, cur_yaw, target, xy[:, -1].astype(np.float32))
        d_end = np.linalg.norm(xy[:, -1] - target[None], axis=-1)
        terminal_m = np.where((d_end < 0.60) & (v_end < 1.20), d_end, v_end)
        clean = survive[:, -1]
        terminal = terminal_m / V_REF + clean * (st_excess / V_REF + self.sealed_price * st_sealed)

        min_gp = gp.min(axis=1)
        escape_bonus = -20.0 * np.minimum(min_gp, FLOOR_M + 0.04)
        total = time_c + soft_c + terminal + discard + escape_bonus
        return total, dict(
            time=time_c, clearance=soft_c, progress=terminal,
            sealed=((st_sealed > 0.5) | (st_excess > 6.0)) & (clean >= 0.5), breached=clean < 0.5,
            minimum_clearance=min_gp, clean=clean, terminal=terminal,
        )

    def plan(self, snapshot, target):
        target = np.asarray(target, float)
        if self.target is None or not np.array_equal(target, self.target):
            self.target = target.copy()
            self.previous = None
        t0 = time.time()
        requested, names = self.proposals(snapshot, target)
        total, comp = self.costs(snapshot, target, requested)
        best = int(np.argmin(total))
        self.previous = requested[best]
        info = dict(
            chosen=names[best], cost=float(total[best]),
            sealed=bool(comp['sealed'][best]), breached=bool(comp['breached'][best]),
            minimum_clearance=float(comp['minimum_clearance'][best]),
            plan_s=float(time.time() - t0),
        )
        return requested[best, :REPLAN_FRAMES].astype(np.float32), info

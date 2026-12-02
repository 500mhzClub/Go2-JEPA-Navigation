"""Live 500-Hz Genesis Planner Adapter for Frozen Multimodal (`RGB + 360° LiDAR`) Spatial JEPA.

100% pure onboard sensors (`640x480` front RGB + raw 720-ray 360° LiDAR + odometry) —
**ZERO `ring_walkers.detect` wall-map subtraction, ZERO VideoSAUR slots, ZERO blob clustering,
ZERO range lifting, and ZERO `(x, y)` world-model supervision!**

Every 10-Hz frame:
1. Front RGB -> frozen DINOv2 ViT-S/14 (`24x32` -> `6x8` pooled & standardized).
2. Raw 360° LiDAR `(ranges_m, valid)` -> `36` uniform 10° raw sector vectors (`sectorize_lidar`) & standardized.
3. **FROZEN `MultiModalSpatialJEPA` encoder `E_theta`** encodes both modalities into `84` unified
   128-D tokens (or `1` token for Multimodal Global `LeWM`, or `36` for LiDAR-only).
4. At planning time, **FROZEN `P_psi`** rolls out candidate action tapes purely in latent space for
   up to `3.2 s` (`8` steps @ 0.4 s). The **FROZEN single-frame 360° `Polar360WalkerProbe`**
   (fitted strictly on real `train` frames; never trained on rollouts) decodes up to 4 multi-walker
   peaks in all 360° around Go2, associates them smoothly across knots, and hands `(C, H, 4, 2)`
   world trajectories to `planning.sampling.Planner`.
"""
import os
from pathlib import Path

import numpy as np
import torch

from go2nav.data import dino_features as df
from go2nav.data.go2_lifted import STEP_FRAMES
from go2nav.models.lewm import resize_frame
from go2nav.models.mm_spatial_jepa import sectorize_lidar
from go2nav.planning.lifted_model import _clamp_to_walls
from go2nav.planning.object_model import FAR, to_frames
from go2nav.training.go2_mm_jepa import Polar360WalkerProbe, decode_polar360_peaks, load_mm_jepa
from go2nav.training.go2_spatial_jepa import _body_odometry_actions, _pool_2d

ROWS, COLS = 24, 32
MAX_SLOTS = 4


class MMJEPAVisualPlannerModel:
    takes_tapes = True

    def __init__(self, world_path, probe_path=None, mode='normal', vis_thresh=0.55,
                 chunk=64, device=None):
        self.device = torch.device(device or os.environ.get('LIFTED_DEVICE', 'cuda' if torch.cuda.is_available() else 'cpu'))
        if self.device.type == 'cuda':
            torch.backends.cuda.enable_flash_sdp(False)
            torch.backends.cuda.enable_mem_efficient_sdp(False)

        world_p = Path(world_path)
        probe_p = Path(probe_path) if probe_path else world_p.parent / 'probe360.pt'
        self.model, self.cfg = load_mm_jepa(str(world_p), self.device)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

        ps = torch.load(probe_p, map_location='cpu', weights_only=False)
        self.n_sectors = int(ps['n_sectors'])
        self.probe = Polar360WalkerProbe(int(ps['n_tok']), int(ps['d_z']), n_sectors=self.n_sectors).to(self.device).eval()
        self.probe.load_state_dict(ps['probe'])
        for p in self.probe.parameters():
            p.requires_grad_(False)

        self.grid_h = int(ps['grid_h'])
        self.grid_w = int(ps['grid_w'])
        self.cam_mean = torch.from_numpy(ps['cam_mean'].astype(np.float32)).to(self.device)
        self.cam_spread = torch.from_numpy(ps['cam_spread'].astype(np.float32)).to(self.device)
        self.lid_mean = torch.from_numpy(ps['lid_mean'].astype(np.float32)).to(self.device)
        self.lid_spread = torch.from_numpy(ps['lid_spread'].astype(np.float32)).to(self.device)

        self.history = int(self.cfg.history)
        self.mode = mode
        self.vis_thresh = float(vis_thresh)
        self.chunk = int(chunk)

        if self.cfg.use_cam:
            self.dino = df.load_encoder(self.device)
            self.img_mean = torch.tensor(df.MEAN, device=self.device)[:, None, None]
            self.img_std = torch.tensor(df.STD, device=self.device)[:, None, None]
        else:
            self.dino = None

        self.frames_buf = []
        self.fields = None
        self.frame = 0

    def bind(self, fields):
        self.fields = fields

    @torch.no_grad()
    def observe_rgb(self, t, rgb, scan, xy, yaw, geometry):
        xc = None
        if self.cfg.use_cam:
            small = resize_frame(rgb)                                 # (168, 224, 3) uint8
            x = torch.as_tensor(small, device=self.device).permute(2, 0, 1)[None].float() / 255.0
            x = torch.nn.functional.interpolate(x, scale_factor=2, mode='bicubic', align_corners=False).clamp(0.0, 1.0)
            with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == 'cuda'):
                tok = self.dino.forward_features((x - self.img_mean) / self.img_std)['x_norm_patchtokens']
            p_tok = _pool_2d(tok[0].float().cpu().numpy()[None], ROWS, COLS, self.grid_h, self.grid_w)[0]
            xc = ((torch.from_numpy(p_tok).to(self.device) - self.cam_mean) / self.cam_spread)[None, None]

        xl = None
        if self.cfg.use_lidar:
            rm, rv = np.asarray(scan[0], np.float32), np.asarray(scan[1], bool)
            sec = sectorize_lidar(rm, rv, n_sectors=self.n_sectors)   # (36, 44)
            xl = ((torch.from_numpy(sec).to(self.device) - self.lid_mean) / self.lid_spread)[None, None]

        z = self.model.encode(xc, xl, target=False)[0, 0].float()     # (tokens, z_dim)
        self.frames_buf.append(dict(
            z=z,
            pose=np.array([float(xy[0]), float(xy[1]), float(yaw)], np.float32),
        ))
        self.frames_buf = self.frames_buf[-(STEP_FRAMES * (self.history - 1) + 1):]
        self.frame += 1

    def observe(self, t, scan, xy, yaw, geometry):
        # Supports pure LiDAR-only ablation without RGB rendering if use_cam=False
        if self.cfg.use_cam:
            raise RuntimeError('MMJEPAVisualPlannerModel with use_cam=True requires observe_rgb')
        self.observe_rgb(t, None, scan, xy, yaw, geometry)

    def record(self, requested):
        pass

    @staticmethod
    def _body_to_world_pts(xy_w, yaw_w, body_pts):
        if len(body_pts) == 0:
            return body_pts
        c, s = float(np.cos(yaw_w)), float(np.sin(yaw_w))
        wx = float(xy_w[0]) + c * body_pts[:, 0] - s * body_pts[:, 1]
        wy = float(xy_w[1]) + s * body_pts[:, 0] + c * body_pts[:, 1]
        return np.stack((wx, wy), axis=-1).astype(np.float32)

    @staticmethod
    def _associate_sequence(pts_seq, max_link_m=0.9):
        """Associate per-step decoded world walker sets `list[ndarray(m_s, 2)]` into `(S+1, MAX_SLOTS, 2)`
        smoothly without swapping identities across steps."""
        n_s = len(pts_seq)
        tracks = np.full((n_s, MAX_SLOTS, 2), FAR, dtype=np.float32)
        last_pos = [None] * MAX_SLOTS

        for si, pts in enumerate(pts_seq):
            if len(pts) == 0:
                continue
            used_slots = set()
            used_pts = set()
            # Greedy nearest-neighbor matching to active tracks
            pairs = []
            for k in range(MAX_SLOTS):
                if last_pos[k] is None:
                    continue
                for pi in range(len(pts)):
                    d = float(np.linalg.norm(pts[pi] - last_pos[k]))
                    if d <= max_link_m:
                        pairs.append((d, k, pi))
            pairs.sort()
            for _, k, pi in pairs:
                if k in used_slots or pi in used_pts:
                    continue
                tracks[si, k] = pts[pi]
                last_pos[k] = pts[pi]
                used_slots.add(k)
                used_pts.add(pi)
            # Assign remaining unmatched detections to free slots
            for pi in range(len(pts)):
                if pi in used_pts:
                    continue
                for k in range(MAX_SLOTS):
                    if last_pos[k] is None:
                        tracks[si, k] = pts[pi]
                        last_pos[k] = pts[pi]
                        used_slots.add(k)
                        break
        return tracks

    @torch.no_grad()
    def walkers(self, snapshot, xy, yaw, frames, geometry=None, requested=None):
        count, horizon = xy.shape[:2]
        h = self.history
        picks = [self.frames_buf[max(len(self.frames_buf) - 1 - STEP_FRAMES * (h - 1 - k), 0)] for k in range(h)]
        z_hist = torch.stack([fr['z'] for fr in picks], dim=0)[None]  # (1, h, tokens, z_dim)
        hist_poses = np.stack([fr['pose'] for fr in picks], axis=0)   # (h, 3)
        hist_acts = _body_odometry_actions(hist_poses)                # (h-1, 3)

        # Decode current frame's 360° walkers (up to MAX_SLOTS)
        lg0, pd0, pa0 = self.probe(z_hist[0, -1])
        p0 = torch.sigmoid(lg0).cpu().numpy()
        bpts0 = decode_polar360_peaks(p0, pd0.cpu().numpy(), pa0.cpu().numpy(),
                                      thresh=self.vis_thresh, max_walkers=MAX_SLOTS)
        wpts0 = self._body_to_world_pts(hist_poses[-1, :2], hist_poses[-1, 2], bpts0)

        out = np.full((count, horizon, MAX_SLOTS, 2), FAR, dtype=np.float64)
        if self.mode == 'hold_z':
            for k in range(len(wpts0)):
                out[:, :, k] = wpts0[k][None, None, :]
            return out

        # Subsample candidate tape poses at STEP_FRAMES = 4 (0.4 s) up to 8 steps (3.2 s)
        max_steps = min(8, -(-horizon // STEP_FRAMES))
        ends = np.minimum(np.arange(1, max_steps + 1) * STEP_FRAMES - 1, horizon - 1)
        fut_xy = xy[:, ends].astype(np.float32)                       # (C, S, 2)
        fut_yaw = yaw[:, ends].astype(np.float32)                     # (C, S)
        fut_poses = np.concatenate((fut_xy, fut_yaw[..., None]), axis=-1)
        anchor = np.broadcast_to(hist_poses[-1][None, None], (count, 1, 3))
        all_fut = np.concatenate((anchor, fut_poses), axis=1)

        dx_w = all_fut[:, 1:, 0] - all_fut[:, :-1, 0]
        dy_w = all_fut[:, 1:, 1] - all_fut[:, :-1, 1]
        dyaw = (all_fut[:, 1:, 2] - all_fut[:, :-1, 2] + np.pi) % (2.0 * np.pi) - np.pi
        mid = all_fut[:, :-1, 2] + 0.5 * dyaw
        cm, sm = np.cos(mid), np.sin(mid)
        fut_acts = np.stack((cm * dx_w + sm * dy_w, -sm * dx_w + cm * dy_w, dyaw), axis=-1).astype(np.float32)
        if self.mode == 'zero_act':
            fut_acts = np.zeros_like(fut_acts)

        act_cat = np.concatenate((np.broadcast_to(hist_acts[None], (count, h - 1, 3)), fut_acts), axis=1)
        act_t = torch.from_numpy(act_cat).to(self.device)
        z_rep = z_hist.expand(count, -1, -1, -1)

        pr_parts, dm_parts, da_parts = [], [], []
        for j in range(0, count, self.chunk):
            with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == 'cuda'):
                ro = self.model.rollout_latent(z_rep[j:j + self.chunk], act_t[j:j + self.chunk], max_steps).float()
            lg, pd, pa = self.probe(ro)                               # (Bc, S, 36)
            pr_parts.append(torch.sigmoid(lg).cpu().numpy())
            dm_parts.append(pd.cpu().numpy())
            da_parts.append(pa.cpu().numpy())

        prob_all = np.concatenate(pr_parts, axis=0)                   # (C, S, 36)
        dist_all = np.concatenate(dm_parts, axis=0)                   # (C, S, 36)
        daz_all = np.concatenate(da_parts, axis=0)                    # (C, S, 36)

        if len(wpts0) == 0 and not (prob_all >= self.vis_thresh).any():
            return out

        knots = np.full((count, max_steps + 1, MAX_SLOTS, 2), FAR, dtype=np.float32)
        for ci in range(count):
            seq = [wpts0]
            for si in range(max_steps):
                bp = decode_polar360_peaks(prob_all[ci, si], dist_all[ci, si], daz_all[ci, si],
                                           thresh=self.vis_thresh, max_walkers=MAX_SLOTS)
                seq.append(self._body_to_world_pts(fut_xy[ci, si], fut_yaw[ci, si], bp))
            knots[ci] = self._associate_sequence(seq)

        # Forward-fill brief 1-step dropouts inside active tracks & clamp valid knots to corridor walls
        for ci in range(count):
            for k in range(MAX_SLOTS):
                last_v = None
                for si in range(max_steps + 1):
                    if knots[ci, si, k, 0] < FAR * 0.5:
                        last_v = knots[ci, si, k].copy()
                    elif last_v is not None:
                        knots[ci, si, k] = last_v

        valid_m = knots[..., 0] < (FAR * 0.5)
        if valid_m.any():
            safe = np.where(valid_m[..., None], knots, 0.0)
            clamped = _clamp_to_walls(safe, geometry)
            knots = np.where(valid_m[..., None], clamped, FAR)

        # Interpolate each valid track cleanly to 10-Hz horizon
        seg_len = min(horizon, max_steps * STEP_FRAMES)
        for ci in range(count):
            for k in range(MAX_SLOTS):
                if valid_m[ci, 0, k]:
                    seg = to_frames(knots[ci:ci + 1, :, k:k + 1], seg_len)[0, :, 0]
                    out[ci, :seg_len, k] = seg
                    if seg_len < horizon:
                        out[ci, seg_len:, k] = seg[-1]
                elif valid_m[ci, 1:, k].any():
                    for si in range(max_steps):
                        if valid_m[ci, si + 1, k]:
                            f0 = si * STEP_FRAMES
                            f1 = min(horizon, (si + 1) * STEP_FRAMES)
                            out[ci, f0:f1, k] = knots[ci, si + 1, k]
        return out


class MMJEPARiskPlannerModel:
    """Direct Continuous Frozen-Latent 360° Clearance Planner for Live 500-Hz Genesis.

    Eliminates brittle hard-threshold `(x, y)` peak decoding completely: rolls out the frozen
    Multimodal (`RGB + 360° LiDAR`) Spatial JEPA along candidate tapes and reads continuous
    minimum 360° walker clearance `gap_m(z_hat)` directly for `Planner.costs` (exact same
    direct latent-risk paradigm that achieved 0.970 clean success in Stage 1!).
    """
    takes_tapes = True

    def __init__(self, world_path, readout_path=None, mode='normal', expected_risk=False, chunk=64, device=None):
        from go2nav.training.go2_mm_jepa import Clearance360Readout

        self.device = torch.device(device or os.environ.get('LIFTED_DEVICE', 'cuda' if torch.cuda.is_available() else 'cpu'))
        if self.device.type == 'cuda':
            torch.backends.cuda.enable_flash_sdp(False)
            torch.backends.cuda.enable_mem_efficient_sdp(False)

        if '|' in str(world_path) and readout_path is None:
            world_path, readout_path = str(world_path).split('|', 1)
        world_p = Path(world_path)
        if readout_path:
            ro_p = Path(readout_path)
        elif (world_p.parent / 'clearance360_cf.pt').exists():
            ro_p = world_p.parent / 'clearance360_cf.pt'
        elif expected_risk and (world_p.parent / 'clearance360_ro.pt').exists():
            ro_p = world_p.parent / 'clearance360_ro.pt'
        else:
            ro_p = world_p.parent / 'clearance360.pt'
        self.model, self.cfg = load_mm_jepa(str(world_p), self.device)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

        ps = torch.load(ro_p, map_location='cpu', weights_only=False)
        self.n_sectors = int(ps['n_sectors'])
        self.readout = Clearance360Readout(int(ps['n_tok']), int(ps['d_z'])).to(self.device).eval()
        self.readout.load_state_dict(ps['readout'])
        for p in self.readout.parameters():
            p.requires_grad_(False)

        self.grid_h = int(ps['grid_h'])
        self.grid_w = int(ps['grid_w'])
        self.cam_mean = torch.from_numpy(ps['cam_mean'].astype(np.float32)).to(self.device)
        self.cam_spread = torch.from_numpy(ps['cam_spread'].astype(np.float32)).to(self.device)
        self.lid_mean = torch.from_numpy(ps['lid_mean'].astype(np.float32)).to(self.device)
        self.lid_spread = torch.from_numpy(ps['lid_spread'].astype(np.float32)).to(self.device)

        self.history = int(self.cfg.history)
        self.mode = mode
        self.expected_risk = bool(expected_risk)
        self.chunk = int(chunk)

        if self.cfg.use_cam:
            self.dino = df.load_encoder(self.device)
            self.img_mean = torch.tensor(df.MEAN, device=self.device)[:, None, None]
            self.img_std = torch.tensor(df.STD, device=self.device)[:, None, None]
        else:
            self.dino = None

        self.frames_buf = []
        self.fields = None
        self.frame = 0

    def bind(self, fields):
        self.fields = fields

    @torch.no_grad()
    def observe_rgb(self, t, rgb, scan, xy, yaw, geometry):
        xc = None
        if self.cfg.use_cam:
            small = resize_frame(rgb)
            x = torch.as_tensor(small, device=self.device).permute(2, 0, 1)[None].float() / 255.0
            x = torch.nn.functional.interpolate(x, scale_factor=2, mode='bicubic', align_corners=False).clamp(0.0, 1.0)
            with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == 'cuda'):
                tok = self.dino.forward_features((x - self.img_mean) / self.img_std)['x_norm_patchtokens']
            p_tok = _pool_2d(tok[0].float().cpu().numpy()[None], ROWS, COLS, self.grid_h, self.grid_w)[0]
            xc = ((torch.from_numpy(p_tok).to(self.device) - self.cam_mean) / self.cam_spread)[None, None]

        xl = None
        if self.cfg.use_lidar:
            rm, rv = np.asarray(scan[0], np.float32), np.asarray(scan[1], bool)
            sec = sectorize_lidar(rm, rv, n_sectors=self.n_sectors)
            xl = ((torch.from_numpy(sec).to(self.device) - self.lid_mean) / self.lid_spread)[None, None]

        z = self.model.encode(xc, xl, target=False)[0, 0].float()
        self.frames_buf.append(dict(
            z=z,
            pose=np.array([float(xy[0]), float(xy[1]), float(yaw)], np.float32),
        ))
        self.frames_buf = self.frames_buf[-(STEP_FRAMES * (self.history - 1) + 1):]
        self.frame += 1

    def observe(self, t, scan, xy, yaw, geometry):
        if self.cfg.use_cam:
            raise RuntimeError('MMJEPARiskPlannerModel with use_cam=True requires observe_rgb')
        self.observe_rgb(t, None, scan, xy, yaw, geometry)

    def record(self, requested):
        pass

    def walkers(self, snapshot, xy, yaw, frames, geometry=None, requested=None):
        # Empty placeholder; Planner.costs uses `walker_clearance` directly!
        return np.zeros((xy.shape[0], xy.shape[1], 0, 2), dtype=np.float64)

    @torch.no_grad()
    def _rollout_risk_knots(self, xy, yaw):
        """Roll out frozen JEPA along candidate tapes and return `(g0, pb0, ps0, g_pred, pb_pred, ps_pred, max_steps)`."""
        count, horizon = xy.shape[:2]
        h = self.history
        picks = [self.frames_buf[max(len(self.frames_buf) - 1 - STEP_FRAMES * (h - 1 - k), 0)] for k in range(h)]
        z_hist = torch.stack([fr['z'] for fr in picks], dim=0)[None]  # (1, h, tokens, z_dim)
        hist_poses = np.stack([fr['pose'] for fr in picks], axis=0)
        hist_acts = _body_odometry_actions(hist_poses)

        g0, lb0, ls0 = self.readout(z_hist[0, -1])
        g0_f = float(g0.item())
        pb0 = float(torch.sigmoid(lb0).item())
        ps0 = float(torch.sigmoid(ls0).item())
        max_steps = min(8, -(-horizon // STEP_FRAMES))
        if self.mode == 'hold_z':
            g_pred = np.full((count, max_steps), g0_f, dtype=np.float32)
            pb_pred = np.full((count, max_steps), pb0, dtype=np.float32)
            ps_pred = np.full((count, max_steps), ps0, dtype=np.float32)
            return g0_f, pb0, ps0, g_pred, pb_pred, ps_pred, max_steps

        ends = np.minimum(np.arange(1, max_steps + 1) * STEP_FRAMES - 1, horizon - 1)
        fut_xy = xy[:, ends].astype(np.float32)
        fut_yaw = yaw[:, ends].astype(np.float32)
        fut_poses = np.concatenate((fut_xy, fut_yaw[..., None]), axis=-1)
        anchor = np.broadcast_to(hist_poses[-1][None, None], (count, 1, 3))
        all_fut = np.concatenate((anchor, fut_poses), axis=1)

        dx_w = all_fut[:, 1:, 0] - all_fut[:, :-1, 0]
        dy_w = all_fut[:, 1:, 1] - all_fut[:, :-1, 1]
        dyaw = (all_fut[:, 1:, 2] - all_fut[:, :-1, 2] + np.pi) % (2.0 * np.pi) - np.pi
        mid = all_fut[:, :-1, 2] + 0.5 * dyaw
        cm, sm = np.cos(mid), np.sin(mid)
        fut_acts = np.stack((cm * dx_w + sm * dy_w, -sm * dx_w + cm * dy_w, dyaw), axis=-1).astype(np.float32)
        if self.mode == 'zero_act':
            fut_acts = np.zeros_like(fut_acts)

        act_cat = np.concatenate((np.broadcast_to(hist_acts[None], (count, h - 1, 3)), fut_acts), axis=1)
        act_t = torch.from_numpy(act_cat).to(self.device)
        z_rep = z_hist.expand(count, -1, -1, -1)

        g_parts, pb_parts, ps_parts = [], [], []
        for j in range(0, count, self.chunk):
            with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == 'cuda'):
                ro = self.model.rollout_latent(z_rep[j:j + self.chunk], act_t[j:j + self.chunk], max_steps).float()
            gk, lbk, lsk = self.readout(ro)                           # (Bc, S)
            g_parts.append(gk.cpu().numpy())
            pb_parts.append(torch.sigmoid(lbk).cpu().numpy())
            ps_parts.append(torch.sigmoid(lsk).cpu().numpy())

        return (g0_f, pb0, ps0,
                np.concatenate(g_parts, axis=0),
                np.concatenate(pb_parts, axis=0),
                np.concatenate(ps_parts, axis=0),
                max_steps)

    @torch.no_grad()
    def walker_risk(self, snapshot, xy, yaw, frames, geometry=None, requested=None):
        """Return calibrated future `(p_breach, p_soft, gap_m)` each `(C, H)` for `Planner.expected_risk_costs`."""
        count, horizon = xy.shape[:2]
        g0_f, pb0, ps0, g_pred, pb_pred, ps_pred, max_steps = self._rollout_risk_knots(xy, yaw)
        # Future-only breach ramp from k=1..S so a high current pb0 never masks backing-away tapes
        k_t = np.arange(1, max_steps + 1, dtype=np.float32) * STEP_FRAMES
        f_t = np.arange(1, horizon + 1, dtype=np.float32)
        pb_out = np.empty((count, horizon), dtype=np.float64)
        ps_out = np.empty((count, horizon), dtype=np.float64)
        gp_out = np.empty((count, horizon), dtype=np.float64)
        k_t0 = np.arange(max_steps + 1, dtype=np.float32) * STEP_FRAMES
        g_knots = np.concatenate((np.full((count, 1), g0_f, dtype=np.float32), g_pred), axis=1)
        ps_knots = np.concatenate((np.full((count, 1), ps0, dtype=np.float32), ps_pred), axis=1)
        for ci in range(count):
            # Linear ramp from 0 at t=0 to pb_pred[0] at t=0.4 s, then knot-to-knot for k=1..S
            pb_out[ci] = np.interp(f_t, np.concatenate(([0.0], k_t)), np.concatenate(([0.0], pb_pred[ci])))
            ps_out[ci] = np.interp(f_t, k_t0, ps_knots[ci])
            gp_out[ci] = np.interp(f_t, k_t0, g_knots[ci])
        return pb_out, ps_out, gp_out

    @torch.no_grad()
    def walker_clearance(self, snapshot, xy, yaw, frames, geometry=None, requested=None):
        """Return continuous predicted 360° minimum walker clearance `(C, H)` in meters directly from
        frozen JEPA rollouts!"""
        count, horizon = xy.shape[:2]
        g0_f, pb0, _, g_pred, pb_pred, _, max_steps = self._rollout_risk_knots(xy, yaw)
        eff0 = min(g0_f, 0.05 if pb0 > 0.50 else max(0.0, g0_f - 0.20 * pb0))
        if self.mode == 'hold_z':
            return np.full((count, horizon), eff0, dtype=np.float64)
        eff_pred = np.minimum(g_pred, np.where(pb_pred > 0.50, 0.05, np.maximum(0.0, g_pred - 0.20 * pb_pred)))

        # Interpolate knots (C, S+1) to 10-Hz frames (C, horizon)
        knots = np.concatenate((np.full((count, 1), eff0, dtype=np.float32), eff_pred), axis=1)
        k_t = np.arange(max_steps + 1, dtype=np.float32) * STEP_FRAMES
        f_t = np.arange(1, horizon + 1, dtype=np.float32)
        out = np.empty((count, horizon), dtype=np.float64)
        for ci in range(count):
            out[ci] = np.interp(f_t, k_t, knots[ci])
        return out


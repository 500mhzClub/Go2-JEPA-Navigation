"""Live 500-Hz Genesis Visual Planner Adapter for Frozen Pure-Latent Go2 `SpatialJEPA`.

Zero VideoSAUR slots, zero 2-D range-sensor walker lifting, and zero `(x, y)` world-model
supervision!

Every 10-Hz frame:
1. Live Genesis primary camera RGB (640x480 -> 168x224 -> 336x448) -> frozen DINOv2 ViT-S/14
   (`24 x 32` tokens) -> `6 x 8` average-pooled & standardized -> **FROZEN JEPA encoder `E_theta`**.
2. At planning time, rolls out candidate action tapes purely in frozen JEPA latent space
   `z_hat_{t+1..t+S} = P_psi(z_hist, a_tape)` using body-frame odometry displacements `(dx, dy, dyaw)`
   at `STEP_FRAMES = 4` (0.4 s/step).
3. Reads predicted nearest visible walker body-frame position `(bx, by)` from the **FROZEN single-frame
   `Go2FrozenProbe`** (fitted strictly on real `train` frames; never trained on rollouts) and rotates
   into world coordinates along each candidate tape for `planning.sampling.Planner`.

Supports:
- `ring_fallback=False` (default): **100% pure front-camera RGB walker avoidance** (zero range sensor
  for walkers at all!).
- `ring_fallback=True`: optional 360-deg ring tracker fallback strictly for behind-the-robot walkers
  outside the 78-deg front camera FOV (apples-to-apples with `lifted_visual.py`).
- `mode='normal' | 'zero_act' | 'hold_z'`: identical-weight causal controls!
"""
import math
import os
from pathlib import Path

import numpy as np
import torch

from go2nav.data import dino_features as df
from go2nav.data.go2_lifted import STEP_FRAMES
from go2nav.models.lewm import resize_frame
from go2nav.perception import ring_walkers
from go2nav.planning.lifted_model import _clamp_to_walls
from go2nav.planning.object_model import FAR, to_frames
from go2nav.training.go2_spatial_jepa import Go2FrozenProbe, _body_odometry_actions, _pool_2d
from go2nav.training.spatial_jepa import load_spatial_jepa

ROWS, COLS = 24, 32


class SpatialJEPAVisualPlannerModel:
    takes_tapes = True

    def __init__(self, world_path, probe_path=None, mode='normal', ring_fallback=False,
                 vis_thresh=0.5, chunk=64, device=None):
        self.device = torch.device(device or os.environ.get('LIFTED_DEVICE', 'cuda' if torch.cuda.is_available() else 'cpu'))
        if self.device.type == 'cuda':
            torch.backends.cuda.enable_flash_sdp(False)
            torch.backends.cuda.enable_mem_efficient_sdp(False)

        world_p = Path(world_path)
        probe_p = Path(probe_path) if probe_path else world_p.parent / 'probe.pt'
        self.model, self.cfg = load_spatial_jepa(str(world_p), self.device)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

        ps = torch.load(probe_p, map_location='cpu', weights_only=False)
        self.probe = Go2FrozenProbe(int(ps['n_tok']), int(ps['d_z'])).to(self.device).eval()
        self.probe.load_state_dict(ps['probe'])
        for p in self.probe.parameters():
            p.requires_grad_(False)

        self.grid_h = int(ps['grid_h'])
        self.grid_w = int(ps['grid_w'])
        self.feat_mean = torch.from_numpy(ps['mean'].astype(np.float32)).to(self.device)
        self.feat_spread = torch.from_numpy(ps['spread'].astype(np.float32)).to(self.device)
        self.history = int(self.cfg.history)
        self.mode = mode
        self.ring_fallback = bool(ring_fallback)
        self.vis_thresh = float(vis_thresh)
        self.chunk = int(chunk)

        self.dino = df.load_encoder(self.device)
        self.img_mean = torch.tensor(df.MEAN, device=self.device)[:, None, None]
        self.img_std = torch.tensor(df.STD, device=self.device)[:, None, None]

        self.tracker = ring_walkers.Tracker() if self.ring_fallback else None
        self.ring_slots = ring_walkers.Slots(4) if self.ring_fallback else None
        self.cam_frames = []
        self.ring_frames = []
        self.fields = None
        self.frame = 0

    def bind(self, fields):
        self.fields = fields

    @torch.no_grad()
    def observe_rgb(self, t, rgb, scan, xy, yaw, geometry):
        if self.ring_fallback:
            found = ring_walkers.detect(*scan, xy, yaw, self.fields.wall_clearance)
            self.tracker.update(t, found, ring_walkers.mount_of(xy, yaw), geometry)
            r_pos, r_seen, r_ids, _, r_vel = self.ring_slots.update(self.tracker, self.frame)
            self.ring_frames.append(dict(
                xy=r_pos.astype(np.float32), seen=r_seen.copy(), id=r_ids.astype(np.int32),
                velocity=r_vel.astype(np.float32),
                pose=np.array([float(xy[0]), float(xy[1]), float(yaw)], np.float32),
            ))
            self.ring_frames = self.ring_frames[-(STEP_FRAMES * (self.history - 1) + 1):]

        small = resize_frame(rgb)                                     # (168, 224, 3) uint8
        x = torch.as_tensor(small, device=self.device).permute(2, 0, 1)[None].float() / 255.0
        x = torch.nn.functional.interpolate(x, scale_factor=2, mode='bicubic', align_corners=False).clamp(0.0, 1.0)
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == 'cuda'):
            tok = self.dino.forward_features((x - self.img_mean) / self.img_std)['x_norm_patchtokens']
        p_tok = _pool_2d(tok[0].float().cpu().numpy()[None], ROWS, COLS, self.grid_h, self.grid_w)[0]
        x_std = (torch.from_numpy(p_tok).to(self.device) - self.feat_mean) / self.feat_spread
        z = self.model.encode(x_std[None, None], target=False)[0, 0].float()  # (tokens, z_dim)

        self.cam_frames.append(dict(
            z=z,
            pose=np.array([float(xy[0]), float(xy[1]), float(yaw)], np.float32),
        ))
        self.cam_frames = self.cam_frames[-(STEP_FRAMES * (self.history - 1) + 1):]
        self.frame += 1

    def observe(self, t, scan, xy, yaw, geometry):
        raise RuntimeError('SpatialJEPAVisualPlannerModel requires live RGB frames via observe_rgb')

    def record(self, requested):
        pass

    @staticmethod
    def _body_to_world_batch(xy_w, yaw_w, body_xy):
        c, s = np.cos(yaw_w), np.sin(yaw_w)
        wx = xy_w[..., 0] + c * body_xy[..., 0] - s * body_xy[..., 1]
        wy = xy_w[..., 1] + s * body_xy[..., 0] + c * body_xy[..., 1]
        return np.stack((wx, wy), axis=-1)

    @torch.no_grad()
    def walkers(self, snapshot, xy, yaw, frames, geometry=None, requested=None):
        count, horizon = xy.shape[:2]
        h = self.history
        picks = [self.cam_frames[max(len(self.cam_frames) - 1 - STEP_FRAMES * (h - 1 - k), 0)] for k in range(h)]
        z_hist = torch.stack([fr['z'] for fr in picks], dim=0)[None]  # (1, h, tokens, z_dim)
        hist_poses = np.stack([fr['pose'] for fr in picks], axis=0)   # (h, 3)
        hist_acts = _body_odometry_actions(hist_poses)                # (h-1, 3)

        # Evaluate current real frame via frozen probe to check if a walker is visible now
        lv0, bxy0, _, _ = self.probe(z_hist[0, -1])
        vis0 = float(torch.sigmoid(lv0).item())
        bxy0_np = bxy0.cpu().numpy().astype(np.float64)
        w0 = self._body_to_world_batch(hist_poses[-1, :2], hist_poses[-1, 2], bxy0_np)

        # Build output slot tensor (slot 0 = pure-RGB JEPA walker forecast; slots 1..4 = optional ring fallback)
        n_slots = 5 if self.ring_fallback else 1
        out = np.full((count, horizon, n_slots, 2), FAR, dtype=np.float64)

        if self.ring_fallback and self.ring_frames:
            from go2nav.planning.sampling import carried
            r_now = self.ring_frames[-1]
            present_r = (r_now['id'] >= 0) & np.isfinite(r_now['xy']).all(-1)
            if present_r.any():
                at_idx = np.flatnonzero(present_r)
                cv = carried(r_now['xy'][at_idx].astype(float), r_now['velocity'][at_idx].astype(float),
                             count, horizon, geometry)
                for j_i, rk in enumerate(at_idx):
                    # Keep ring slots only for walkers NOT already covered by the front-camera JEPA
                    if vis0 >= self.vis_thresh and np.linalg.norm(r_now['xy'][rk] - w0) <= 0.65:
                        continue
                    out[:, :, 1 + int(rk)] = cv[:, :, j_i]

        # Subsample candidate tape poses at STEP_FRAMES = 4 (0.4 s) up to 8 JEPA steps (3.2 s)
        max_steps = min(8, -(-horizon // STEP_FRAMES))
        ends = np.minimum(np.arange(1, max_steps + 1) * STEP_FRAMES - 1, horizon - 1)
        fut_xy = xy[:, ends].astype(np.float32)                       # (C, S, 2)
        fut_yaw = yaw[:, ends].astype(np.float32)                     # (C, S)
        fut_poses = np.concatenate((fut_xy, fut_yaw[..., None]), axis=-1)
        anchor = np.broadcast_to(hist_poses[-1][None, None], (count, 1, 3))
        all_fut = np.concatenate((anchor, fut_poses), axis=1)         # (C, S+1, 3)

        # Vectorized body-frame odometry actions along all candidate tapes (C, S, 3)
        dx_w = all_fut[:, 1:, 0] - all_fut[:, :-1, 0]
        dy_w = all_fut[:, 1:, 1] - all_fut[:, :-1, 1]
        dyaw = (all_fut[:, 1:, 2] - all_fut[:, :-1, 2] + np.pi) % (2.0 * np.pi) - np.pi
        mid = all_fut[:, :-1, 2] + 0.5 * dyaw
        cm, sm = np.cos(mid), np.sin(mid)
        fut_acts = np.stack((cm * dx_w + sm * dy_w, -sm * dx_w + cm * dy_w, dyaw), axis=-1).astype(np.float32)
        if self.mode == 'zero_act':
            fut_acts = np.zeros_like(fut_acts)

        # Roll out frozen SpatialJEPA strictly in latent space
        if self.mode == 'hold_z':
            # No predictor rollout: hold current frame's frozen probe reading
            if vis0 >= self.vis_thresh:
                out[:, :, 0] = w0[None, None, :]
            return out

        act_cat = np.concatenate((np.broadcast_to(hist_acts[None], (count, h - 1, 3)), fut_acts), axis=1)
        act_t = torch.from_numpy(act_cat).to(self.device)
        z_rep = z_hist.expand(count, -1, -1, -1)

        vis_parts, bxy_parts = [], []
        for j in range(0, count, self.chunk):
            with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == 'cuda'):
                ro = self.model.rollout_latent(z_rep[j:j + self.chunk], act_t[j:j + self.chunk], max_steps).float()
            lv, bxy, _, _ = self.probe(ro)                            # (Bc, S), (Bc, S, 2)
            vis_parts.append(torch.sigmoid(lv).cpu().numpy())
            bxy_parts.append(bxy.cpu().numpy())

        vis_prob = np.concatenate(vis_parts, axis=0)                  # (C, S)
        bxy_pred = np.concatenate(bxy_parts, axis=0)                  # (C, S, 2)
        w_pred = self._body_to_world_batch(fut_xy, fut_yaw, bxy_pred) # (C, S, 2)

        # Build knot trajectory (C, S+1, 1, 2); mask out steps where probe sees no walker
        knots = np.full((count, max_steps + 1, 1, 2), FAR, dtype=np.float32)
        any_vis = (vis0 >= self.vis_thresh) or bool((vis_prob >= self.vis_thresh).any())
        if not any_vis:
            return out

        # For each tape, populate knots where visible (hold last visible world position for brief FOV exits)
        for ci in range(count):
            last_w = w0 if vis0 >= self.vis_thresh else None
            if last_w is not None:
                knots[ci, 0, 0] = last_w
            for si in range(max_steps):
                if vis_prob[ci, si] >= self.vis_thresh:
                    last_w = w_pred[ci, si]
                    knots[ci, si + 1, 0] = last_w
                elif last_w is not None:
                    knots[ci, si + 1, 0] = last_w

        # Clamp valid knots inside maze walls & interpolate to 10-Hz horizon
        valid_mask = knots[..., 0] < (FAR * 0.5)
        if valid_mask.any():
            safe_knots = np.where(valid_mask[..., None], knots, 0.0)
            clamped = _clamp_to_walls(safe_knots, geometry)
            knots = np.where(valid_mask[..., None], clamped, FAR)

        # Interpolate valid segments cleanly (avoid interpolating between FAR and real coords)
        frames_pred = np.full((count, horizon, 2), FAR, dtype=np.float64)
        for ci in range(count):
            if valid_mask[ci, 0, 0]:
                # Smoothly interpolate up to max_steps * STEP_FRAMES
                seg = to_frames(knots[ci:ci + 1], min(horizon, max_steps * STEP_FRAMES))[0, :, 0]
                frames_pred[ci, :len(seg)] = seg
                if len(seg) < horizon:
                    frames_pred[ci, len(seg):] = seg[-1]
            else:
                # Walker appears mid-rollout: place at knot step onwards
                for si in range(max_steps):
                    if valid_mask[ci, si + 1, 0]:
                        f0 = si * STEP_FRAMES
                        f1 = min(horizon, (si + 1) * STEP_FRAMES)
                        frames_pred[ci, f0:f1] = knots[ci, si + 1, 0]
        out[:, :, 0] = frames_pred
        return out

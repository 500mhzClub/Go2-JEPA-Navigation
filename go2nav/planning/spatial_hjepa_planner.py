"""Pure-Latent 2-Level (`0.4 / 1.6 s`) and 3-Level (`0.4 / 1.6 / 6.4 s`) Spatial H-JEPA Planner Model.

Integrates directly into `Planner.expected_risk_costs` using strictly onboard 360° LiDAR + odometry:
- Level 1 (`0.4 s`, 8 steps -> `3.2 s`): fine-grained collision avoidance `(p_breach, p_soft, gap_m)`
- Level 2 (`1.6 s`, 4 steps -> `6.4 s`): full `6.4 s` rollout clearance + goal-directed `p_sealed(6.4 s)`
- Level 3 (`6.4 s`, 1–2 steps -> `6.4 / 12.8 s`, optional): single-step `6.4 s` or 2-step `12.8 s`
  terminal corridor blockage `(p_sealed, excess_m)` and long-horizon clearance.

**Zero `(x, y)` walker coordinates, zero slots, zero wall-map subtraction!**
"""
import os
from pathlib import Path

import numpy as np
import torch

from go2nav.models.mm_spatial_jepa import sectorize_lidar
from go2nav.training.go2_mm_jepa import Clearance360Readout
from go2nav.training.go2_spatial_hjepa import (
    TerminalSealedReadout,
    load_spatial_hjepa,
    static_corridor_goal_dir,
)
from go2nav.training.go2_spatial_jepa import STEP_FRAMES


def _body_odom_batch(poses: np.ndarray) -> np.ndarray:
    dx = poses[..., 1:, 0] - poses[..., :-1, 0]
    dy = poses[..., 1:, 1] - poses[..., :-1, 1]
    dyaw = (poses[..., 1:, 2] - poses[..., :-1, 2] + np.pi) % (2.0 * np.pi) - np.pi
    mid = poses[..., :-1, 2] + 0.5 * dyaw
    cm, sm = np.cos(mid), np.sin(mid)
    return np.stack((cm * dx + sm * dy, -sm * dx + cm * dy, dyaw), axis=-1).astype(np.float32)


class SpatialHJEPAPlannerModel:
    """Receding-horizon pure-latent Spatial H-JEPA planner model (`hjepa:`, `hjepa_zeroact:`, `hjepa_l3:`)."""
    takes_tapes = True
    expected_risk = True
    uses_target = True

    def __init__(self, world_path: str, readouts_path: str = None, mode: str = 'normal',
                 use_l3_terminal: bool = True, chunk: int = 64, device: str = None):
        self.device = torch.device(device or os.environ.get('LIFTED_DEVICE', 'cuda' if torch.cuda.is_available() else 'cpu'))
        if self.device.type == 'cuda':
            torch.backends.cuda.enable_flash_sdp(False)
            torch.backends.cuda.enable_mem_efficient_sdp(False)

        if '|' in str(world_path) and readouts_path is None:
            world_path, readouts_path = str(world_path).split('|', 1)
        world_p = Path(world_path)
        ro_p = Path(readouts_path) if readouts_path else world_p.parent / 'readouts.pt'

        self.model, self.cfg = load_spatial_hjepa(str(world_p), self.device)
        for p in self.model.parameters():
            p.requires_grad_(False)

        rs = torch.load(ro_p, map_location='cpu', weights_only=False)
        n_tok, d_z = int(rs['n_tok']), int(rs['d_z'])
        self.n_sectors = int(rs['n_sectors'])
        self.lid_mean = torch.from_numpy(rs['lid_mean'].astype(np.float32)).to(self.device)
        self.lid_spread = torch.from_numpy(rs['lid_spread'].astype(np.float32)).to(self.device)

        self.l1_clear = Clearance360Readout(n_tok, d_z).to(self.device).eval()
        self.l1_clear.load_state_dict(rs['l1_clear'])
        self.l2_clear = Clearance360Readout(n_tok, d_z).to(self.device).eval()
        self.l2_clear.load_state_dict(rs['l2_clear'])
        self.l2_sealed = TerminalSealedReadout(n_tok, d_z).to(self.device).eval()
        self.l2_sealed.load_state_dict(rs['l2_sealed'])

        self.l3_clear = self.l3_sealed = None
        if self.cfg.use_l3 and rs.get('l3_clear') is not None:
            self.l3_clear = Clearance360Readout(n_tok, d_z).to(self.device).eval()
            self.l3_clear.load_state_dict(rs['l3_clear'])
            self.l3_sealed = TerminalSealedReadout(n_tok, d_z).to(self.device).eval()
            self.l3_sealed.load_state_dict(rs['l3_sealed'])

        for net in (self.l1_clear, self.l2_clear, self.l2_sealed, self.l3_clear, self.l3_sealed):
            if net is not None:
                for p in net.parameters():
                    p.requires_grad_(False)

        self.mode = mode
        self.use_l3_terminal = bool(use_l3_terminal and self.l3_sealed is not None)
        self.chunk = int(chunk)
        self.buf_len = 16 * STEP_FRAMES + 1                            # 65 frames (-6.4 s .. 0.0 s)
        self.frames_buf = []
        self.fields = None

    def bind(self, fields):
        self.fields = fields

    @torch.no_grad()
    def observe(self, t, scan, xy, yaw, geometry):
        rm, rv = np.asarray(scan[0], np.float32), np.asarray(scan[1], bool)
        sec = sectorize_lidar(rm, rv, n_sectors=self.n_sectors)
        xl = ((torch.from_numpy(sec).to(self.device) - self.lid_mean) / self.lid_spread)[None, None]
        z1 = self.model.encode_l1(xl, target=False)[0, 0].float()
        z2 = self.model.l2.encode(z1[None, None], target=False)[0, 0].float()
        z3 = self.model.l3.encode(z2[None, None], target=False)[0, 0].float() if self.model.l3 is not None else None
        self.frames_buf.append(dict(
            z1=z1, z2=z2, z3=z3,
            pose=np.array([float(xy[0]), float(xy[1]), float(yaw)], np.float32),
        ))
        if len(self.frames_buf) > self.buf_len:
            self.frames_buf = self.frames_buf[-self.buf_len:]

    def record(self, requested):
        pass

    def walkers(self, snapshot, xy, yaw, frames, geometry=None, requested=None):
        return np.zeros((xy.shape[0], xy.shape[1], 0, 2), dtype=np.float64)

    def _hist_frame(self, l1_back: int):
        idx = max(len(self.frames_buf) - 1 - l1_back * STEP_FRAMES, 0)
        return self.frames_buf[idx]

    @torch.no_grad()
    def walker_risk(self, snapshot, xy, yaw, frames, geometry=None, requested=None, target=None):
        """Return `(p_breach, p_soft, gap_m, p_sealed, excess_m)` across the full candidate horizon (`6.4 s` or `12.8 s`)."""
        count, horizon = xy.shape[:2]
        n_l1_fut = -(-horizon // STEP_FRAMES)                          # 16 for 6.4s, 32 for 12.8s
        n_l1_pad = max(16, ((n_l1_fut + 15) // 16) * 16) if (self.cfg.use_l3 and horizon > 64) else max(16, n_l1_fut)

        # Build aligned history poses (-6.4 .. 0.0 s: 17 L1 states -> 16 L1 history actions)
        hist_frames_17 = [self._hist_frame(16 - i) for i in range(17)]
        hist_poses_17 = np.stack([fr['pose'] for fr in hist_frames_17], axis=0)   # (17, 3)

        # Sample future poses at every 0.4 s macro-step (clamping past horizon if padded)
        ends = np.minimum(np.arange(1, n_l1_pad + 1) * STEP_FRAMES - 1, horizon - 1)
        fut_poses = np.concatenate((xy[:, ends].astype(np.float32), yaw[:, ends, None].astype(np.float32)), axis=-1)
        all_poses = np.concatenate(
            (np.broadcast_to(hist_poses_17[None], (count, 17, 3)), fut_poses), axis=1
        )                                                              # (C, 17 + n_l1_pad, 3)
        all_acts = _body_odom_batch(all_poses)                         # (C, 16 + n_l1_pad, 3)
        if self.mode == 'zero_act':
            all_acts[:, 16:] = 0.0

        # History tensors
        z1_hist = torch.stack([hist_frames_17[13 + i]['z1'] for i in range(4)], dim=0)[None]     # (1, 4, 36, D)
        z2_hist = torch.stack([hist_frames_17[12]['z2'], hist_frames_17[16]['z2']], dim=0)[None] # (1, 2, 36, D)
        z3_hist = (torch.stack([hist_frames_17[0]['z3'], hist_frames_17[16]['z3']], dim=0)[None]
                   if self.model.l3 is not None else None)

        # Static corridor goal direction at t = 6.4 s (and t = 12.8 s if horizon > 64)
        static_field = self.fields.static(np.asarray(target, float)) if (self.fields is not None and target is not None) else None
        end64 = min(63, horizon - 1)
        end_last = horizon - 1
        if static_field is not None:
            gd_64 = static_corridor_goal_dir(self.fields, static_field, xy[:, end64], yaw[:, end64])
            gd_last = static_corridor_goal_dir(self.fields, static_field, xy[:, end_last], yaw[:, end_last])
        else:
            gd_64 = np.tile(np.array([1.0, 0.0, 0.5], np.float32), (count, 1))
            gd_last = gd_64

        gd_64_t = torch.from_numpy(gd_64).to(self.device)
        gd_last_t = torch.from_numpy(gd_last).to(self.device)
        act_t = torch.from_numpy(all_acts).to(self.device)

        # Current frame (t = 0) soft/gap for smooth interpolation
        g0, _, ls0 = self.l1_clear(z1_hist[0, -1])
        g0_f = float(g0.item())
        ps0_f = float(torch.sigmoid(ls0).item())

        # Chunked L1 (0.4..3.2s), L2 (1.6..6.4s), and optional L3 (6.4..12.8s) rollouts
        pb1_l, ps1_l, g1_l = [], [], []
        pb2_l, ps2_l, g2_l, sl2_l, ex2_l = [], [], [], [], []
        pb3_l, ps3_l, g3_l, sl3_l, ex3_l = [], [], [], [], []
        l3_steps = 2 if (self.use_l3_terminal and horizon > 64) else (1 if self.use_l3_terminal else 0)

        for j in range(0, count, self.chunk):
            bs = min(self.chunk, count - j)
            ab = act_t[j:j + bs]
            with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == 'cuda'):
                ro1 = self.model.l1.rollout_latent(z1_hist.expand(bs, -1, -1, -1), ab[:, 13:24], 8).float()
                m2 = self.model.l2.encode_macro(ab[:, 12:32])
                ro2 = self.model.l2.rollout(z2_hist.expand(bs, -1, -1, -1), m2, 4).float()
                ro3 = None
                if l3_steps > 0:
                    end_a3 = 16 + 16 * l3_steps
                    m3 = self.model.encode_macros_l3(ab[:, :end_a3])
                    ro3 = self.model.l3.rollout(z3_hist.expand(bs, -1, -1, -1), m3, l3_steps).float()

            gk1, lb1, ls1 = self.l1_clear(ro1)
            g1_l.append(gk1.cpu().numpy()); pb1_l.append(torch.sigmoid(lb1).cpu().numpy()); ps1_l.append(torch.sigmoid(ls1).cpu().numpy())

            gk2, lb2, ls2 = self.l2_clear(ro2)
            lsl2, pex2 = self.l2_sealed(ro2[:, -1], gd_64_t[j:j + bs])
            g2_l.append(gk2.cpu().numpy()); pb2_l.append(torch.sigmoid(lb2).cpu().numpy()); ps2_l.append(torch.sigmoid(ls2).cpu().numpy())
            sl2_l.append(torch.sigmoid(lsl2).cpu().numpy()); ex2_l.append(pex2.cpu().numpy())

            if ro3 is not None:
                gk3, lb3, ls3 = self.l3_clear(ro3)
                g_t = gd_last_t[j:j + bs] if l3_steps == 2 else gd_64_t[j:j + bs]
                lsl3, pex3 = self.l3_sealed(ro3[:, -1], g_t)
                g3_l.append(gk3.cpu().numpy()); pb3_l.append(torch.sigmoid(lb3).cpu().numpy()); ps3_l.append(torch.sigmoid(ls3).cpu().numpy())
                sl3_l.append(torch.sigmoid(lsl3).cpu().numpy()); ex3_l.append(pex3.cpu().numpy())

        pb1, ps1, g1 = np.concatenate(pb1_l), np.concatenate(ps1_l), np.concatenate(g1_l)    # (C, 8) -> 0.4..3.2s
        pb2, ps2, g2 = np.concatenate(pb2_l), np.concatenate(ps2_l), np.concatenate(g2_l)    # (C, 4) -> 1.6, 3.2, 4.8, 6.4s
        sl2, ex2 = np.concatenate(sl2_l), np.concatenate(ex2_l)                              # (C,)

        # Build stitched multi-timescale knots across the full horizon:
        # 0.4..3.2s from L1 (frames 4, 8, ..., 32); 4.8s & 6.4s from L2 (frames 48, 64); 12.8s from L3 if horizon>64
        use_coarse_br = os.environ.get('GO2NAV_COARSE_BREACH', '1') != '0'
        t_knots = [0.0, 4.0, 8.0, 12.0, 16.0, 20.0, 24.0, 28.0, 32.0, 48.0, 64.0]
        pb_l2_ext = pb2[:, 2:4] if use_coarse_br else np.zeros((count, 2), np.float32)
        pb_knots = np.concatenate((np.zeros((count, 1), np.float32), pb1, pb_l2_ext), axis=1)
        ps_knots = np.concatenate((np.full((count, 1), ps0_f, np.float32), ps1, ps2[:, 2:4]), axis=1)
        g_knots = np.concatenate((np.full((count, 1), g0_f, np.float32), g1, g2[:, 2:4]), axis=1)

        if l3_steps == 2:
            pb3, ps3, g3 = np.concatenate(pb3_l), np.concatenate(ps3_l), np.concatenate(g3_l)
            sl3, ex3 = np.concatenate(sl3_l), np.concatenate(ex3_l)
            t_knots.append(128.0)
            pb_l3_ext = pb3[:, 1:2] if use_coarse_br else np.zeros((count, 1), np.float32)
            pb_knots = np.concatenate((pb_knots, pb_l3_ext), axis=1)
            ps_knots = np.concatenate((ps_knots, ps3[:, 1:2]), axis=1)
            g_knots = np.concatenate((g_knots, g3[:, 1:2]), axis=1)
            p_sealed = sl3.astype(np.float64)
            excess_m = ex3.astype(np.float64)
        elif l3_steps == 1:
            sl3, ex3 = np.concatenate(sl3_l), np.concatenate(ex3_l)
            # Option B: direct 1-step L3 (6.4 s) terminal prediction blended equally with 4-step L2 (6.4 s)
            p_sealed = (0.5 * sl2 + 0.5 * sl3).astype(np.float64)
            excess_m = (0.5 * ex2 + 0.5 * ex3).astype(np.float64)
        else:
            p_sealed = sl2.astype(np.float64)
            excess_m = ex2.astype(np.float64)

        t_arr = np.array(t_knots, dtype=np.float32)
        f_t = np.arange(1, horizon + 1, dtype=np.float32)
        pb_out = np.empty((count, horizon), dtype=np.float64)
        ps_out = np.empty((count, horizon), dtype=np.float64)
        gp_out = np.empty((count, horizon), dtype=np.float64)
        for ci in range(count):
            pb_out[ci] = np.interp(f_t, t_arr, pb_knots[ci])
            ps_out[ci] = np.interp(f_t, t_arr, ps_knots[ci])
            gp_out[ci] = np.interp(f_t, t_arr, g_knots[ci])
        return pb_out, ps_out, gp_out, p_sealed, excess_m

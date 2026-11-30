"""P120 (docs/dynamic/PLAN.md): live camera-slot + onboard-range visual world-model planner (`P118` hybrid) for
online 500-Hz full-physics Genesis Go2 missions (`eval.genesis_missions`).

Every 10-Hz frame:
1. Resizes the live Genesis primary camera RGB (480x640 -> 168x224 -> 336x448 bicubic) and encodes it with frozen
   DINOv2 ViT-S/14 (`32 x 24` patch tokens), then carries VideoSAUR `s2` slots (`outputs/camera_slots/s2/model.pt`,
   6 slots x 128-D, `SDPBackend.MATH`).
2. Lifts each active slot mask to world `(x, y)` using ONLY the live onboard 2-D range scan and robot odometry
   (identical to `data.go2_lifted._lift_unit_cpu`).
3. Runs the onboard 360-degree `ring_walkers.Tracker` in parallel so walkers behind/beside the 78-degree front camera
   remain tracked.
4. At planning time, any tracked walker inside the front camera FOV matched (<= 0.35 m) to a live carried `s2` slot is
   rolled out with the `P118` hybrid `LiftedWorldModel` (128-D visual passive predictor + 64-D appearance-invariant
   geometric interaction head) in the robot's camera-oriented moment-local frame; walkers outside the front FOV fall back
   to `carried` constant-velocity tracking. Supports `interaction_mode` `'normal'` and `'mean'` (P89c ablation).
"""
import math
import os
from pathlib import Path

import numpy as np
import torch

from go2nav.data import dino_features as df
from go2nav.data.go2_lifted import MATCH_M, STEP_FRAMES
from go2nav.eval import slot_measures as sm
from go2nav.models.lewm import resize_frame
from go2nav.models.lifted_world import LiftedWorldConfig, LiftedWorldModel, from_local, to_local
from go2nav.perception import ring_walkers
from go2nav.perception.range import AZIMUTHS, MOUNT_BODY_M
from go2nav.planning.lifted_model import MAX_HIST_STEP_M, _clamp_to_walls
from go2nav.planning.object_model import FAR, to_frames
from go2nav.sim import obstacles as moving
from go2nav.training.go2_lifted import causal_history_valid
from go2nav.training.slots import load_model as load_slot_model

REPO = Path(__file__).resolve().parents[2]
DEFAULT_SLOTS = REPO/'outputs/camera_slots/s2/model.pt'
ROWS, COLS = 24, 32
HOLD_PATCHES = max(1, round(sm.MIN_PATCHES*ROWS/12))
HALF_COL = .5*math.radians(78.323/COLS)
COL_BEARINGS = np.array([math.atan2(sm.WIDTH/2-(c+.5)/COLS*sm.WIDTH, sm.FOCAL) for c in range(COLS)], np.float32)


class LiftedVisualPlannerModel:
    takes_tapes = True

    def __init__(self, world_path, interaction_mode='normal', slots_path=DEFAULT_SLOTS, device=None):
        self.device = torch.device(device or os.environ.get('LIFTED_DEVICE', 'cuda' if torch.cuda.is_available() else 'cpu'))
        if self.device.type == 'cuda':
            torch.backends.cuda.enable_flash_sdp(False)
            torch.backends.cuda.enable_mem_efficient_sdp(False)
        st = torch.load(world_path, map_location='cpu', weights_only=False)
        cfg = LiftedWorldConfig(**st['config'])
        self.model = LiftedWorldModel(cfg).to(self.device).eval()
        self.model.load_state_dict(st['model'])
        self.interaction_mode = interaction_mode
        self.history = cfg.history
        self.slots_n = cfg.slots

        self.dino = df.load_encoder(self.device)
        self.mean = torch.tensor(df.MEAN, device=self.device)[:, None, None]
        self.std = torch.tensor(df.STD, device=self.device)[:, None, None]
        self.slot_model = load_slot_model(Path(slots_path), self.device)
        self.prev_slots = None

        self.tracker = ring_walkers.Tracker()
        self.ring_slots = ring_walkers.Slots(self.slots_n)
        self.cam_frames, self.ring_frames, self.fields, self.frame = [], [], None, 0

    def bind(self, fields):
        self.fields = fields

    @torch.no_grad()
    def observe_rgb(self, t, rgb, scan, xy, yaw, geometry):
        # 1. Update 360-deg onboard ring tracker (covers out-of-FOV walkers + identifies active walkers)
        found = ring_walkers.detect(*scan, xy, yaw, self.fields.wall_clearance)
        self.tracker.update(t, found, ring_walkers.mount_of(xy, yaw), geometry)
        r_pos, r_seen, r_ids, _, r_vel = self.ring_slots.update(self.tracker, self.frame)
        self.ring_frames.append(dict(xy=r_pos.astype(np.float32), seen=r_seen.copy(), id=r_ids.astype(np.int32),
                                     velocity=r_vel.astype(np.float32),
                                     pose=np.array([float(xy[0]), float(xy[1]), float(yaw)], np.float32)))
        self.ring_frames = self.ring_frames[-(STEP_FRAMES*(self.history-1)+1):]

        # 2. Live DINOv2 ViT-S (scale=2 -> 32x24) + carried VideoSAUR `s2` slots
        small = resize_frame(rgb)                                                   # (168, 224, 3) uint8
        x = torch.as_tensor(small, device=self.device).permute(2, 0, 1)[None].float()/255.
        x = torch.nn.functional.interpolate(x, scale_factor=2, mode='bicubic', align_corners=False).clamp(0., 1.)
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == 'cuda'):
            tok = self.dino.forward_features((x-self.mean)/self.std)['x_norm_patchtokens']
        s, _ = self.slot_model(tok.float()[:, None], slots=self.prev_slots)         # (1, 1, 6, 128)
        _, _, masks = self.slot_model.decode(s)
        self.prev_slots = s[:, -1]
        vec = s[0, 0].cpu().numpy().astype(np.float32)                              # (6, 128)
        own = masks[0, 0].float().argmax(0).cpu().numpy().reshape(ROWS, COLS)
        self.last_own = own

        # 3. Lift each slot mask to world (x, y) using live onboard range scan
        rm_t, rv_t = np.asarray(scan[0], np.float32), np.asarray(scan[1], bool)
        c_y, s_y = math.cos(float(yaw)), math.sin(float(yaw))
        pos_w = np.zeros((self.slots_n, 2), np.float32)
        valid = np.zeros(self.slots_n, bool)
        for k in range(self.slots_n):
            held = np.flatnonzero((own == k).sum(0) >= HOLD_PATCHES)
            if not len(held):
                continue
            b_lo = float(COL_BEARINGS[held[-1]])-HALF_COL
            b_hi = float(COL_BEARINGS[held[0]])+HALF_COL
            beams = rv_t & (AZIMUTHS >= b_lo) & (AZIMUTHS <= b_hi)
            if beams.any():
                idx_b = np.flatnonzero(beams)
                j = int(idx_b[rm_t[idx_b].argmin()])
                r = float(rm_t[j])+moving.RADIUS_M
                bx, by = MOUNT_BODY_M[0]+r*math.cos(float(AZIMUTHS[j])), r*math.sin(float(AZIMUTHS[j]))
                pos_w[k, 0] = float(xy[0])+c_y*bx-s_y*by
                pos_w[k, 1] = float(xy[1])+s_y*bx+c_y*by
                valid[k] = True

        self.cam_frames.append(dict(vec=vec, xy=pos_w, valid=valid,
                                    pose=np.array([float(xy[0]), float(xy[1]), float(yaw)], np.float32)))
        self.cam_frames = self.cam_frames[-(STEP_FRAMES*(self.history-1)+1):]
        self.frame += 1

    def observe(self, t, scan, xy, yaw, geometry):
        raise RuntimeError('LiftedVisualPlannerModel requires live RGB frames via observe_rgb')

    def record(self, requested):
        pass

    @torch.no_grad()
    def walkers(self, snapshot, xy, yaw, frames, geometry=None, requested=None):
        from go2nav.planning.sampling import carried
        count, horizon = xy.shape[:2]
        r_now = self.ring_frames[-1]
        present_r = (r_now['id'] >= 0) & np.isfinite(r_now['xy']).all(-1)
        if not present_r.any():
            return np.full((count, horizon, self.slots_n, 2), FAR, dtype=np.float64)

        # Start from constant-velocity carried fallback for all tracked walkers (handles walkers behind the 78-deg FOV)
        at_idx = np.flatnonzero(present_r)
        out = np.full((count, horizon, self.slots_n, 2), FAR, dtype=np.float64)
        cv = carried(r_now['xy'][at_idx].astype(float), r_now['velocity'][at_idx].astype(float), count, horizon, geometry)
        out[:, :, at_idx] = cv

        # Match currently tracked walkers to live carried `s2` camera slots (<= MATCH_M)
        c_now = self.cam_frames[-1]
        matched = []
        for rk in at_idx:
            if not c_now['valid'].any():
                continue
            dk = np.where(c_now['valid'], np.linalg.norm(c_now['xy']-r_now['xy'][rk], axis=-1), np.inf)
            ck = int(dk.argmin())
            if dk[ck] <= MATCH_M:
                matched.append((rk, ck))
        if not matched:
            return out

        h = self.history
        picks = [self.cam_frames[max(len(self.cam_frames)-1-STEP_FRAMES*(h-1-k), 0)] for k in range(h)]
        hv = torch.from_numpy(np.stack([fr['vec'] for fr in picks], 0))[None].to(self.device)
        hp_w = torch.from_numpy(np.stack([fr['xy'] for fr in picks], 0))[None].to(self.device)
        hval = causal_history_valid(hp_w, torch.from_numpy(np.stack([fr['valid'] for fr in picks], 0))[None].to(self.device),
                                    MAX_HIST_STEP_M)
        hist_r = np.stack([fr['pose'][:2] for fr in picks], 0)
        steps = -(-horizon//STEP_FRAMES)
        ends = np.minimum(np.arange(1, steps+1)*STEP_FRAMES-1, horizon-1)
        fut_r = xy[:, ends].astype(np.float32)
        rp_w = torch.from_numpy(np.concatenate((np.broadcast_to(hist_r[None], (count, h, 2)), fut_r), 1)).to(self.device)

        orig = torch.as_tensor(c_now['pose'][:2], dtype=torch.float32, device=self.device)
        h0 = torch.tensor(float(c_now['pose'][2]), dtype=torch.float32, device=self.device)
        hp_loc = to_local(hp_w, orig[None, None, None], h0[None, None, None])
        rp_loc = to_local(rp_w, orig[None, None], h0[None, None])

        # Exact passive fast path when no tape enters cutoff_far of any matched camera slot
        self.model.interaction_mode = 'off'
        _, pass_loc = self.model.rollout(hv, hp_loc, rp_loc[:1], steps, hist_valid=hval)
        matched_ck = [ck for _, ck in matched]
        pass_seq = torch.cat((hp_loc[:, -1:], pass_loc[:, :-1]), 1)
        r_next = rp_loc[:, h:h+steps, None, :]
        d_min = (pass_seq-r_next).norm(dim=-1)
        near = (d_min[:, :, matched_ck] < self.model.config.cutoff_far).any(dim=(1, 2))
        if self.interaction_mode == 'off' or not near.any():
            pred_loc = pass_loc.expand(count, -1, -1, -1)
        elif self.interaction_mode == 'normal' and not near.all():
            idx = torch.nonzero(near, as_tuple=False).squeeze(-1)
            self.model.interaction_mode = 'normal'
            self.model.response_group = len(idx)
            _, near_loc = self.model.rollout(hv.expand(len(idx), -1, -1, -1), hp_loc.expand(len(idx), -1, -1, -1),
                                             rp_loc[idx], steps, hist_valid=hval.expand(len(idx), -1, -1))
            pred_loc = pass_loc.expand(count, -1, -1, -1).clone()
            pred_loc[idx] = near_loc
        else:
            self.model.interaction_mode = self.interaction_mode
            self.model.response_group = count
            _, pred_loc = self.model.rollout(hv.expand(count, -1, -1, -1), hp_loc.expand(count, -1, -1, -1),
                                             rp_loc, steps, hist_valid=hval.expand(count, -1, -1))
        self.model.interaction_mode = 'normal'
        pred_w = from_local(pred_loc, orig[None, None, None], h0[None, None, None]).cpu().numpy()

        # Replace matched slots in `out` with the visual hybrid model's wall-clamped rollout
        vis_knots = np.zeros((count, steps+1, len(matched), 2), np.float32)
        for j, (rk, ck) in enumerate(matched):
            vis_knots[:, 0, j] = c_now['xy'][ck]
            vis_knots[:, 1:, j] = pred_w[:, :, ck]
        vis_knots = _clamp_to_walls(vis_knots, geometry)
        vis_frames = to_frames(vis_knots, horizon)
        for j, (rk, _) in enumerate(matched):
            out[:, :, rk] = vis_frames[:, :, j]
        return out

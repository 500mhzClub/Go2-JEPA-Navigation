"""P118 (Option 1, docs/dynamic/PLAN.md): `LiftedWorldModel` wired into the Go2 sampling planner (`planning.sampling`).

Zero privileged inputs:
- Uses the exact same onboard `ring_walkers.Tracker` and fixed `Slots(K)` as `RingModel` (`ring_velocity`), holding
  the last `history` steps of 0.4 s (`STEP_FRAMES = 4`) of lifted world positions and robot poses.
- **`SO(2)` bearing alignment:** because the Go2 model was trained on 78-degree front-camera slots (`x > 0`), each
  tracked walker `k` is rolled out in the robot-centred frame rotated to face its current bearing `atan2(dy, dx)`
  (putting it dead-centre on `+x`, 100% in distribution regardless of whether it is ahead, beside, or behind the
  robot), then rotated back to world coordinates.
- Applies the exact same wall-stop clamp as `ring_velocity`'s `carried(...)` (`geometry.wall_distance >= RADIUS_M`)
  over the rollout so predicted walkers cannot phase through corridor walls over 6.4 s.
- Supports `interaction_mode`: `'normal'` (full action-conditional reactions), `'mean'` (P89c causal reaction ablation
  averaging only `dp_react` across candidate tapes), and `'off'` (passive-only ablation).
"""
import math
import os

import numpy as np
import torch

from go2nav.data.go2_lifted import STEP_FRAMES
from go2nav.models.lifted_world import LiftedWorldConfig, LiftedWorldModel, from_local, recent_steps, to_local
from go2nav.perception import ring_walkers
from go2nav.planning.object_model import FAR, to_frames
from go2nav.sim import obstacles as moving
from go2nav.training.go2_lifted import causal_history_valid

MAX_HIST_STEP_M = .25


def _clamp_to_walls(knots, geometry):
    """Stop each walker trajectory `(K, steps + 1, S, 2)` at the first knot entering a wall (matching `carried`)."""
    if geometry is None:
        return knots
    # knots[:, 0] is the current observed position; check future knots[:, 1:]
    fut = knots[:, 1:]                                                              # (K, steps, S, 2)
    free = geometry.wall_distance(fut) >= moving.RADIUS_M                           # (K, steps, S)
    reached = np.minimum.accumulate(free, 1)
    # Index into knots (0 = start, 1..steps = future) of last free knot
    last_idx = reached.sum(1)                                                       # (K, S) in [0, steps]
    k_n, steps, s_n, _ = fut.shape
    stopped = knots[np.arange(k_n)[:, None], last_idx, np.arange(s_n)[None]]        # (K, S, 2)
    clamped_fut = np.where(reached[..., None], fut, stopped[:, None])
    return np.concatenate((knots[:, :1], clamped_fut), 1)


class LiftedPlannerModel:
    takes_tapes = True

    def __init__(self, path, interaction_mode='normal', device=None):
        self.device = torch.device(device or os.environ.get('LIFTED_DEVICE', 'cpu'))
        st = torch.load(path, map_location='cpu', weights_only=False)
        cfg = LiftedWorldConfig(**st['config'])
        if cfg.use_vectors:
            raise ValueError('LiftedPlannerModel in range-only kinematic missions requires a use_vectors=False model')
        self.model = LiftedWorldModel(cfg).to(self.device).eval()
        self.model.load_state_dict(st['model'])
        self.interaction_mode = interaction_mode
        self.history = cfg.history
        self.slots_n = cfg.slots
        self.tracker = ring_walkers.Tracker()
        self.slots = ring_walkers.Slots(self.slots_n)
        self.frames, self.fields, self.frame = [], None, 0

    def bind(self, fields):
        self.fields = fields

    def observe(self, t, scan, xy, yaw, geometry):
        found = ring_walkers.detect(*scan, xy, yaw, self.fields.wall_clearance)
        self.tracker.update(t, found, ring_walkers.mount_of(xy, yaw), geometry)
        position, seen, ids, _, velocity = self.slots.update(self.tracker, self.frame)
        self.frames.append(dict(xy=position.astype(np.float32), seen=seen.copy(), id=ids.astype(np.int32),
                                velocity=velocity.astype(np.float32),
                                pose=np.array([float(xy[0]), float(xy[1]), float(yaw)], np.float32)))
        self.frames = self.frames[-(STEP_FRAMES*(self.history-1)+1):]
        self.frame += 1

    def record(self, requested):
        pass

    @torch.no_grad()
    def _passive_step(self, seq_p, seq_v, last_v_f):
        """One action-blind `OwnHistoryPredictor` step on window `(B, H, S, 2)`, returning last-frame
        `(pos, steps, has, latent, dp_own)` each of shape `(B, 1, S, ...)`."""
        c = self.model.config
        v_f = seq_v.to(dtype=seq_p.dtype)[..., None]
        p_m = seq_p*v_f
        st, has = recent_steps(p_m, valid=seq_v)
        tok = self.model.state_in(torch.cat((p_m/c.scale_px, st/c.step_px, has), -1))
        z = torch.zeros(tok.shape[0], tok.shape[1], c.latent, device=tok.device, dtype=tok.dtype)
        lat = self.model.predictor(tok, z)
        dp_own = self.model.state_out(lat)[:, -1:, :, -2:]*last_v_f
        return p_m[:, -1:], st[:, -1:], has[:, -1:], lat[:, -1:], dp_own

    @torch.no_grad()
    def _rollout_one_frame(self, hp_w, hval, rp_w, origin_t, bearing_f, steps, present_mask):
        """Roll out all `count` candidate tapes in a single `SO(2)` frame centred at `origin_t` facing `bearing_f`.
        Exact zero-approximation fast paths:
        - `off`: batch=1 passive rollout expanded to `count`.
        - `mean`: since averaged `dp_react` is shared across all tapes, `OwnHistoryPredictor` runs at batch=1 every
          step while `_interaction_step` runs at `T=1` over all `count` tapes (~30-50x faster, identical).
        - `normal`: caches batch=1 passive rollout; only tapes that approach within `cutoff_far` are rolled out, and at
          each step `OwnHistoryPredictor` runs only on tapes that have already experienced a non-zero reaction."""
        count = rp_w.shape[0]
        h = self.history
        h0 = torch.tensor(bearing_f, dtype=torch.float32, device=self.device)
        hp1 = to_local(hp_w, origin_t[None, None, None], h0[None, None, None])      # (1, H, S, 2)
        rp_loc = to_local(rp_w, origin_t[None, None], h0[None, None])               # (K, H+steps, 2)
        last_v = hval[:, -1:]                                                       # (1, 1, S) bool
        last_v_f = last_v.to(dtype=hp1.dtype)[..., None]                            # (1, 1, S, 1)

        if self.interaction_mode == 'mean':
            seq_p, seq_v = hp1, hval
            self.model.interaction_mode = 'mean'
            self.model.response_group = count
            out_p = []
            for k in range(steps):
                pos1, st1, has1, lat1, dp_own1 = self._passive_step(seq_p[:, -h:], seq_v[:, -h:], last_v_f)
                dp_r = self.model._interaction_step(
                    pos1.expand(count, -1, -1, -1), st1.expand(count, -1, -1, -1),
                    has1.expand(count, -1, -1, -1), lat1.expand(count, -1, -1, -1),
                    rp_loc[:, k+h-1:k+h], rp_loc[:, k+h:k+h+1])
                dp_r1 = dp_r[:1]*last_v_f
                next1 = pos1+dp_own1+dp_r1
                out_p.append(next1)
                seq_p = torch.cat((seq_p, next1), 1)
                seq_v = torch.cat((seq_v, last_v), 1)
            self.model.interaction_mode = 'normal'
            pred_loc = torch.cat(out_p, 1).expand(count, -1, -1, -1)
            return from_local(pred_loc, origin_t[None, None, None], h0[None, None, None]).cpu().numpy()

        # Passive batch=1 rollout + per-step cache
        seq_p1, seq_v1 = hp1, hval
        pass_list, cache = [], []
        for k in range(steps):
            step_t = self._passive_step(seq_p1[:, -h:], seq_v1[:, -h:], last_v_f)
            cache.append(step_t)
            next1 = step_t[0]+step_t[4]
            pass_list.append(next1)
            seq_p1 = torch.cat((seq_p1, next1), 1)
            seq_v1 = torch.cat((seq_v1, last_v), 1)
        pass_loc = torch.cat(pass_list, 1)                                          # (1, steps, S, 2)
        if self.interaction_mode == 'off':
            pred_loc = pass_loc.expand(count, -1, -1, -1)
            return from_local(pred_loc, origin_t[None, None, None], h0[None, None, None]).cpu().numpy()

        pass_seq = torch.cat((hp1[:, -1:], pass_loc[:, :-1]), 1)                    # (1, steps, S, 2)
        r_next = rp_loc[:, h:h+steps, None, :]                                      # (K, steps, 1, 2)
        d_min = (pass_seq-r_next).norm(dim=-1)                                      # (K, steps, S)
        pres_t = torch.from_numpy(present_mask).to(self.device)
        near = (d_min[:, :, pres_t] < self.model.config.cutoff_far).any(dim=(1, 2))
        if not near.any():
            pred_loc = pass_loc.expand(count, -1, -1, -1)
            return from_local(pred_loc, origin_t[None, None, None], h0[None, None, None]).cpu().numpy()

        idx = torch.nonzero(near, as_tuple=False).squeeze(-1)
        m = len(idx)
        rp_m = rp_loc[idx]
        seq_p = hp1.expand(m, -1, -1, -1).clone()
        seq_v = hval.expand(m, -1, -1)
        last_v_m = last_v.expand(m, -1, -1)
        diverged = torch.zeros(m, dtype=torch.bool, device=self.device)
        self.model.interaction_mode = 'normal'
        out_m = []
        for k in range(steps):
            pos1, st1, has1, lat1, own1 = cache[k]
            if not diverged.any():
                pos_k = pos1.expand(m, -1, -1, -1)
                st_k = st1.expand(m, -1, -1, -1)
                has_k = has1.expand(m, -1, -1, -1)
                lat_k = lat1.expand(m, -1, -1, -1)
                own_k = own1.expand(m, -1, -1, -1)
            elif diverged.all():
                pos_k, st_k, has_k, lat_k, own_k = self._passive_step(seq_p[:, -h:], seq_v[:, -h:], last_v_f)
            else:
                d_idx = torch.nonzero(diverged, as_tuple=False).squeeze(-1)
                pd, sd, hd, ld, od = self._passive_step(seq_p[d_idx, -h:], seq_v[d_idx, -h:], last_v_f)
                pos_k = pos1.expand(m, -1, -1, -1).clone(); pos_k[d_idx] = pd
                st_k = st1.expand(m, -1, -1, -1).clone(); st_k[d_idx] = sd
                has_k = has1.expand(m, -1, -1, -1).clone(); has_k[d_idx] = hd
                lat_k = lat1.expand(m, -1, -1, -1).clone(); lat_k[d_idx] = ld
                own_k = own1.expand(m, -1, -1, -1).clone(); own_k[d_idx] = od
            dp_r = self.model._interaction_step(
                pos_k, st_k, has_k, lat_k, rp_m[:, k+h-1:k+h], rp_m[:, k+h:k+h+1])*last_v_f
            next_k = pos_k+own_k+dp_r
            out_m.append(next_k)
            seq_p = torch.cat((seq_p, next_k), 1)
            seq_v = torch.cat((seq_v, last_v_m), 1)
            diverged = diverged | (dp_r.abs().amax(dim=(1, 2, 3)) > 0.)
        near_loc = torch.cat(out_m, 1)
        if m == count:
            pred_loc = near_loc
        else:
            pred_loc = pass_loc.expand(count, -1, -1, -1).clone()
            pred_loc[idx] = near_loc
        return from_local(pred_loc, origin_t[None, None, None], h0[None, None, None]).cpu().numpy()

    @torch.no_grad()
    def walkers(self, snapshot, xy, yaw, frames, geometry=None, requested=None):
        count, horizon = xy.shape[:2]
        h = self.history
        picks = [self.frames[max(len(self.frames)-1-STEP_FRAMES*(h-1-k), 0)] for k in range(h)]
        now = picks[-1]
        present_now = (now['id'] >= 0) & np.isfinite(now['xy']).all(-1)
        if not present_now.any():
            return np.full((count, horizon, self.slots_n, 2), FAR, dtype=np.float64)

        origin_np = now['pose'][:2]
        hist_w = np.zeros((h, self.slots_n, 2), np.float32)
        hist_v = np.zeros((h, self.slots_n), bool)
        hist_r = np.zeros((h, 2), np.float32)
        for s_i, fr in enumerate(picks):
            same = (fr['id'] == now['id']) & present_now
            hist_w[s_i] = np.where(same[:, None], np.nan_to_num(fr['xy'], nan=0.), 0.)
            hist_v[s_i] = same & np.isfinite(fr['xy']).all(-1)
            hist_r[s_i] = fr['pose'][:2]

        steps = -(-horizon//STEP_FRAMES)
        ends = np.minimum(np.arange(1, steps+1)*STEP_FRAMES-1, horizon-1)
        fut_r = xy[:, ends].astype(np.float32)                                      # (K, steps, 2)
        rp_w = torch.from_numpy(np.concatenate((np.broadcast_to(hist_r[None], (count, h, 2)), fut_r), 1)).to(self.device)
        origin_t = torch.as_tensor(origin_np, dtype=torch.float32, device=self.device)
        hp_w = torch.from_numpy(hist_w)[None].to(self.device)                       # (1, H, S, 2)
        hval = causal_history_valid(hp_w, torch.from_numpy(hist_v)[None].to(self.device), MAX_HIST_STEP_M)

        # Roll out each present walker in its own SO(2) bearing-aligned frame (+x pointing from robot to walker at t0)
        world = np.zeros((count, steps, self.slots_n, 2), np.float32)
        for k in np.flatnonzero(present_now):
            d = now['xy'][k]-origin_np
            bearing_k = float(math.atan2(float(d[1]), float(d[0]))) if float(np.hypot(d[0], d[1])) > 1e-6 else float(now['pose'][2])
            single_mask = np.zeros(self.slots_n, bool)
            single_mask[k] = True
            # Mask other slots out when rolling in walker k's aligned frame so out-of-FOV walkers don't perturb k
            hval_k = hval.clone()
            hval_k[:, :, ~single_mask] = False
            pred_k = self._rollout_one_frame(hp_w, hval_k, rp_w, origin_t, bearing_k, steps, single_mask)
            world[:, :, k] = pred_k[:, :, k]

        start = np.where(present_now[:, None], now['xy'], 0.)[None, None].repeat(count, 0)
        knots = np.concatenate((start, world), 1)                                   # (K, steps+1, S, 2)
        knots = _clamp_to_walls(knots, geometry)
        out = to_frames(knots, horizon)                                             # (K, horizon, S, 2)
        out[:, :, ~present_now] = FAR
        return out


class LiftedGTPlannerModel(LiftedPlannerModel):
    """Upper-bound diagnostic: identical trained `LiftedWorldModel`, fed noiseless ground-truth walker positions."""

    def observe_gt(self, walkers_xy, xy, yaw):
        pos = np.full((self.slots_n, 2), np.nan, np.float32)
        seen = np.zeros(self.slots_n, bool)
        ids = np.full(self.slots_n, -1, np.int32)
        vel = np.zeros((self.slots_n, 2), np.float32)
        w = np.asarray(walkers_xy, np.float32).reshape(-1, 2)
        n = min(len(w), self.slots_n)
        if n:
            pos[:n] = w[:n]
            seen[:n] = True
            ids[:n] = np.arange(n, dtype=np.int32)
            if self.frames:
                prev = self.frames[-1]['xy'][:n]
                ok = np.isfinite(prev).all(-1)
                vel[:n] = np.where(ok[:, None], (pos[:n] - prev) / 0.1, 0.0)
        self.frames.append(dict(xy=pos, seen=seen, id=ids, velocity=vel,
                                pose=np.array([float(xy[0]), float(xy[1]), float(yaw)], np.float32)))
        self.frames = self.frames[-(STEP_FRAMES * (self.history - 1) + 1):]
        self.frame += 1


class SocialForcePlannerModel:
    """Analytical Helbing-style Social Force baseline (fitted on train branches) on onboard `ring_walkers.Tracker` tracks."""
    takes_tapes = True

    def __init__(self, A=0.10, B=0.15, r_sum=0.55, tau=0.50, v_max=0.35, slots_n=6):
        self.A, self.B, self.r_sum, self.tau, self.v_max = A, B, r_sum, tau, v_max
        self.slots_n = slots_n
        self.tracker = ring_walkers.Tracker()
        self.slots = ring_walkers.Slots(slots_n)
        self.fields, self.frame = None, 0
        self.last = None

    def bind(self, fields):
        self.fields = fields

    def observe(self, t, scan, xy, yaw, geometry):
        found = ring_walkers.detect(*scan, xy, yaw, self.fields.wall_clearance)
        self.tracker.update(t, found, ring_walkers.mount_of(xy, yaw), geometry)
        position, seen, ids, _, velocity = self.slots.update(self.tracker, self.frame)
        self.last = dict(xy=position.astype(np.float64), ids=ids.astype(np.int32),
                         velocity=velocity.astype(np.float64))
        self.frame += 1

    def record(self, requested):
        pass

    def walkers(self, snapshot, xy, yaw, frames, geometry=None, requested=None):
        count, horizon = xy.shape[:2]
        if self.last is None:
            return np.full((count, horizon, self.slots_n, 2), FAR, dtype=np.float64)
        present = (self.last['ids'] >= 0) & np.isfinite(self.last['xy']).all(-1)
        if not present.any():
            return np.full((count, horizon, self.slots_n, 2), FAR, dtype=np.float64)

        at_idx = np.flatnonzero(present)
        n_w = len(at_idx)
        p = np.broadcast_to(self.last['xy'][at_idx][None], (count, n_w, 2)).copy()
        v0 = np.broadcast_to(self.last['velocity'][at_idx][None], (count, n_w, 2)).copy()
        v = v0.copy()
        dt = 0.1
        traj = np.empty((count, horizon, n_w, 2), dtype=np.float64)
        alive = np.ones((count, n_w), dtype=bool)

        for t_i in range(horizon):
            r_xy = xy[:, t_i, None, :]                                              # (K, 1, 2)
            diff = p - r_xy                                                         # (K, W, 2)
            dist = np.linalg.norm(diff, axis=-1, keepdims=True).clip(min=1e-4)
            n_hat = diff / dist
            # Exponential social repulsion from candidate robot position + relaxation toward observed desired velocity
            f_rep = self.A * np.exp(np.clip((self.r_sum - dist) / self.B, -20.0, 4.0)) * n_hat
            f_des = (v0 - v) / self.tau
            v_next = v + (f_des + f_rep) * dt
            spd = np.linalg.norm(v_next, axis=-1, keepdims=True)
            v_next = np.where(spd > self.v_max, v_next * (self.v_max / np.maximum(spd, 1e-6)), v_next)
            p_next = p + v_next * dt
            if geometry is not None:
                free = geometry.wall_distance(p_next) >= moving.RADIUS_M
                alive = alive & free
            p = np.where(alive[..., None], p_next, p)
            v = np.where(alive[..., None], v_next, 0.0)
            traj[:, t_i] = p

        out = np.full((count, horizon, self.slots_n, 2), FAR, dtype=np.float64)
        out[:, :, at_idx] = traj
        return out

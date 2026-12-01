"""IB-JEPA Risk-Aware Multi-Modal & Online-Bayesian-Belief Planners for Go2 navigation.

Provides two zero-privileged-input planner wrappers wired directly into the frozen `sampling.py`
expected-cost rule (`expected_costs` over `walkers`, `weights`, `groups`, `ends`):
1. `IBJEPAPlannerModel`: 360-degree onboard range-ring tracks (`use_vectors=False` IB-JEPA) for
   the 2,237-moment Decision Bank and 280-mission 500-Hz Genesis range-ring matrix.
2. `IBJEPAVisualPlannerModel`: live 10-Hz RGB (`DINOv2 ViT-S` + carried `VideoSAUR s2` slots) +
   onboard 2-D range scan (`use_vectors=True` IB-JEPA) for live-RGB 500-Hz Genesis missions.

Key mechanisms (all toggleable for clean Paper 2 ablations):
- `risk_mode='multimodal'` (default): passes ALL `M` coherent intent trajectories per walker with
  belief weights `weights` and `groups` directly into `expected_costs`, eliminating conditional-
  average unsafe optimism!
- `risk_mode='mean_traj'`: collapses the `M` modes to the single conditional-average trajectory
  (Paper 1 ablation control using the exact same IB-JEPA weights!).
- `online_bayes=True`: updates per-walker mode posteriors every 0.4 s using the exact Laplace
  likelihood of the observed walker displacement under each mode's previous prediction (zero-label
  online test-time belief adaptation!).
"""
import math
import os
from pathlib import Path

import numpy as np
import torch

from go2nav.data import dino_features as df
from go2nav.data.go2_lifted import MATCH_M, STEP_FRAMES
from go2nav.eval import slot_measures as sm
from go2nav.models.ib_jepa import IBJEPA, IBJEPAConfig
from go2nav.models.lewm import resize_frame
from go2nav.models.lifted_world import from_local, to_local
from go2nav.perception import ring_walkers
from go2nav.perception.range import AZIMUTHS, MOUNT_BODY_M
from go2nav.planning.lifted_model import MAX_HIST_STEP_M, _clamp_to_walls
from go2nav.planning.lifted_visual import COL_BEARINGS, COLS, DEFAULT_SLOTS, HALF_COL, HOLD_PATCHES, ROWS
from go2nav.planning.object_model import FAR, to_frames
from go2nav.sim import obstacles as moving
from go2nav.training.go2_lifted import causal_history_valid
from go2nav.training.slots import load_model as load_slot_model


def _load_ibjepa(path, device):
    st = torch.load(path, map_location='cpu', weights_only=False)
    cfg = IBJEPAConfig(**st['config'])
    model = IBJEPA(cfg).to(device).eval()
    model.load_state_dict(st['model'])
    return model, cfg


class _OnlineBeliefTracker:
    """Maintains per-walker-ID online Bayesian log-likelihood ratios over `M` latent intent modes.

    Scores both short-horizon (0.4 s) and multi-step (1.6 s, 3.2 s) executed-tape forecasts once
    their target frame arrives (gating multi-step forecasts on robot-trajectory execution fidelity
    `||x_rob_obs - x_rob_plan|| <= 0.25 m` so action-conditioned mode predictions remain valid).
    Multi-step horizons resolve intent even while holding still, where 0.4 s spread is < 1.5 cm
    but 1.6-3.2 s spread reaches 15-50 cm.
    """

    def __init__(self, num_modes: int, decay: float = 0.85, max_ll_abs: float = 8.0):
        self.num_modes = num_modes
        self.decay = decay
        self.max_ll_abs = max_ll_abs
        self.log_like = {}      # walker_id -> np.ndarray (M,)
        self.pending = {}       # walker_id -> list of (target_frame, pred_xy (M,2), sigma (M,), rob_xy (2,) or None)

    def observe(self, frame_idx: int, ids: np.ndarray, xy: np.ndarray, rob_xy=None):
        if self.num_modes <= 1:
            return
        rob_xy_arr = None if rob_xy is None else np.asarray(rob_xy, dtype=np.float64)
        for k, wid in enumerate(ids):
            wid = int(wid)
            if wid < 0 or not np.isfinite(xy[k]).all():
                continue
            q = self.pending.get(wid)
            if not q:
                continue
            keep = []
            for item in q:
                target_fr, pred_xy, sig, plan_rob_xy = item
                if frame_idx < target_fr:
                    keep.append(item)
                    continue
                # For multi-step predictions, require the robot actually stayed near the planned pose
                if plan_rob_xy is not None and rob_xy_arr is not None:
                    if float(np.linalg.norm(rob_xy_arr - plan_rob_xy)) > 0.25:
                        continue
                # Only update when intent modes actually diverged (>1.5 cm spread)
                spread = float(np.linalg.norm(pred_xy - pred_xy[0:1], axis=-1).max())
                if spread > 0.015:
                    err = np.abs(pred_xy - xy[k][None]).sum(-1)            # (M,)
                    # Add 8 cm passive-tracking floor in quadrature so Mode 0's tight
                    # branch-contrast sigma cannot be overwhelmed by passive tracking noise.
                    s = np.hypot(np.clip(sig, 0.025, 0.50), 0.08)
                    ll = -(err / s + 2.0 * np.log(2.0 * s))
                    ll = ll - ll.max()                                     # shift-invariant
                    prev = self.log_like.get(wid, np.zeros(self.num_modes, np.float64))
                    upd = self.decay * prev + ll
                    upd = np.clip(upd - upd.max(), -self.max_ll_abs, 0.0)
                    self.log_like[wid] = upd
            if keep:
                self.pending[wid] = keep[-12:]
            else:
                del self.pending[wid]

    def posterior(self, wid: int, prior_pi: np.ndarray) -> np.ndarray:
        if self.num_modes <= 1:
            return prior_pi
        ll = self.log_like.get(int(wid))
        if ll is None:
            return prior_pi
        log_p = np.log(np.clip(prior_pi, 1e-5, 1.0)) + ll
        log_p = log_p - log_p.max()
        p = np.exp(log_p)
        return p / np.clip(p.sum(), 1e-9, None)

    def store_prediction(self, wid: int, target_frame: int, pred_xy_m: np.ndarray, sigma_m: np.ndarray,
                         plan_rob_xy=None):
        if self.num_modes > 1 and int(wid) >= 0:
            q = self.pending.setdefault(int(wid), [])
            pr = None if plan_rob_xy is None else np.asarray(plan_rob_xy, dtype=np.float64).copy()
            q.append((int(target_frame), pred_xy_m.astype(np.float64), sigma_m.astype(np.float64), pr))
            if len(q) > 12:
                self.pending[int(wid)] = q[-12:]


def _expand_laplace_quadrature(frames_m: np.ndarray, sig_frames: np.ndarray, post_pi: np.ndarray,
                               xy_robot: np.ndarray, quad_scale: float, geometry, quad_tau_s: float = None):
    """Zero-mean 3-point closing-axis quadrature for each intent mode m.

    For each intent mode m with mean mu_m(t), scale sigma_m(t), and posterior pi_m:
      - center:  mu_m(t)                                   weight 0.50 * pi_m
      - closing: mu_m(t) + c(t) * sigma_m(t) * u_robot(t)  weight 0.25 * pi_m
      - opening: mu_m(t) - c(t) * sigma_m(t) * u_robot(t)  weight 0.25 * pi_m
    The 3-point variance is 0.5 * c^2 * sigma^2:
      - c = sqrt(2) (quad_scale = 1.0) gives variance sigma^2 (half of 1-D Laplace variance 2 * sigma^2);
      - c = 2.0     (quad_scale = sqrt(2)) matches the exact 1-D Laplace variance 2 * sigma^2.
    When `quad_tau_s` is set (Receding-Horizon Quadrature), `c(t) = c * exp(-t / quad_tau_s)`.
    """
    c = float(quad_scale) * math.sqrt(2.0)
    if quad_tau_s is not None and quad_tau_s > 0.0:
        t_s = np.arange(frames_m.shape[1], dtype=np.float64) * 0.1          # 10 Hz frames
        decay = np.exp(-t_s / float(quad_tau_s))[None, :, None, None]       # (1, horizon, 1, 1)
    else:
        decay = 1.0
    # Unit vector from predicted walker position toward robot position at each (tape, frame, mode)
    d = xy_robot[:, :, None, :] - frames_m                                  # (count, horizon, M, 2)
    nrm = np.linalg.norm(d, axis=-1, keepdims=True)
    u = np.where(nrm > 1e-4, d / np.maximum(nrm, 1e-4), 0.0)
    delta = (c * decay * sig_frames[..., None]) * u                         # (count, horizon, M, 2)
    f_close = _clamp_to_walls(frames_m + delta, geometry)
    f_open = _clamp_to_walls(frames_m - delta, geometry)
    trajs = np.concatenate((frames_m, f_close, f_open), axis=2)             # (count, horizon, 3*M, 2)
    w = np.concatenate((0.50 * post_pi, 0.25 * post_pi, 0.25 * post_pi), axis=0)
    return trajs, w


class IBJEPAPlannerModel:
    """360-degree onboard range-ring IB-JEPA planner (Decision Bank & Genesis range-ring suites)."""
    takes_tapes = True

    def __init__(self, path, interaction_mode='normal', risk_mode='multimodal', online_bayes=True,
                 quad_scale=0.0, quad_tau_s=None, contingency_tb=0, prefix_safe=False, device=None):
        self.device = torch.device(device or os.environ.get('LIFTED_DEVICE', 'cpu'))
        if self.device.type == 'cuda':
            torch.backends.cuda.enable_flash_sdp(False)
            torch.backends.cuda.enable_mem_efficient_sdp(False)
        self.model, cfg = _load_ibjepa(path, self.device)
        if cfg.use_vectors:
            raise ValueError('IBJEPAPlannerModel (range-ring) requires a use_vectors=False IB-JEPA checkpoint')
        self.interaction_mode = interaction_mode
        self.risk_mode = risk_mode                      # 'multimodal' or 'mean_traj'
        self.online_bayes = bool(online_bayes)
        self.quad_scale = float(quad_scale)
        self.quad_tau_s = None if quad_tau_s is None else float(quad_tau_s)
        self.contingency_tb = int(contingency_tb)
        self.prefix_safe = bool(prefix_safe)
        self.contingency_info = None
        self.history = cfg.history
        self.slots_n = cfg.slots
        self.num_modes = self.model.num_modes
        self.tracker = ring_walkers.Tracker()
        self.slots = ring_walkers.Slots(self.slots_n)
        self.belief_tracker = _OnlineBeliefTracker(self.num_modes)
        self.frames, self.fields, self.frame = [], None, 0
        self._pending_plan = None
        self._pending_jepa = None
        self.adaptive_jepa = False
        self._pending_metric = None
        self.adaptive_metric = False
        self.weights = None
        self.groups = None
        self.ends = None

    def bind(self, fields):
        self.fields = fields

    def observe(self, t, scan, xy, yaw, geometry):
        found = ring_walkers.detect(*scan, xy, yaw, self.fields.wall_clearance)
        self.tracker.update(t, found, ring_walkers.mount_of(xy, yaw), geometry)
        position, seen, ids, _, velocity = self.slots.update(self.tracker, self.frame)
        if self.online_bayes:
            self.belief_tracker.observe(self.frame, ids, position, rob_xy=xy)
        self.frames.append(dict(xy=position.astype(np.float32), seen=seen.copy(), id=ids.astype(np.int32),
                                velocity=velocity.astype(np.float32),
                                pose=np.array([float(xy[0]), float(xy[1]), float(yaw)], np.float32)))
        self.frames = self.frames[-(STEP_FRAMES * (self.history - 1) + 1):]
        self.frame += 1

    def record(self, requested):
        req = np.asarray(requested, np.float32).reshape(-1)
        if self._pending_plan is not None and self.online_bayes and self.num_modes > 1:
            req0, base_fr, items = self._pending_plan
            k_exec = int(np.argmin(np.abs(req0 - req[None]).sum(-1)))
            for wid, step_idx, pred_all, sig_all, rob_all in items:
                target_fr = base_fr + (step_idx + 1) * STEP_FRAMES - 1
                pr = None if (step_idx == 0 or rob_all is None) else rob_all[k_exec]
                self.belief_tracker.store_prediction(wid, target_fr, pred_all[k_exec], sig_all[k_exec], plan_rob_xy=pr)
            self._pending_plan = None
        if self._pending_jepa is not None and self.adaptive_jepa:
            req0, target_fr, orig_t, h0_t, exp_lat0, wid_ck = self._pending_jepa
            k_exec = int(np.argmin(np.abs(req0 - req[None]).sum(-1)))
            self._jepa_target = (target_fr, orig_t, h0_t, exp_lat0[k_exec].detach(), wid_ck)
            self._pending_jepa = None
        if self._pending_metric is not None and self.adaptive_metric:
            req0, target_fr, exp_pos_items = self._pending_metric
            k_exec = int(np.argmin(np.abs(req0 - req[None]).sum(-1)))
            self._metric_target = (target_fr, [(wid, ep_all[k_exec]) for wid, ep_all in exp_pos_items])
            self._pending_metric = None

    @torch.no_grad()
    def walkers(self, snapshot, xy, yaw, frames, geometry=None, requested=None):
        count, horizon = xy.shape[:2]
        h = self.history
        picks = [self.frames[max(len(self.frames) - 1 - STEP_FRAMES * (h - 1 - k), 0)] for k in range(h)]
        now = picks[-1]
        present_now = (now['id'] >= 0) & np.isfinite(now['xy']).all(-1)
        if not present_now.any():
            self.weights = None; self.groups = None; self.ends = None; self.contingency_info = None
            return np.full((count, horizon, self.slots_n, 2), FAR, dtype=np.float64)

        origin_np = now['pose'][:2]
        hist_w = np.zeros((h, self.slots_n, 2), np.float32)
        hist_v = np.zeros((h, self.slots_n), bool)
        hist_r = np.zeros((h, 2), np.float32)
        for s_i, fr in enumerate(picks):
            same = (fr['id'] == now['id']) & present_now
            hist_w[s_i] = np.where(same[:, None], np.nan_to_num(fr['xy'], nan=0.0), 0.0)
            hist_v[s_i] = same & np.isfinite(fr['xy']).all(-1)
            hist_r[s_i] = fr['pose'][:2]

        steps = -(-horizon // STEP_FRAMES)
        ends = np.minimum(np.arange(1, steps + 1) * STEP_FRAMES - 1, horizon - 1)
        fut_r = xy[:, ends].astype(np.float32)
        rp_w = torch.from_numpy(np.concatenate((np.broadcast_to(hist_r[None], (count, h, 2)), fut_r), 1)).to(self.device)
        origin_t = torch.as_tensor(origin_np, dtype=torch.float32, device=self.device)
        hp_w = torch.from_numpy(hist_w)[None].to(self.device)
        hval = causal_history_valid(hp_w, torch.from_numpy(hist_v)[None].to(self.device), MAX_HIST_STEP_M)
        dummy_v = torch.zeros((1, h, self.slots_n, 0), dtype=torch.float32, device=self.device)

        m = self.num_modes
        use_mm = (self.risk_mode == 'multimodal' and m > 1)
        present_idx = np.flatnonzero(present_now)
        n_pres = len(present_idx)

        # Batch ALL `n_pres` walkers into ONE passive rollout + ONE interactive rollout
        # (4x fewer GPU kernel launches on 4-walker scenes with exact mathematical equivalence!).
        d_all = now['xy'][present_idx] - origin_np[None]
        bearings = np.where(np.hypot(d_all[:, 0], d_all[:, 1]) > 1e-6,
                            np.arctan2(d_all[:, 1], d_all[:, 0]), float(now['pose'][2])).astype(np.float32)
        h0_all = torch.from_numpy(bearings).to(self.device)                 # (n_pres,)
        hp_loc_all = to_local(hp_w.expand(n_pres, -1, -1, -1),
                              origin_t[None, None, None], h0_all[:, None, None])     # (n_pres, h, K, 2)
        rp_loc_all = to_local(rp_w[None].expand(n_pres, -1, -1, -1),
                              origin_t[None, None, None], h0_all[:, None, None])     # (n_pres, count, h+steps, 2)
        hval_all = torch.zeros((n_pres, h, self.slots_n), dtype=torch.bool, device=self.device)
        for gi, k in enumerate(present_idx):
            hval_all[gi, :, k] = hval[0, :, k]
        dummy_v_p = dummy_v.expand(n_pres, -1, -1, -1)
        gi_t = torch.arange(n_pres, device=self.device)
        pk_t = torch.as_tensor(present_idx, dtype=torch.long, device=self.device)

        amp = self.device.type == 'cuda'
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=amp):
            self.model.interaction_mode = 'off'
            ro_pass = self.model.rollout_modes(dummy_v_p, hp_loc_all, rp_loc_all[:, 0], steps, hist_valid=hval_all)
            pass_m = ro_pass['mode_pos'][gi_t, :, pk_t]                     # (n_pres, steps, M, 2)
            pass_sig = ro_pass['mode_sigma'][gi_t, :, pk_t]                 # (n_pres, steps, M)
            prior_all = ro_pass['mode_probs'][gi_t, pk_t].float().cpu().numpy()   # (n_pres, M)
            pass_exp = ro_pass['exp_pos'][gi_t, :, pk_t]                    # (n_pres, steps, 2)
            pass_seq = torch.cat((hp_loc_all[gi_t, -1:, pk_t], pass_exp[:, :-1]), 1)  # (n_pres, steps, 2)
            near = ((pass_seq[:, None] - rp_loc_all[:, :, h:h + steps]).norm(dim=-1) < self.model.config.cutoff_far).any(dim=2)  # (n_pres, count)

            mode_loc_all = pass_m[:, None].expand(-1, count, -1, -1, -1).clone()    # (n_pres, count, steps, M, 2)
            sig_t_all = pass_sig[:, None].expand(-1, count, -1, -1).clone()         # (n_pres, count, steps, M)

            if self.interaction_mode == 'normal' and near.any():
                nz_g, nz_c = torch.nonzero(near, as_tuple=True)
                self.model.interaction_mode = 'normal'
                ro_n = self.model.rollout_modes(
                    dummy_v.expand(len(nz_g), -1, -1, -1),
                    hp_loc_all[nz_g],
                    rp_loc_all[nz_g, nz_c],
                    steps,
                    hist_valid=hval_all[nz_g],
                )
                n_idx = torch.arange(len(nz_g), device=self.device)
                mode_loc_all[nz_g, nz_c] = ro_n['mode_pos'][n_idx, :, pk_t[nz_g]]
                sig_t_all[nz_g, nz_c] = ro_n['mode_sigma'][n_idx, :, pk_t[nz_g]]
            elif self.interaction_mode != 'off' and self.interaction_mode != 'normal':
                for gi, k in enumerate(present_idx):
                    if not near[gi].any():
                        continue
                    self.model.interaction_mode = self.interaction_mode
                    self.model.response_group = count
                    ro_a = self.model.rollout_modes(
                        dummy_v.expand(count, -1, -1, -1),
                        hp_loc_all[gi:gi + 1].expand(count, -1, -1, -1),
                        rp_loc_all[gi],
                        steps,
                        hist_valid=hval_all[gi:gi + 1].expand(count, -1, -1),
                    )
                    mode_loc_all[gi] = ro_a['mode_pos'][:, :, k]
                    sig_t_all[gi] = ro_a['mode_sigma'][:, :, k]
        self.model.interaction_mode = 'normal'
        mode_w_all = from_local(mode_loc_all.float(), origin_t[None, None, None, None],
                                h0_all[:, None, None, None]).cpu().numpy()  # (n_pres, count, steps, M, 2)
        mode_sig_all = sig_t_all.float().cpu().numpy()                      # (n_pres, count, steps, M)

        all_trajs = []
        all_weights = []
        all_groups = []
        all_ends = np.full((count, n_pres, 2), FAR, dtype=np.float64)
        pending_items = []
        c_frames_m, c_sig_frames, c_post_pi = [], [], []
        use_cmpc = use_mm and self.contingency_tb > 0

        for gi, k in enumerate(present_idx):
            mode_w = mode_w_all[gi]
            mode_sig = mode_sig_all[gi]
            prior_pi = prior_all[gi]
            post_pi = self.belief_tracker.posterior(int(now['id'][k]), prior_pi) if self.online_bayes else prior_pi
            if self.online_bayes and m > 1 and requested is not None:
                for st_i in (0, 3, 7):
                    if st_i < mode_w.shape[1]:
                        rob_st = fut_r[:, st_i].copy() if st_i > 0 else None
                        pending_items.append((int(now['id'][k]), st_i, mode_w[:, st_i].copy(),
                                              mode_sig[:, st_i].copy(), rob_st))

            start_k = np.broadcast_to(now['xy'][k][None, None, None], (count, 1, m, 2))
            knots_m = np.concatenate((start_k, mode_w), 1)                  # (count, steps+1, M, 2)
            knots_m = _clamp_to_walls(knots_m, geometry)
            frames_m = to_frames(knots_m, horizon)                          # (count, horizon, M, 2)
            best_m = int(np.argmax(post_pi))
            all_ends[:, gi] = frames_m[:, -1, best_m]

            sig_frames_cur = None
            if use_mm:
                if self.quad_scale > 0.0:
                    sig_knots = np.concatenate((np.zeros((count, 1, m), np.float64), mode_sig), axis=1)
                    sig_frames_cur = to_frames(sig_knots[..., None], horizon)[..., 0]
                    q_trajs, q_w = _expand_laplace_quadrature(
                        frames_m, sig_frames_cur, post_pi, xy, self.quad_scale, geometry, quad_tau_s=self.quad_tau_s)
                    all_trajs.append(q_trajs)
                    all_weights.append(np.broadcast_to(q_w[None], (count, len(q_w))))
                    all_groups.append(np.full(len(q_w), gi, dtype=np.int32))
                else:
                    all_trajs.append(frames_m)                              # (count, horizon, M, 2)
                    all_weights.append(np.broadcast_to(post_pi[None], (count, m)))
                    all_groups.append(np.full(m, gi, dtype=np.int32))
                if use_cmpc:
                    c_frames_m.append(frames_m)
                    c_sig_frames.append(sig_frames_cur)
                    c_post_pi.append(post_pi.copy())
            else:
                exp_f = (frames_m * post_pi[None, None, :, None]).sum(axis=2, keepdims=True)
                all_trajs.append(exp_f)
                all_weights.append(np.ones((count, 1), dtype=np.float64))
                all_groups.append(np.array([gi], dtype=np.int32))

        if pending_items and requested is not None:
            self._pending_plan = (np.asarray(requested[:, 0], np.float32).copy(),
                                  self.frame, pending_items)

        walkers_out = np.concatenate(all_trajs, axis=2)                     # (count, horizon, J, 2)
        if use_mm:
            self.weights = np.concatenate(all_weights, axis=1)              # (count, J)
            self.groups = np.concatenate(all_groups, axis=0)                # (J,)
            self.ends = all_ends                                            # (count, n_pres, 2)
            self.contingency_info = (dict(
                tb=self.contingency_tb, frames_m=c_frames_m, sig_frames=c_sig_frames, post_pi=c_post_pi,
                quad_scale=self.quad_scale, quad_tau_s=self.quad_tau_s, near=near.cpu().numpy(),
                prefix_safe=self.prefix_safe,
            ) if use_cmpc else None)
        else:
            self.weights = None; self.groups = None; self.ends = None; self.contingency_info = None
        return walkers_out


class IBJEPAVisualPlannerModel:
    """Live 10-Hz RGB + onboard 2-D range IB-JEPA planner for 500-Hz Genesis physics missions."""
    takes_tapes = True

    def __init__(self, world_path, interaction_mode='normal', risk_mode='multimodal', online_bayes=True,
                 quad_scale=0.0, quad_tau_s=None, adaptive_jepa=False, adaptive_metric=False,
                 contingency_tb=0, prefix_safe=False, slots_path=DEFAULT_SLOTS, device=None):
        self.device = torch.device(device or os.environ.get('LIFTED_DEVICE', 'cuda' if torch.cuda.is_available() else 'cpu'))
        if self.device.type == 'cuda':
            torch.backends.cuda.enable_flash_sdp(False)
            torch.backends.cuda.enable_mem_efficient_sdp(False)
        self.model, cfg = _load_ibjepa(world_path, self.device)
        self.interaction_mode = interaction_mode
        self.risk_mode = risk_mode
        self.online_bayes = bool(online_bayes)
        self.quad_scale = float(quad_scale)
        self.quad_tau_s = None if quad_tau_s is None else float(quad_tau_s)
        self.adaptive_jepa = bool(adaptive_jepa) and bool(cfg.use_jepa_ema)
        self.adaptive_metric = bool(adaptive_metric)
        self.contingency_tb = int(contingency_tb)
        self.prefix_safe = bool(prefix_safe)
        self.contingency_info = None
        self.history = cfg.history
        self.slots_n = cfg.slots
        self.num_modes = self.model.num_modes

        self.dino = df.load_encoder(self.device)
        self.mean = torch.tensor(df.MEAN, device=self.device)[:, None, None]
        self.std = torch.tensor(df.STD, device=self.device)[:, None, None]
        self.slot_model = load_slot_model(Path(slots_path), self.device)
        self.prev_slots = None

        self.tracker = ring_walkers.Tracker()
        self.ring_slots = ring_walkers.Slots(self.slots_n)
        self.belief_tracker = _OnlineBeliefTracker(self.num_modes)
        self.cam_frames, self.ring_frames, self.fields, self.frame = [], [], None, 0
        self._pending_plan = None
        self._pending_jepa = None
        self._jepa_target = None
        self._jepa_surprise = {}
        self._sigreg_energy = 1.0
        self._pending_metric = None
        self._metric_target = None
        self._metric_err = {}
        self.weights = None
        self.groups = None
        self.ends = None

    def bind(self, fields):
        self.fields = fields

    @torch.no_grad()
    def observe_rgb(self, t, rgb, scan, xy, yaw, geometry):
        found = ring_walkers.detect(*scan, xy, yaw, self.fields.wall_clearance)
        self.tracker.update(t, found, ring_walkers.mount_of(xy, yaw), geometry)
        r_pos, r_seen, r_ids, _, r_vel = self.ring_slots.update(self.tracker, self.frame)
        if self.online_bayes:
            self.belief_tracker.observe(self.frame, r_ids, r_pos, rob_xy=xy)
        self.ring_frames.append(dict(xy=r_pos.astype(np.float32), seen=r_seen.copy(), id=r_ids.astype(np.int32),
                                     velocity=r_vel.astype(np.float32),
                                     pose=np.array([float(xy[0]), float(xy[1]), float(yaw)], np.float32)))
        self.ring_frames = self.ring_frames[-(STEP_FRAMES * (self.history - 1) + 1):]

        small = resize_frame(rgb)
        x = torch.as_tensor(small, device=self.device).permute(2, 0, 1)[None].float() / 255.0
        x = torch.nn.functional.interpolate(x, scale_factor=2, mode='bicubic', align_corners=False).clamp(0.0, 1.0)
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == 'cuda'):
            tok = self.dino.forward_features((x - self.mean) / self.std)['x_norm_patchtokens']
        s, _ = self.slot_model(tok.float()[:, None], slots=self.prev_slots)
        _, _, masks = self.slot_model.decode(s)
        self.prev_slots = s[:, -1]
        vec = s[0, 0].cpu().numpy().astype(np.float32)
        own = masks[0, 0].float().argmax(0).cpu().numpy().reshape(ROWS, COLS)
        self.last_own = own

        rm_t, rv_t = np.asarray(scan[0], np.float32), np.asarray(scan[1], bool)
        c_y, s_y = math.cos(float(yaw)), math.sin(float(yaw))
        pos_w = np.zeros((self.slots_n, 2), np.float32)
        valid = np.zeros(self.slots_n, bool)
        for k in range(self.slots_n):
            held = np.flatnonzero((own == k).sum(0) >= HOLD_PATCHES)
            if not len(held):
                continue
            b_lo = float(COL_BEARINGS[held[-1]]) - HALF_COL
            b_hi = float(COL_BEARINGS[held[0]]) + HALF_COL
            beams = rv_t & (AZIMUTHS >= b_lo) & (AZIMUTHS <= b_hi)
            if beams.any():
                idx_b = np.flatnonzero(beams)
                j = int(idx_b[rm_t[idx_b].argmin()])
                r = float(rm_t[j]) + moving.RADIUS_M
                bx, by = MOUNT_BODY_M[0] + r * math.cos(float(AZIMUTHS[j])), r * math.sin(float(AZIMUTHS[j]))
                pos_w[k, 0] = float(xy[0]) + c_y * bx - s_y * by
                pos_w[k, 1] = float(xy[1]) + s_y * bx + c_y * by
                valid[k] = True

        self.cam_frames.append(dict(vec=vec, xy=pos_w, valid=valid,
                                    pose=np.array([float(xy[0]), float(xy[1]), float(yaw)], np.float32)))
        self.cam_frames = self.cam_frames[-(STEP_FRAMES * (self.history - 1) + 1):]
        self.frame += 1

    def observe(self, t, scan, xy, yaw, geometry):
        raise RuntimeError('IBJEPAVisualPlannerModel requires live RGB via observe_rgb')

    def record(self, requested):
        req = np.asarray(requested, np.float32).reshape(-1)
        if self._pending_plan is not None and self.online_bayes and self.num_modes > 1:
            req0, base_fr, items = self._pending_plan
            k_exec = int(np.argmin(np.abs(req0 - req[None]).sum(-1)))
            for wid, step_idx, pred_all, sig_all, rob_all in items:
                target_fr = base_fr + (step_idx + 1) * STEP_FRAMES - 1
                pr = None if (step_idx == 0 or rob_all is None) else rob_all[k_exec]
                self.belief_tracker.store_prediction(wid, target_fr, pred_all[k_exec], sig_all[k_exec], plan_rob_xy=pr)
            self._pending_plan = None
        if self._pending_jepa is not None and self.adaptive_jepa:
            req0, target_fr, orig_t, h0_t, exp_lat0, wid_ck = self._pending_jepa
            k_exec = int(np.argmin(np.abs(req0 - req[None]).sum(-1)))
            self._jepa_target = (target_fr, orig_t, h0_t, exp_lat0[k_exec].detach(), wid_ck)
            self._pending_jepa = None
        if self._pending_metric is not None and self.adaptive_metric:
            req0, target_fr, exp_pos_items = self._pending_metric
            k_exec = int(np.argmin(np.abs(req0 - req[None]).sum(-1)))
            self._metric_target = (target_fr, [(wid, ep_all[k_exec]) for wid, ep_all in exp_pos_items])
            self._pending_metric = None

    @torch.no_grad()
    def walkers(self, snapshot, xy, yaw, frames, geometry=None, requested=None):
        from go2nav.planning.sampling import carried
        count, horizon = xy.shape[:2]
        r_now = self.ring_frames[-1]
        present_r = (r_now['id'] >= 0) & np.isfinite(r_now['xy']).all(-1)
        if not present_r.any():
            self.weights = None; self.groups = None; self.ends = None; self.contingency_info = None
            return np.full((count, horizon, self.slots_n, 2), FAR, dtype=np.float64)

        at_idx = np.flatnonzero(present_r)
        cv = carried(r_now['xy'][at_idx].astype(float), r_now['velocity'][at_idx].astype(float), count, horizon, geometry)

        c_now = self.cam_frames[-1]
        matched = {}
        for rk in at_idx:
            if not c_now['valid'].any():
                continue
            dk = np.where(c_now['valid'], np.linalg.norm(c_now['xy'] - r_now['xy'][rk], axis=-1), np.inf)
            ck = int(dk.argmin())
            if dk[ck] <= MATCH_M:
                matched[rk] = ck

        m = self.num_modes
        use_mm = (self.risk_mode == 'multimodal' and m > 1 and len(matched) > 0)
        if not matched:
            self.weights = None; self.groups = None; self.ends = None; self.contingency_info = None
            out = np.full((count, horizon, self.slots_n, 2), FAR, dtype=np.float64)
            out[:, :, at_idx] = cv
            return out

        h = self.history
        picks = [self.cam_frames[max(len(self.cam_frames) - 1 - STEP_FRAMES * (h - 1 - k), 0)] for k in range(h)]
        hv = torch.from_numpy(np.stack([fr['vec'] for fr in picks], 0))[None].to(self.device)
        hp_w = torch.from_numpy(np.stack([fr['xy'] for fr in picks], 0))[None].to(self.device)
        hval = causal_history_valid(hp_w, torch.from_numpy(np.stack([fr['valid'] for fr in picks], 0))[None].to(self.device),
                                    MAX_HIST_STEP_M)
        hist_r = np.stack([fr['pose'][:2] for fr in picks], 0)
        steps = -(-horizon // STEP_FRAMES)
        ends = np.minimum(np.arange(1, steps + 1) * STEP_FRAMES - 1, horizon - 1)
        fut_r = xy[:, ends].astype(np.float32)
        rp_w = torch.from_numpy(np.concatenate((np.broadcast_to(hist_r[None], (count, h, 2)), fut_r), 1)).to(self.device)
        orig = torch.as_tensor(c_now['pose'][:2], dtype=torch.float32, device=self.device)
        h0 = torch.tensor(float(c_now['pose'][2]), dtype=torch.float32, device=self.device)
        hp_loc = to_local(hp_w, orig[None, None, None], h0[None, None, None])
        rp_loc = to_local(rp_w, orig[None, None], h0[None, None])

        amp = self.device.type == 'cuda'
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=amp):
            if self.adaptive_jepa:
                # 1. Self-supervised SIGReg isotropic energy (instantaneous OOD texture detector)
                z_now, _, _, _ = self.model.encode_obs(hv, hp_loc, valid=hval, target=True)
                matched_ck_now = list(matched.values())
                if matched_ck_now:
                    e_now = float(z_now[0, -1, matched_ck_now].float().square().mean().item())
                    self._sigreg_energy = 0.80 * self._sigreg_energy + 0.20 * e_now
                # 2. Online EMA JEPA latent prediction surprise (1 - cos(z_hat, z_EMA))
                if self._jepa_target is not None and self.frame >= self._jepa_target[0]:
                    _, p_orig, p_h0, p_lat, p_wid_ck = self._jepa_target
                    hp_loc_p = to_local(hp_w, p_orig[None, None, None], p_h0[None, None, None])
                    z_tgt, _, _, _ = self.model.encode_obs(hv, hp_loc_p, valid=hval, target=True)
                    zt = z_tgt[0, -1].float()
                    for wid_p, ck_p in p_wid_ck:
                        if bool(hval[0, -1, ck_p]):
                            cs = torch.nn.functional.cosine_similarity(p_lat[ck_p].float()[None], zt[ck_p][None]).item()
                            err_cos = float(1.0 - cs)
                            prev_s = self._jepa_surprise.get(wid_p, 0.25)
                            self._jepa_surprise[wid_p] = 0.65 * prev_s + 0.35 * err_cos
                    self._jepa_target = None

            self.model.interaction_mode = 'off'
            ro_pass = self.model.rollout_modes(hv, hp_loc, rp_loc[:1], steps, hist_valid=hval)
            matched_ck = list(matched.values())
            pass_seq = torch.cat((hp_loc[:, -1:], ro_pass['exp_pos'][:, :-1]), 1)
            near = ((pass_seq - rp_loc[:, h:h + steps, None, :]).norm(dim=-1)[:, :, matched_ck] < self.model.config.cutoff_far).any(dim=(1, 2))
            if self.interaction_mode == 'off' or not near.any():
                mode_loc = ro_pass['mode_pos'].expand(count, -1, -1, -1, -1)
                sig_t = ro_pass['mode_sigma'].expand(count, -1, -1, -1)
                exp_lat0 = ro_pass['exp_lat'][:, 0].expand(count, -1, -1) if self.adaptive_jepa else None
            elif self.interaction_mode == 'normal' and not near.all():
                idx = torch.nonzero(near, as_tuple=False).squeeze(-1)
                self.model.interaction_mode = 'normal'
                ro_n = self.model.rollout_modes(hv.expand(len(idx), -1, -1, -1), hp_loc.expand(len(idx), -1, -1, -1),
                                                rp_loc[idx], steps, hist_valid=hval.expand(len(idx), -1, -1))
                mode_loc = ro_pass['mode_pos'].expand(count, -1, -1, -1, -1).clone()
                mode_loc[idx] = ro_n['mode_pos']
                sig_t = ro_pass['mode_sigma'].expand(count, -1, -1, -1).clone()
                sig_t[idx] = ro_n['mode_sigma']
                if self.adaptive_jepa:
                    exp_lat0 = ro_pass['exp_lat'][:, 0].expand(count, -1, -1).clone()
                    exp_lat0[idx] = ro_n['exp_lat'][:, 0]
                else:
                    exp_lat0 = None
            else:
                self.model.interaction_mode = self.interaction_mode
                self.model.response_group = count
                ro_a = self.model.rollout_modes(hv.expand(count, -1, -1, -1), hp_loc.expand(count, -1, -1, -1),
                                                rp_loc, steps, hist_valid=hval.expand(count, -1, -1))
                mode_loc = ro_a['mode_pos']
                sig_t = ro_a['mode_sigma']
                exp_lat0 = ro_a['exp_lat'][:, 0] if self.adaptive_jepa else None
        self.model.interaction_mode = 'normal'
        mode_loc = mode_loc.float()
        mode_sig_all = sig_t.float().cpu().numpy()                          # (count, steps, K, M)
        mode_w = from_local(mode_loc, orig[None, None, None, None], h0[None, None, None, None]).cpu().numpy()
        prior_all = ro_pass['mode_probs'][0].float().cpu().numpy()          # (K, M)

        all_trajs, all_weights, all_groups = [], [], []
        all_ends = np.full((count, len(at_idx), 2), FAR, dtype=np.float64)
        pending_items = []
        jepa_wid_ck = []
        metric_items = []
        c_frames_m, c_sig_frames, c_post_pi, c_near_rows = [], [], [], []
        use_cmpc = use_mm and self.contingency_tb > 0
        near_per_slot = ((pass_seq - rp_loc[:, h:h + steps, None, :]).norm(dim=-1) < self.model.config.cutoff_far).any(dim=1).cpu().numpy() if use_cmpc else None
        if self.adaptive_metric and self._metric_target is not None and self.frame >= self._metric_target[0]:
            # Update per-walker EMA of observed 1-step 2-D metric forecast residual (non-JEPA control!)
            id_to_xy = {int(r_now['id'][rk]): r_now['xy'][rk] for rk in at_idx}
            for wid_m, pred_xy_m in self._metric_target[1]:
                obs_xy = id_to_xy.get(wid_m)
                if obs_xy is not None and np.isfinite(obs_xy).all():
                    e_m = float(np.linalg.norm(obs_xy - pred_xy_m))
                    prev_m = self._metric_err.get(wid_m, 0.20)
                    self._metric_err[wid_m] = 0.65 * prev_m + 0.35 * e_m
            self._metric_target = None
        for gi, rk in enumerate(at_idx):
            if rk not in matched:
                # Out-of-FOV walker: constant-velocity single future
                all_trajs.append(cv[:, :, gi:gi + 1])
                all_weights.append(np.ones((count, 1), dtype=np.float64))
                all_groups.append(np.array([gi], dtype=np.int32))
                all_ends[:, gi] = cv[:, -1, gi]
                if use_cmpc:
                    c_frames_m.append(cv[:, :, gi:gi + 1, :])
                    c_sig_frames.append(None)
                    c_post_pi.append(np.array([1.0], dtype=np.float64))
                    c_near_rows.append(np.zeros(count, dtype=bool))
                continue
            ck = matched[rk]
            wid = int(r_now['id'][rk])
            jepa_wid_ck.append((wid, ck))
            post_pi = self.belief_tracker.posterior(wid, prior_all[ck]) if self.online_bayes else prior_all[ck]
            if self.online_bayes and m > 1 and requested is not None:
                for st_i in (0, 3, 7):
                    if st_i < mode_w.shape[1]:
                        rob_st = fut_r[:, st_i].copy() if st_i > 0 else None
                        pending_items.append((wid, st_i, mode_w[:, st_i, ck].copy(),
                                              mode_sig_all[:, st_i, ck].copy(), rob_st))
            if self.adaptive_metric and requested is not None:
                ep0 = (mode_w[:, 0, ck] * post_pi[None, :, None]).sum(axis=1)   # (count, 2)
                metric_items.append((wid, ep0.copy()))
            start_k = np.broadcast_to(c_now['xy'][ck][None, None, None], (count, 1, m, 2))
            knots_m = np.concatenate((start_k, mode_w[:, :, ck]), 1)
            knots_m = _clamp_to_walls(knots_m, geometry)
            frames_m = to_frames(knots_m, horizon)                          # (count, horizon, M, 2)
            all_ends[:, gi] = frames_m[:, -1, int(np.argmax(post_pi))]
            sig_frames_cur = None
            if use_mm:
                if self.adaptive_jepa:
                    u_dyn = float(np.clip((self._jepa_surprise.get(wid, 0.25) - 0.22) / 0.16, 0.0, 1.0))
                    u_ood = float(np.clip((self._sigreg_energy - 1.04) / 0.10, 0.0, 1.0))
                    eff_q = max(u_dyn, u_ood)
                elif self.adaptive_metric:
                    eff_q = float(np.clip((self._metric_err.get(wid, 0.20) - 0.15) / 0.20, 0.0, 1.0))
                else:
                    eff_q = self.quad_scale
                if eff_q > 0.05:
                    sig_knots = np.concatenate((np.zeros((count, 1, m), np.float64), mode_sig_all[:, :, ck]), axis=1)
                    sig_frames_cur = to_frames(sig_knots[..., None], horizon)[..., 0]
                    q_trajs, q_w = _expand_laplace_quadrature(
                        frames_m, sig_frames_cur, post_pi, xy, eff_q, geometry, quad_tau_s=self.quad_tau_s)
                    all_trajs.append(q_trajs)
                    all_weights.append(np.broadcast_to(q_w[None], (count, len(q_w))))
                    all_groups.append(np.full(len(q_w), gi, dtype=np.int32))
                else:
                    all_trajs.append(frames_m)
                    all_weights.append(np.broadcast_to(post_pi[None], (count, m)))
                    all_groups.append(np.full(m, gi, dtype=np.int32))
                if use_cmpc:
                    c_frames_m.append(frames_m)
                    c_sig_frames.append(sig_frames_cur)
                    c_post_pi.append(post_pi.copy())
                    c_near_rows.append(near_per_slot[:, ck])
            else:
                exp_f = (frames_m * post_pi[None, None, :, None]).sum(axis=2, keepdims=True)
                all_trajs.append(exp_f)
                all_weights.append(np.ones((count, 1), dtype=np.float64))
                all_groups.append(np.array([gi], dtype=np.int32))

        if pending_items and requested is not None:
            self._pending_plan = (np.asarray(requested[:, 0], np.float32).copy(),
                                  self.frame, pending_items)
        if self.adaptive_jepa and exp_lat0 is not None and jepa_wid_ck and requested is not None:
            self._pending_jepa = (np.asarray(requested[:, 0], np.float32).copy(),
                                  self.frame + STEP_FRAMES - 1, orig.detach(), h0.detach(),
                                  exp_lat0.detach(), jepa_wid_ck)
        if self.adaptive_metric and metric_items and requested is not None:
            self._pending_metric = (np.asarray(requested[:, 0], np.float32).copy(),
                                    self.frame + STEP_FRAMES - 1, metric_items)

        walkers_out = np.concatenate(all_trajs, axis=2)
        if use_mm:
            self.weights = np.concatenate(all_weights, axis=1)
            self.groups = np.concatenate(all_groups, axis=0)
            self.ends = all_ends
            self.contingency_info = (dict(
                tb=self.contingency_tb, frames_m=c_frames_m, sig_frames=c_sig_frames, post_pi=c_post_pi,
                quad_scale=self.quad_scale, quad_tau_s=self.quad_tau_s, prefix_safe=self.prefix_safe,
                near=np.stack(c_near_rows, axis=0) if c_near_rows else np.zeros((0, count), dtype=bool),
            ) if use_cmpc else None)
        else:
            self.weights = None; self.groups = None; self.ends = None; self.contingency_info = None
        return walkers_out


# Val-calibrated empirical per-step Laplace scale b(h) = 0.5 * E[|dx| + |dy|] for Paper 1 Geom-only s1
# measured on `outputs/go2_lifted/cache/val_branches.npz` (steps 0..7 = 0.4..3.2 s; linear slope ~0.0203 m/step).
P1_GEOM_VAL_LAPLACE_B = np.array([0.0690, 0.0869, 0.1074, 0.1283, 0.1492, 0.1706, 0.1913, 0.2114], dtype=np.float64)


class LiftedResidualQuadPlannerModel:
    """Baseline control: Paper 1 deterministic `LiftedPlannerModel` wrapped with identical 3-point closing-axis
    quadrature using horizon-binned empirical Laplace residual scales calibrated strictly on `val`."""
    takes_tapes = True

    def __init__(self, path, quad_c: float = 2.0, interaction_mode='normal', device=None):
        from go2nav.planning.lifted_model import LiftedPlannerModel
        self.base = LiftedPlannerModel(path, interaction_mode=interaction_mode, device=device)
        self.quad_c = float(quad_c)
        self.weights = None
        self.groups = None
        self.ends = None

    def bind(self, fields):
        self.base.bind(fields)

    def observe(self, t, scan, xy, yaw, geometry):
        self.base.observe(t, scan, xy, yaw, geometry)

    def record(self, requested):
        self.base.record(requested)

    @torch.no_grad()
    def walkers(self, snapshot, xy, yaw, frames, geometry=None, requested=None):
        out = self.base.walkers(snapshot, xy, yaw, frames, geometry=geometry, requested=requested)  # (K, T, S, 2)
        count, horizon, s_n, _ = out.shape
        present = np.isfinite(out[0, 0]).all(-1) & (np.abs(out[0, 0, :, 0]) < 1e3)
        idx = np.flatnonzero(present)
        if not len(idx) or self.quad_c <= 0.0:
            self.weights = None; self.groups = None; self.ends = None
            return out
        steps = -(-horizon // STEP_FRAMES)
        # Extrapolate val per-step Laplace scale b(h) linearly past 3.2 s, capped at 0.50 m (matching IB-JEPA max_sigma_m)
        b_steps = np.zeros(steps, dtype=np.float64)
        for s_i in range(steps):
            if s_i < len(P1_GEOM_VAL_LAPLACE_B):
                b_steps[s_i] = P1_GEOM_VAL_LAPLACE_B[s_i]
            else:
                b_steps[s_i] = min(0.50, P1_GEOM_VAL_LAPLACE_B[-1] + 0.0203 * (s_i - len(P1_GEOM_VAL_LAPLACE_B) + 1))
        sig_knots = np.concatenate((np.zeros((1, 1, 1), np.float64), b_steps[None, :, None]), axis=1)
        sig_frames = np.broadcast_to(to_frames(sig_knots[..., None], horizon)[..., 0], (count, horizon, 1))
        qscale = self.quad_c / math.sqrt(2.0)
        pi_one = np.array([1.0], dtype=np.float64)

        all_trajs, all_weights, all_groups = [], [], []
        all_ends = np.full((count, len(idx), 2), FAR, dtype=np.float64)
        for gi, k in enumerate(idx):
            f_k = out[:, :, k:k + 1]                                        # (K, T, 1, 2)
            all_ends[:, gi] = f_k[:, -1, 0]
            q_t, q_w = _expand_laplace_quadrature(f_k, sig_frames, pi_one, xy, qscale, geometry)
            all_trajs.append(q_t)
            all_weights.append(np.broadcast_to(q_w[None], (count, len(q_w))))
            all_groups.append(np.full(len(q_w), gi, dtype=np.int32))
        self.weights = np.concatenate(all_weights, axis=1)
        self.groups = np.concatenate(all_groups, axis=0)
        self.ends = all_ends
        return np.concatenate(all_trajs, axis=2)


class LiftedEnsemblePlannerModel:
    """Deep-ensemble baseline of deterministic Paper 1 `LiftedPlannerModel` checkpoints.

    Rolls out all `E` ensemble members independently per walker (sharing a single onboard
    ring tracker and slot assignment) and passes their `E` futures with uniform weights `1/E`
    into the frozen `sampling.py:expected_costs` rule.
    """
    takes_tapes = True

    def __init__(self, paths, interaction_mode='normal', device=None):
        from go2nav.planning.lifted_model import LiftedPlannerModel
        path_list = [p.strip() for p in paths.split(',') if p.strip()] if isinstance(paths, str) else list(paths)
        if len(path_list) < 2:
            raise ValueError('LiftedEnsemblePlannerModel requires at least 2 checkpoint paths')
        self.members = [LiftedPlannerModel(p, interaction_mode=interaction_mode, device=device) for p in path_list]
        self.tracker = self.members[0].tracker
        self.weights = None
        self.groups = None
        self.ends = None

    def bind(self, fields):
        for m in self.members:
            m.bind(fields)

    def observe(self, t, scan, xy, yaw, geometry):
        for m in self.members:
            m.observe(t, scan, xy, yaw, geometry)

    def record(self, requested):
        for m in self.members:
            m.record(requested)

    @torch.no_grad()
    def walkers(self, snapshot, xy, yaw, frames, geometry=None, requested=None):
        outs = [m.walkers(snapshot, xy, yaw, frames, geometry=geometry, requested=requested) for m in self.members]
        count, horizon, s_n, _ = outs[0].shape
        present = np.isfinite(outs[0][0, 0]).all(-1) & (np.abs(outs[0][0, 0, :, 0]) < 1e3)
        idx = np.flatnonzero(present)
        if not len(idx):
            self.weights = None; self.groups = None; self.ends = None
            return outs[0]
        n_e = len(outs)
        w_u = np.full((count, n_e), 1.0 / n_e, dtype=np.float64)
        all_trajs, all_weights, all_groups = [], [], []
        all_ends = np.full((count, len(idx), 2), FAR, dtype=np.float64)
        for gi, k in enumerate(idx):
            stack_k = np.stack([o[:, :, k] for o in outs], axis=2)          # (K, T, E, 2)
            all_ends[:, gi] = stack_k[:, -1].mean(axis=1)
            all_trajs.append(stack_k)
            all_weights.append(w_u)
            all_groups.append(np.full(n_e, gi, dtype=np.int32))
        self.weights = np.concatenate(all_weights, axis=1)
        self.groups = np.concatenate(all_groups, axis=0)
        self.ends = all_ends
        return np.concatenate(all_trajs, axis=2)

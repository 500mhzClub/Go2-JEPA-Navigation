"""Zero-Map, Zero-Grid, Zero-Heuristic Episodic Latent-Memory Spatial H-JEPA Planner (`elm_hjepa:`).

Strictly onboard sensors + robot odometry + `(target_xy)` goal coordinates:
- **ZERO prior floorplan** (never receives `world.geometry` or `Fields`),
- **ZERO occupancy grid & ZERO raycasting**,
- **ZERO hand-coded frontier heuristics** (no frontier stubs, cooldowns, stall counters, or subgoals!),
- **ZERO `(x, y)` walker labels even in the readout**: total obstacle clearance `min(wall, walker)`
  is predicted strictly by frozen Spatial H-JEPA (`L1` 0.4..3.2 s + `L2` 1.6..6.4 s) + 100%
  self-supervised raw-LiDAR readout (`readouts_total.pt`),
- Global belief-state cost-to-go `V_theta(M_t, q, g)` is predicted directly by the trained
  `EpisodicLatentMemoryValue` Transformer over the mission's sequence of frozen H-JEPA latents
  `M_t = {(z_1(tau_i), pose(tau_i))}`.

Model spec format:
    `elm_hjepa:<world.pt>|<readouts_total.pt>|<elm.pt>`
    `elm_hjepa_nomem:<world.pt>|<readouts_total.pt>|<elm.pt>`       (causal ablation: current frame only)
    `elm_hjepa_zeroact:<world.pt>|<readouts_total.pt>|<elm.pt>`     (causal ablation: zero future actions in H-JEPA)
"""
import math
import os
from pathlib import Path

import numpy as np
import torch

from go2nav.models.episodic_memory import EpisodicLatentMemoryValue, EpisodicMemoryConfig
from go2nav.planning.mapfree_hjepa import MapFreeHJEPAModel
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


class ELMHJEPAModel(MapFreeHJEPAModel):
    """Frozen Spatial H-JEPA (`total_risk`) + trained `EpisodicLatentMemoryValue` (`belief_value`)."""

    def __init__(self, spec: str, mode: str = 'normal', nomem: bool = False,
                 chunk: int = 64, device: str = None):
        parts = str(spec).split('|')
        if len(parts) != 3:
            raise ValueError(f'elm_hjepa spec must be "world.pt|readouts_total.pt|elm.pt", got: {spec}')
        world_path, readouts_path, elm_path = parts
        super().__init__(world_path, readouts_path=readouts_path, mode=mode, chunk=chunk, device=device)

        ckpt = torch.load(Path(elm_path), map_location='cpu', weights_only=False)
        self.elm_cfg = EpisodicMemoryConfig(**ckpt['config'])
        self.elm = EpisodicLatentMemoryValue(self.elm_cfg).to(self.device).eval()
        self.elm.load_state_dict(ckpt['model'])
        for p in self.elm.parameters():
            p.requires_grad_(False)

        self.nomem = bool(nomem)
        self.mem_z = []                                                # list of (36, 128) float16 GPU tensors
        self.mem_pose = []                                             # list of (3,) float32 [x, y, yaw]
        self.mem_t = []                                                # list of float32 timestamps (s)
        self._last_kf_xy = None
        self._last_kf_yaw = None
        self._last_kf_t = -999.0
        self._cur_t = 0.0

    @torch.no_grad()
    def observe(self, t, scan, xy, yaw, geometry=None):
        """Encode current raw LiDAR scan into frozen H-JEPA latent and update spatially deduplicated episodic memory."""
        super().observe(t, scan, xy, yaw, geometry=None)
        self._cur_t = float(t)
        self.frames_buf[-1]['t'] = float(t)
        xy_f = np.asarray(xy, dtype=np.float32)
        yaw_f = float(yaw)
        need_kf = (
            self._last_kf_xy is None
            or float(np.linalg.norm(xy_f - self._last_kf_xy)) >= 0.35
            or abs(wrap(yaw_f - self._last_kf_yaw)) >= math.radians(45.0)
        )
        if need_kf:
            z1_now = self.frames_buf[-1]['z1'].half()                  # (36, 128) fp16 on device
            pose_now = np.array([xy_f[0], xy_f[1], yaw_f], dtype=np.float32)
            # Refresh an existing keyframe in-place on close revisit so long missions don't duplicate poses
            if self.mem_pose:
                poses = np.asarray(self.mem_pose, dtype=np.float32)
                d_xy = np.linalg.norm(poses[:, :2] - xy_f[None], axis=-1)
                d_yaw = np.abs(((poses[:, 2] - yaw_f + math.pi) % (2.0 * math.pi)) - math.pi)
                same = np.where((d_xy < 0.25) & (d_yaw < math.radians(30.0)))[0]
                if len(same):
                    idx = int(same[d_xy[same].argmin()])
                    self.mem_z[idx] = z1_now
                    self.mem_pose[idx] = pose_now
                    self.mem_t[idx] = float(t)
                    self._last_kf_xy = xy_f.copy()
                    self._last_kf_yaw = yaw_f
                    self._last_kf_t = float(t)
                    return
            self.mem_z.append(z1_now)
            self.mem_pose.append(pose_now)
            self.mem_t.append(float(t))
            self._last_kf_xy = xy_f.copy()
            self._last_kf_yaw = yaw_f
            self._last_kf_t = float(t)

    @staticmethod
    def _select_spatial_indices(poses: np.ndarray, k: int) -> np.ndarray:
        """Select `k` spatially diverse keyframe indices via greedy farthest-point sampling, sorted chronologically."""
        n = len(poses)
        if n <= k:
            return np.arange(n, dtype=int)
        xy = poses[:, :2]
        selected = [0, n - 1] if k >= 2 else [n - 1]
        min_d2 = np.min(np.sum((xy[:, None, :] - xy[selected][None, :, :]) ** 2, axis=-1), axis=1)
        min_d2[selected] = -1.0
        while len(selected) < k:
            nxt = int(np.argmax(min_d2))
            selected.append(nxt)
            d2 = np.sum((xy - xy[nxt]) ** 2, axis=-1)
            min_d2 = np.minimum(min_d2, d2)
            min_d2[selected] = -1.0
        return np.sort(np.asarray(selected, dtype=int))

    @torch.no_grad()
    def belief_value(self, cur_xy: np.ndarray, cur_yaw: float, target_xy: np.ndarray, query_xy: np.ndarray,
                     cf_xy: np.ndarray = None, cf_yaw: np.ndarray = None, cf_z2: torch.Tensor = None):
        """Evaluate learned belief-state optimistic cost-to-go `V_theta(M_t, q, g)` for `query_xy (Q, 2)`.

        When `self.elm_cfg.use_dynamic_heads` is enabled and `(cf_xy, cf_yaw, cf_z2)` are provided,
        also returns `(dyn_excess_m, p_sealed)` from the counterfactual dynamic heads in a single memory encode pass.
        """
        cur_xy = np.asarray(cur_xy, dtype=np.float32)
        cur_yaw = float(cur_yaw)
        target_xy = np.asarray(target_xy, dtype=np.float32)
        query_xy = np.asarray(query_xy, dtype=np.float32)
        use_dyn = bool(self.elm_cfg.use_dynamic_heads)
        use_age = bool(self.elm_cfg.use_time_age)

        # Recent frames: 4 x 0.4 s temporal tail in v3 dynamic mode, or single live frame in v1/v2
        if use_age:
            rec_frames = [self._hist_frame(b) for b in (3, 2, 1, 0)]
            tail_z = [fr['z1'].half() for fr in rec_frames]
            tail_p = np.stack([fr['pose'] for fr in rec_frames], axis=0)
            tail_age = np.array([1.2, 0.8, 0.4, 0.0], dtype=np.float32)
        else:
            tail_z = [self.frames_buf[-1]['z1'].half()]
            tail_p = np.array([[cur_xy[0], cur_xy[1], cur_yaw]], dtype=np.float32)
            tail_age = np.zeros((1,), dtype=np.float32)
        n_tail = len(tail_z)

        if self.nomem or not self.mem_z:
            z_list = tail_z
            p_arr = tail_p
            age_arr = tail_age
        else:
            max_m = int(self.elm_cfg.max_mem)
            cap_sp = max(max_m - n_tail, 0)
            n_hist = len(self.mem_z)
            if n_hist <= cap_sp:
                z_list = self.mem_z + tail_z
                p_arr = np.concatenate((np.asarray(self.mem_pose, dtype=np.float32), tail_p), axis=0)
                sp_age = np.maximum(self._cur_t - np.asarray(self.mem_t, dtype=np.float32), 0.0)
                age_arr = np.concatenate((sp_age, tail_age), axis=0)
            else:
                poses_all = np.asarray(self.mem_pose, dtype=np.float32)
                pick = self._select_spatial_indices(poses_all, cap_sp)
                z_list = [self.mem_z[i] for i in pick] + tail_z
                p_arr = np.concatenate((poses_all[pick], tail_p), axis=0)
                sp_age = np.maximum(self._cur_t - np.asarray([self.mem_t[i] for i in pick], dtype=np.float32), 0.0)
                age_arr = np.concatenate((sp_age, tail_age), axis=0)

        k_len = len(z_list)
        mem_z = torch.stack(z_list, dim=0).unsqueeze(0).float()        # (1, K, 36, 128) on device

        c, s = math.cos(-cur_yaw), math.sin(-cur_yaw)
        dx, dy = p_arr[:, 0] - cur_xy[0], p_arr[:, 1] - cur_xy[1]
        m_xy = np.stack((c * dx - s * dy, s * dx + c * dy), axis=-1).astype(np.float32)
        m_yaw = (((p_arr[:, 2] - cur_yaw + math.pi) % (2.0 * math.pi)) - math.pi).astype(np.float32)
        m_rec = np.linspace(0.0, 1.0, k_len, dtype=np.float32) if k_len > 1 else np.ones((1,), dtype=np.float32)

        gdx, gdy = float(target_xy[0] - cur_xy[0]), float(target_xy[1] - cur_xy[1])
        g_xy = np.array([[c * gdx - s * gdy, s * gdx + c * gdy]], dtype=np.float32)

        qdx, qdy = query_xy[:, 0] - cur_xy[0], query_xy[:, 1] - cur_xy[1]
        q_xy = np.stack((c * qdx - s * qdy, s * qdx + c * qdy), axis=-1).astype(np.float32)

        mem_xy_t = torch.from_numpy(m_xy[None]).to(self.device)
        mem_yaw_t = torch.from_numpy(m_yaw[None]).to(self.device)
        mem_mask_t = torch.ones((1, k_len), dtype=torch.bool, device=self.device)
        mem_rec_t = torch.from_numpy(m_rec[None]).to(self.device)
        mem_age_t = torch.from_numpy(age_arr[None]).to(self.device) if use_age else None
        goal_xy_t = torch.from_numpy(g_xy).to(self.device)

        q_chunk = 2048
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == 'cuda'):
            mem_state = self.elm.encode_memory(
                mem_z, mem_xy_t, mem_yaw_t, mem_mask_t, goal_xy_t, mem_recency=mem_rec_t, mem_age_s=mem_age_t,
            )
            if len(q_xy) <= q_chunk:
                out = self.elm.decode_queries(mem_state, torch.from_numpy(q_xy[None]).to(self.device), goal_xy_t)
                val_m = out['value_m'][0].float().cpu().numpy()
                p_wall = torch.sigmoid(out['wall_logit'][0].float()).cpu().numpy()
            else:
                v_parts, pw_parts = [], []
                for j in range(0, len(q_xy), q_chunk):
                    qt = torch.from_numpy(q_xy[None, j:j + q_chunk]).to(self.device)
                    out = self.elm.decode_queries(mem_state, qt, goal_xy_t)
                    v_parts.append(out['value_m'][0].float().cpu().numpy())
                    pw_parts.append(torch.sigmoid(out['wall_logit'][0].float()).cpu().numpy())
                val_m = np.concatenate(v_parts, axis=0)
                p_wall = np.concatenate(pw_parts, axis=0)

            if use_dyn and cf_xy is not None and cf_z2 is not None:
                cf_xy_a = np.asarray(cf_xy, dtype=np.float32)
                cf_yaw_a = np.asarray(cf_yaw, dtype=np.float32)
                cdx, cdy = cf_xy_a[:, 0] - cur_xy[0], cf_xy_a[:, 1] - cur_xy[1]
                c_xy = np.stack((c * cdx - s * cdy, s * cdx + c * cdy), axis=-1).astype(np.float32)
                c_yaw = (((cf_yaw_a - cur_yaw + math.pi) % (2.0 * math.pi)) - math.pi).astype(np.float32)
                out_cf = self.elm.decode_queries(
                    mem_state,
                    torch.from_numpy(c_xy[None]).to(self.device),
                    goal_xy_t,
                    query_yaw=torch.from_numpy(c_yaw[None]).to(self.device),
                    query_z2=cf_z2.unsqueeze(0).to(self.device).float(),
                )
                dyn_excess = out_cf['dyn_excess_m'][0].float().cpu().numpy()
                p_sealed = torch.sigmoid(out_cf['sealed_logit'][0].float()).cpu().numpy()
                return val_m, p_wall, dyn_excess, p_sealed
        return val_m, p_wall


class ELMHJEPAPlanner:
    """Zero-map, zero-grid, zero-heuristic MPC planner powered by Spatial H-JEPA + `ELM-V`."""

    def __init__(self, *, horizon_s: float = 6.4, seed: int = 0, model: str = None,
                 max_speed: float = None, lateral: bool = True, arrive_m: float = ARRIVE_M):
        self.frames = int(round(horizon_s / FRAME_S))
        if isinstance(model, str):
            prefix, _, path = model.partition(':')
            mode = 'zero_act' if 'zeroact' in prefix else 'normal'
            nomem = 'nomem' in prefix
            self.model = ELMHJEPAModel(path, mode=mode, nomem=nomem)
        else:
            self.model = model
        self.speeds = SPEEDS if max_speed is None else tuple(v * max_speed / SPEEDS[0] for v in SPEEDS)
        self.max_speed = max_speed
        self.lateral = lateral
        self.arrive_m = arrive_m
        self.rng = np.random.default_rng(seed)
        self.walker_price = float(os.environ.get('GO2NAV_WALKER_PRICE', '300.0'))
        self.wall_steps = int(os.environ.get('GO2NAV_ELM_WALL_STEPS', '16'))
        self.wall_thresh = float(os.environ.get('GO2NAV_ELM_WALL_THRESH', '0.25'))
        self.wall_price = float(os.environ.get('GO2NAV_ELM_WALL_PRICE', '400.0'))
        self.sealed_price = float(os.environ.get('GO2NAV_SEALED_PRICE', '120.0'))
        self.previous = None
        self.target = None

    def _roll_bearing_tapes(self, snapshot, specs, target: np.ndarray) -> np.ndarray:
        """Simulate pure kinodynamic bearing / L-turn / goal-approach tapes `(bearing_or_None, wait_f, stop_f, turn_f, dy, back, speed)`."""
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
            off = target[None] - xy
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
                    appr[dist < self.arrive_m] = 0.0
                appr[dist < self.arrive_m / 2.0] = 0.0
                cmd = np.where(close[:, None], appr, cmd)

            cmd[(t < waits) | (t >= stop_at)] = 0.0
            requested[:, t] = cmd
            executed = limit(cmd, executed)
            xy, yaw = advance(xy, yaw, executed)
        return requested

    def proposals(self, snapshot, target: np.ndarray):
        """Generate `~96` pure, heuristic-free kinodynamic compass + L-turn + goal-approach + CEM proposals."""
        frames = self.frames
        s_fast, s_med = self.speeds[0], self.speeds[1]
        yaw0 = float(snapshot['yaw'])
        specs, names = [], []

        # 1. Hold (essential for yielding to walkers!)
        specs.append((yaw0, frames, frames, frames, 0.0, False, s_fast))
        names.append('hold')

        # 2. Direct target approach (forward & backing at 3 speeds + wait-then-go — needed for <4cm arrival!)
        for spd in self.speeds:
            for bk in (False, True):
                specs.append((None, 0, frames, frames, 0.0, bk, spd))
                names.append(f'goal{"_backing" if bk else ""}@{spd:g}')
        for w_s in (2.0, 4.0):
            wf = min(int(round(w_s / FRAME_S)), frames)
            specs.append((None, wf, frames, frames, 0.0, False, s_fast))
            names.append(f'goal_wait{w_s:g}')

        # 3. 12 uniform ego-frame compass headings (full drive + drive-then-stop at 2.4 s)
        df_short = min(int(round(2.4 / FRAME_S)), frames)
        for deg in range(-150, 181, 30):
            b = wrap(yaw0 + math.radians(deg))
            specs.append((b, 0, frames, frames, 0.0, False, s_fast))
            names.append(f'dir_{deg:+d}')
            specs.append((b, 0, df_short, frames, 0.0, False, s_fast))
            names.append(f'dir_{deg:+d}_stop')

        # 4. Cardinal backing + wait-then-go + 90-deg L-turns around corners
        wf_card = min(int(round(2.4 / FRAME_S)), frames)
        tf_turn = min(int(round(2.2 / FRAME_S)), frames)
        for deg in (0, 90, -90, 180):
            b = wrap(yaw0 + math.radians(deg))
            specs.append((b, 0, df_short, frames, 0.0, True, s_fast))
            names.append(f'back_{deg:+d}')
            specs.append((b, wf_card, frames, frames, 0.0, False, s_fast))
            names.append(f'wait_{deg:+d}')
            for dy, side in ((math.pi / 2.0, 'L'), (-math.pi / 2.0, 'R')):
                specs.append((b, 0, frames, tf_turn, dy, False, s_fast))
                names.append(f'lturn_{deg:+d}_{side}')

        # 4b. Full-horizon (6.4 s) backing + backing-into-side-bay kinodynamic primitives
        tf_back = min(int(round(2.4 / FRAME_S)), frames)
        for deg in (180, 150, -150):
            b = wrap(yaw0 + math.radians(deg))
            specs.append((b, 0, frames, frames, 0.0, True, s_fast))
            names.append(f'backfull_{deg:+d}')
        b180 = wrap(yaw0 + math.pi)
        for dy, side in ((math.pi / 2.0, 'L'), (-math.pi / 2.0, 'R')):
            specs.append((b180, 0, frames, tf_back, dy, True, s_fast))
            names.append(f'backlturn_{side}')

        # 5. Slow precision creep straight & ±90° (tight doorways)
        for deg in (0, 90, -90):
            b = wrap(yaw0 + math.radians(deg))
            specs.append((b, 0, frames, frames, 0.0, False, s_med))
            names.append(f'med_{deg:+d}')

        tapes = [self._roll_bearing_tapes(snapshot, specs, target)]

        # 6. Previous-plan warm start + 24 smooth Gaussian CEM perturbations
        bases = [tapes[0][1], tapes[0][9]]                             # goal@fast, dir_0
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
        """Unified expected-risk Bellman objective: H-JEPA total obstacle risk + learned `ELM-V` path wall & value."""
        count, frames = requested.shape[:2]
        xy, yaw = integrate(snapshot, requested)
        pb, ps, gp, hard_ref = self.model.total_risk(xy, yaw, start_xy=snapshot['xy'], start_yaw=float(snapshot['yaw']))

        # Query ELM-V along `wall_steps` waypoints (every ~0.4 s, <=0.18 m spacing) + optional v3 CF dynamic heads
        n_ws = max(1, min(self.wall_steps, frames))
        step_idx = np.linspace(max(frames // n_ws - 1, 0), frames - 1, n_ws).round().astype(int)
        step_idx[-1] = frames - 1
        pts_all = xy[:, step_idx].reshape(-1, 2)
        use_dyn = bool(getattr(getattr(self.model, 'elm_cfg', None), 'use_dynamic_heads', False)
                       and getattr(self.model, 'last_ro2_end', None) is not None)
        if use_dyn:
            v_all, pw_all, dyn_excess, p_sealed = self.model.belief_value(
                snapshot['xy'], float(snapshot['yaw']), target, pts_all,
                cf_xy=xy[:, -1], cf_yaw=yaw[:, -1], cf_z2=self.model.last_ro2_end,
            )
        else:
            v_all, pw_all = self.model.belief_value(snapshot['xy'], float(snapshot['yaw']), target, pts_all)
            dyn_excess = p_sealed = None
        v_end = v_all.reshape(count, n_ws)[:, -1]
        pw_grid = np.clip(pw_all.reshape(count, n_ws), 0.0, 1.0)
        p_wall = pw_grid[:, -1]

        # Expand waypoint remembered-wall probability over the full horizon so proposals cannot tunnel through walls
        pw_t = np.zeros((count, frames), dtype=np.float64)
        for m_i, fi in enumerate(step_idx):
            lo = 0 if m_i == 0 else (int(step_idx[m_i - 1]) + 1)
            pw_t[:, lo:int(fi) + 1] = pw_grid[:, m_i:m_i + 1]
        pw_eff = np.clip((pw_t - self.wall_thresh) / max(1.0 - self.wall_thresh, 1e-3), 0.0, 1.0)

        pb_c = np.clip(pb, 0.0, 1.0)
        ps_c = np.clip(ps, 0.0, 1.0)
        pb_comb = 1.0 - (1.0 - pb_c) * (1.0 - pw_eff)
        cum_breach = np.maximum.accumulate(pb_comb, axis=1)
        survive = 1.0 - cum_breach
        before = np.concatenate((np.ones((count, 1)), survive[:, :-1]), axis=1)
        breach_at = np.clip(before - survive, 0.0, 1.0)
        late = (2.0 - np.arange(frames) / frames)[None]
        price_t = np.where(hard_ref, 2000.0, np.where(pw_eff > 0.35, self.wall_price, self.walker_price))
        discard = (price_t * breach_at * late).sum(axis=1)

        away = np.linalg.norm(xy - target[None, None], axis=-1) > self.arrive_m
        time_c = (survive * away).sum(axis=1) * FRAME_S

        gap_soft = np.clip((SOFT_M - gp) / (SOFT_M - FLOOR_M), 0.0, 1.0)
        nearness = np.maximum(ps_c, gap_soft)
        soft_c = (survive * nearness).sum(axis=1) * FRAME_S * CLEARANCE_RATE

        # Blend smoothly to Euclidean arrival precision only when close AND not separated by a wall
        d_end = np.linalg.norm(xy[:, -1] - target[None], axis=-1)
        near_tgt = (d_end < 0.60) & (v_end < 1.20)
        terminal_m = np.where(near_tgt, d_end, v_end)
        clean = survive[:, -1]
        terminal = terminal_m / V_REF
        sealed_flag = np.zeros(count, bool)
        if use_dyn and p_sealed is not None:
            psl = np.clip(np.asarray(p_sealed, float), 0.0, 1.0)
            ex = np.clip(np.asarray(dyn_excess, float), 0.0, 8.0)
            terminal = terminal + clean * (ex / V_REF + self.sealed_price * psl)
            sealed_flag = (psl > 0.5) & (clean >= 0.5)

        # Exact danger-zone recovery tie-breaker ONLY below FLOOR_M + 4 cm (0.12 m)
        min_gp = gp.min(axis=1)
        escape_bonus = -20.0 * np.minimum(min_gp, FLOOR_M + 0.04)

        breached = clean < 0.5
        total = time_c + soft_c + terminal + discard + escape_bonus
        return total, dict(
            time=time_c, clearance=soft_c, progress=terminal,
            sealed=sealed_flag, breached=breached,
            minimum_clearance=min_gp, clean=clean, terminal=terminal,
            p_wall=p_wall, p_wall_max=pw_grid.max(axis=1),
        )

    def plan(self, snapshot, target):
        """Plan next `REPLAN_FRAMES` commands strictly with frozen H-JEPA + learned `ELM-V`."""
        target = np.asarray(target, float)
        if self.target is None or not np.array_equal(target, self.target):
            self.previous = None
            self.target = target.copy()
        requested, names = self.proposals(snapshot, target)
        total, terms = self.costs(snapshot, target, requested)
        k = int(total.argmin())
        self.previous = requested[k]
        return requested[k, :REPLAN_FRAMES].astype(np.float32), dict(
            chosen=names[k], cost=float(total[k]), proposals=len(names), sealed=False,
            breached=bool(terms['breached'][k]), all_breached=bool(terms['breached'].all()),
            **{key: float(terms[key][k]) for key in ('time', 'clearance', 'progress')},
        )

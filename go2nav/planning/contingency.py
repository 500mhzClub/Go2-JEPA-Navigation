"""2-Stage Contingency / Branch MPC (`CMPC`) exploiting Null-Reaction Mode 0 action-invariance.

Breaks the closed-loop multi-modal freezing deadlock without adding any new cost terms or tuning
weights:
  1. Shared trunk `[0, t_b)`: must remain safe against ALL intent modes (and their exact Laplace
     quadrature tails) simultaneously.
  2. Branching at `t_b`: after executing the trunk and observing walker response over `[0, t_b)`,
     each intent scenario `s` selects its cheapest physically feasible, `limit()`-continuous
     recourse suffix `r in R(x_k(t_b))` (`continue`, `brake_hold`, `reverse`, or `yield_cell`
     into a 1-hop safe cell):
         J_CMPC(k) = sum_s P(s) * min_{r in R(k)} J(k, r | s)
  3. Zero extra neural rollouts: because Null-Reaction Mode 0 satisfies `dp^(0) == 0` identically,
     Mode 0's trajectory is strictly invariant to the robot's recourse suffix `r`, so all bailout
     recourses are scored exactly against Mode 0 (with exact closing-axis Laplace quadrature
     recomputed along each recourse trajectory). Bailout recourses under reactive scenarios are
     scored conservatively against the worst case of Mode 0 and the nominal reactive rollout.

Every cost term (`FLOOR_M`, `SOFT_M`, `CLEARANCE_RATE`, `SEALED_S`, `walker_price`, `recover`,
`V_REF`) is identical to the frozen P22 `Planner.expected_costs` rule.
"""
import math

import numpy as np

from go2nav.planning.lifted_model import _clamp_to_walls
from go2nav.sim import kinematic as kin
from go2nav.sim import obstacles as moving

REVERSE_SHORT_FRAMES = 12   # 1.2 s step-back before holding
MAX_BRANCH_WALKERS = 3      # at most 2^3 = 8 joint null/reactive scenarios


def _prefix_executed(snapshot, requested, tb):
    """Exact executed command `(K, 3)` at frame `tb - 1` after `limit()` filtering."""
    from go2nav.planning.sampling import limit
    count = requested.shape[0]
    executed = np.tile(snapshot['executed'], (count, 1)).astype(float)
    for t in range(tb):
        executed = limit(requested[:, t], executed)
    return executed


def _integrate_const_suffix(xy0, yaw0, exec0, req_suf):
    """Integrate a suffix command sequence `(N, T_suf, 3)` from `(xy0, yaw0, exec0)` via `limit`+`advance`."""
    from go2nav.planning.sampling import advance, limit
    n, t_suf = req_suf.shape[:2]
    xy = xy0.copy()
    yaw = yaw0.copy()
    executed = exec0.copy()
    path = np.empty((n, t_suf, 2), dtype=np.float64)
    heading = np.empty((n, t_suf), dtype=np.float64)
    for t in range(t_suf):
        executed = limit(req_suf[:, t], executed)
        xy, yaw = advance(xy, yaw, executed)
        path[:, t], heading[:, t] = xy, yaw
    return path, heading


def _follow_cell_suffix(planner, xy0, yaw0, exec0, cell_fields, t_suf):
    """Steepest-descent `yield_cell` bailout (backing allowed, then hold) from `(xy0, yaw0, exec0)`.

    Args:
        xy0: `(K_c, 2)` robot position at `tb - 1`
        yaw0: `(K_c,)` robot yaw at `tb - 1`
        exec0: `(K_c, 3)` executed command at `tb - 1`
        cell_fields: `(C, H, W)` distance fields for `C` candidate 1-hop safe cells
        t_suf: number of suffix frames `T - tb`

    Returns:
        `(path, heading)` of shapes `(K_c, C, t_suf, 2)` and `(K_c, C, t_suf)`.
    """
    from go2nav.planning.sampling import (
        ALIGNED_RAD, ANGLES, AT_CELL_M, DIRECTIONS, REVERSE_M_S, RING_M, TURN_GAIN, advance, limit, wrap,
    )
    k_c = xy0.shape[0]
    n_c = cell_fields.shape[0]
    n = k_c * n_c
    xy = np.repeat(xy0, n_c, axis=0).astype(np.float64)
    yaw = np.repeat(yaw0, n_c, axis=0).astype(np.float64)
    executed = np.repeat(exec0, n_c, axis=0).astype(np.float64)
    f_idx = np.tile(np.arange(n_c, dtype=np.intp), k_c)
    rows = np.arange(n, dtype=np.intp)
    arrived = np.zeros(n, dtype=bool)
    fwd_speed = float(planner.speeds[0])
    rev_speed = float(min(REVERSE_M_S, planner.max_speed) if planner.max_speed is not None else REVERSE_M_S)
    max_shape = np.array(planner.fields.shape) - 1

    path = np.empty((n, t_suf, 2), dtype=np.float64)
    heading = np.empty((n, t_suf), dtype=np.float64)
    for t in range(t_suf):
        node = planner.fields.index(xy)
        here = np.full(n, np.inf)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                j = np.clip(node + (dx, dy), 0, max_shape)
                here = np.minimum(here, cell_fields[f_idx, j[:, 0], j[:, 1]])
        ring = planner.fields.index(xy[:, None] + RING_M * DIRECTIONS)
        values = cell_fields[f_idx[:, None], ring[..., 0], ring[..., 1]]
        best = values.argmin(1)
        descends = values[rows, best] < here
        arrived |= here < AT_CELL_M
        error = wrap(ANGLES[best] - yaw)
        back = np.abs(error) > 1.75
        turn = np.where(back, wrap(error - np.pi), error)
        aligned = np.abs(turn) < ALIGNED_RAD
        forward = np.where(back, -rev_speed, fwd_speed) * (np.cos(turn) ** 2) * aligned
        command = np.stack((forward, np.zeros(n), np.clip(TURN_GAIN * turn, -0.8, 0.8)), axis=1)
        command[arrived | (~descends) | (~np.isfinite(here))] = 0.0
        executed = limit(command, executed)
        xy, yaw = advance(xy, yaw, executed)
        path[:, t], heading[:, t] = xy, yaw
    return path.reshape(k_c, n_c, t_suf, 2), heading.reshape(k_c, n_c, t_suf)


def _build_recourses(planner, snapshot, xy_c, yaw_c, walls_c, exec_tb_c, tb, include_bailouts=True):
    """Build physically feasible recourse trajectories `(K_c, R, T, 2)`, `(K_c, R, T)`, walls `(K_c, R, T)`."""
    from go2nav.planning.sampling import REVERSE_M_S
    k_c, frames = xy_c.shape[:2]
    t_suf = frames - tb
    if not include_bailouts or t_suf <= 0:
        return xy_c[:, None], yaw_c[:, None], walls_c[:, None]

    xy0 = xy_c[:, tb - 1]
    yaw0 = yaw_c[:, tb - 1]
    rev_speed = float(min(REVERSE_M_S, planner.max_speed) if planner.max_speed is not None else REVERSE_M_S)

    # r=0: continue original suffix
    suf_xy_list = [xy_c[:, tb:]]
    suf_yaw_list = [yaw_c[:, tb:]]

    # r=1: brake & hold; r=2: reverse 1.2s & hold; r=3: reverse full suffix
    req_hold = np.zeros((k_c, t_suf, 3), dtype=np.float64)
    req_rev_short = np.zeros((k_c, t_suf, 3), dtype=np.float64)
    req_rev_short[:, :min(REVERSE_SHORT_FRAMES, t_suf), 0] = -rev_speed
    req_rev_full = np.zeros((k_c, t_suf, 3), dtype=np.float64)
    req_rev_full[:, :, 0] = -rev_speed
    req_cat = np.concatenate((req_hold, req_rev_short, req_rev_full), axis=0)
    xy_cat, yaw_cat = _integrate_const_suffix(
        np.tile(xy0, (3, 1)), np.tile(yaw0, 3), np.tile(exec_tb_c, (3, 1)), req_cat,
    )
    for idx in range(3):
        sl = slice(idx * k_c, (idx + 1) * k_c)
        suf_xy_list.append(xy_cat[sl])
        suf_yaw_list.append(yaw_cat[sl])

    # r=4..: 1-hop safe yield cells (current cell + immediate 1-hop neighbors, backing allowed)
    if planner.use_cells and planner.cells:
        here = min(planner.cells, key=lambda c: float(np.linalg.norm(planner.cells[c] - snapshot['xy'])))
        hops = moving.hops_from(planner.geometry.neighbours, here)
        bail_cells = sorted(c for c, h in hops.items() if h <= 1)
        if bail_cells:
            cell_fields = np.stack([planner.fields.static(planner.cells[c]) for c in bail_cells], axis=0)
            c_xy, c_yaw = _follow_cell_suffix(planner, xy0, yaw0, exec_tb_c, cell_fields, t_suf)
            for ci in range(len(bail_cells)):
                suf_xy_list.append(c_xy[:, ci])
                suf_yaw_list.append(c_yaw[:, ci])

    n_r = len(suf_xy_list)
    suf_xy = np.stack(suf_xy_list, axis=1)      # (K_c, R, t_suf, 2)
    suf_yaw = np.stack(suf_yaw_list, axis=1)    # (K_c, R, t_suf)

    # Full trajectories share the EXACT prefix `[0, tb)`
    xy_all = np.concatenate((np.broadcast_to(xy_c[:, None, :tb], (k_c, n_r, tb, 2)), suf_xy), axis=2)
    yaw_all = np.concatenate((np.broadcast_to(yaw_c[:, None, :tb], (k_c, n_r, tb)), suf_yaw), axis=2)

    # Wall clearance on the new bailout suffixes (r >= 1); reuse exact `walls_c` on `[0, tb)` and `r=0`
    walls_all = np.empty((k_c, n_r, frames), dtype=np.float64)
    walls_all[:, :, :tb] = walls_c[:, None, :tb]
    walls_all[:, 0, tb:] = walls_c[:, tb:]
    if n_r > 1:
        b_xy = suf_xy[:, 1:].reshape(-1, t_suf, 2)
        b_yaw = suf_yaw[:, 1:].reshape(-1, t_suf)
        b_walls = planner.fields.wall_clearance(kin.body_points(b_xy, b_yaw)).min(-1)
        walls_all[:, 1:, tb:] = b_walls.reshape(k_c, n_r - 1, t_suf)
    return xy_all, yaw_all, walls_all


def _clamp_to_walls_fast(knots, fields):
    """Fast O(1) grid-lookup wall clamp matching `_clamp_to_walls` on `(N, T, M, 2)`."""
    fut = knots[:, 1:]
    free = fields.wall_clearance(fut) >= moving.RADIUS_M
    reached = np.minimum.accumulate(free, 1)
    last_idx = reached.sum(1)
    k_n, steps, s_n, _ = fut.shape
    stopped = knots[np.arange(k_n)[:, None], last_idx, np.arange(s_n)[None]]
    clamped_fut = np.where(reached[..., None], fut, stopped[:, None])
    return np.concatenate((knots[:, :1], clamped_fut), 1)


def _mode_survival_and_soft(mu, sig, weights_m, xy_rob, yaw_rob, floor_m, quad_scale, quad_tau_s, geometry,
                            tb_decay_start=0, fields=None):
    """Exact survival `(N, T)` and expected soft nearness `(N, T)` for one walker under modes `mu`.

    Args:
        mu: `(N_or_1, T, M_sub, 2)` wall-clamped mode means
        sig: `(N_or_1, T, M_sub)` Laplace scales, or `None` if `quad_scale <= 0`
        weights_m: `(M_sub,)` normalized mode weights summing to 1.0
        xy_rob: `(N, T, 2)` robot positions
        yaw_rob: `(N, T)` robot headings
        floor_m: scalar floor clearance (already includes `recover` adjustment for this walker)
        tb_decay_start: frame index where receding-horizon quadrature decay begins (keeps full
            exact Laplace variance across the commitment trunk `[0, tb_decay_start)`).
    """
    from go2nav.planning.sampling import FLOOR_M, SOFT_M
    n, frames = xy_rob.shape[:2]
    m_sub = mu.shape[2]
    w_m = np.asarray(weights_m, dtype=np.float64)
    w_sum = float(w_m.sum())
    w_m = w_m / w_sum if w_sum > 1e-12 else np.full(m_sub, 1.0 / m_sub, dtype=np.float64)

    if quad_scale > 0.0 and sig is not None:
        c = float(quad_scale) * math.sqrt(2.0)
        if quad_tau_s is not None and quad_tau_s > 0.0:
            t_s = np.maximum(0.0, (np.arange(frames, dtype=np.float64) - float(tb_decay_start)) * 0.1)
            decay = np.exp(-t_s / float(quad_tau_s))[None, :, None, None]
        else:
            decay = 1.0
        d = xy_rob[:, :, None, :] - mu                                      # (N, T, M_sub, 2)
        nrm = np.linalg.norm(d, axis=-1, keepdims=True)
        u = np.where(nrm > 1e-4, d / np.maximum(nrm, 1e-4), 0.0)
        delta = (c * decay * sig[..., None]) * u                            # (N, T, M_sub, 2)
        if fields is not None:
            f_close = _clamp_to_walls_fast(mu + delta, fields)
            f_open = _clamp_to_walls_fast(mu - delta, fields)
        else:
            f_close = _clamp_to_walls(mu + delta, geometry)
            f_open = _clamp_to_walls(mu - delta, geometry)
        pts = np.concatenate((np.broadcast_to(mu, (n, frames, m_sub, 2)), f_close, f_open), axis=2)
        w = np.concatenate((0.50 * w_m, 0.25 * w_m, 0.25 * w_m), axis=0)    # (3 * M_sub,)
    else:
        pts = mu
        w = w_m

    gaps = kin.rectangle_gap(pts, xy_rob[:, :, None], yaw_rob[:, :, None]) - moving.RADIUS_M  # (N, T, J)
    hits = np.maximum.accumulate(gaps < floor_m, axis=1)
    softs = np.clip((SOFT_M - gaps) / (SOFT_M - FLOOR_M), 0.0, 1.0)
    surv = 1.0 - np.clip((w[None, None, :] * hits).sum(axis=-1), 0.0, 1.0)  # (N, T)
    near = (w[None, None, :] * softs).sum(axis=-1)                          # (N, T)
    min_gap = gaps.min(axis=-1)                                             # (N, T)
    return surv, near, min_gap


def contingency_costs(planner, snapshot, target, requested, xy, yaw, walls, walkers, weights, groups, info,
                      include_bailouts=True):
    """2-Stage Contingency MPC cost over candidate trunks using exact frozen P22 cost terms.

    Returns `(total, terms)` with the exact same structure as `Planner.expected_costs`.
    """
    from go2nav.planning.sampling import (
        CLEARANCE_RATE, DISCARD, FLOOR_M, FRAME_S, SEALED_S, SOFT_M, V_REF,
    )
    frames_m_list = info.get('frames_m', [])
    n_pres = len(frames_m_list)
    if n_pres == 0:
        return planner.expected_costs(snapshot, target, xy, yaw, walls, walkers, weights, groups)

    count, frames = xy.shape[:2]
    tb = max(1, min(int(info.get('tb', 8)), frames - 1))
    quad_scale = float(info.get('quad_scale', 0.0))
    quad_tau_s = info.get('quad_tau_s', None)
    sig_list = info.get('sig_frames', [None] * n_pres)
    post_pi_list = info.get('post_pi', [])
    near_mat = info.get('near', None)  # (n_pres, count) bool

    # Only branch on trunks that survive walls through `[0, tb)`
    wall_breach = walls < FLOOR_M
    wall_first_all = np.where(wall_breach.any(1), wall_breach.argmax(1), frames)
    cand_mask = wall_first_all >= tb
    cand_idx = np.flatnonzero(cand_mask)
    if len(cand_idx) == 0:
        return planner.expected_costs(snapshot, target, xy, yaw, walls, walkers, weights, groups)
    non_cand = np.flatnonzero(~cand_mask)

    k_c = len(cand_idx)
    exec_tb = _prefix_executed(snapshot, requested[cand_idx], tb)
    xy_all, yaw_all, walls_all = _build_recourses(
        planner, snapshot, xy[cand_idx], yaw[cand_idx], walls[cand_idx], exec_tb, tb,
        include_bailouts=include_bailouts,
    )
    n_r = xy_all.shape[1]
    n_flat = k_c * n_r
    xy_flat = xy_all.reshape(n_flat, frames, 2)
    yaw_flat = yaw_all.reshape(n_flat, frames)

    # Identify active/interacting walkers (whose reactive modes actually differ from Mode 0 on at least
    # one candidate trunk). Non-interacting walkers are pure passive Mode 0 everywhere.
    active = []
    for g in range(n_pres):
        p_pi = post_pi_list[g]
        has_react = len(p_pi) > 1 and float(p_pi[1:].sum()) > 1e-4 and float(p_pi[0]) < 1.0 - 1e-4
        if not has_react:
            continue
        is_near = True if near_mat is None else bool(near_mat[g, cand_idx].any())
        if not is_near:
            continue
        # Score by closest approach to current robot pose for capping to MAX_BRANCH_WALKERS
        dist_now = float(np.linalg.norm(frames_m_list[g][0, 0, 0] - snapshot['xy']))
        active.append((dist_now, g))
    active.sort(key=lambda x: x[0])
    active_g = [g for _, g in active[:MAX_BRANCH_WALKERS]]
    active_set = set(active_g)
    passive_g = [g for g in range(n_pres) if g not in active_set]

    # Per-walker recover floor (exact match with expected_costs lines 472-476)
    floors = []
    for g in range(n_pres):
        if planner.recover:
            w0 = frames_m_list[g][0, 0, 0]  # (2,) walker position at t=0
            now_gap = float(kin.rectangle_gap(w0[None], snapshot['xy'], snapshot['yaw'])[0]) - moving.RADIUS_M
            floors.append(min(FLOOR_M, now_gap - 0.005))
        else:
            floors.append(FLOOR_M)

    # Precompute exact Mode-0 survival & nearness for EVERY present walker across ALL (K_c, R)
    prefix_safe = bool(info.get('prefix_safe', False))
    tb_dec = tb if (quad_tau_s is not None and quad_tau_s > 0.0) else 0
    fast_fields = planner.fields if include_bailouts else None
    surv_null = {}
    near_null = {}
    mgap_null = {}
    for g in range(n_pres):
        mu0 = frames_m_list[g][0:1, :, 0:1, :]                        # (1, T, 1, 2) action-invariant!
        sig0 = None if sig_list[g] is None else np.repeat(sig_list[g][cand_idx, :, 0:1], n_r, axis=0)
        s0, n0, mg0 = _mode_survival_and_soft(
            mu0, sig0, np.array([1.0]), xy_flat, yaw_flat, floors[g],
            quad_scale, quad_tau_s, planner.geometry, tb_decay_start=tb_dec, fields=fast_fields,
        )
        surv_null[g] = s0.reshape(k_c, n_r, frames)
        near_null[g] = n0.reshape(k_c, n_r, frames)
        mgap_null[g] = mg0.reshape(k_c, n_r, frames)

    # Precompute exact reactive-mode survival & nearness for active walkers:
    # - For the primary (closest) active walker `g0`, keep EACH reactive mode `m = 1..M-1`
    #   SEPARATE so mutually exclusive left/right yields do not jointly block the corridor!
    # - For secondary active walkers `g1..`, group reactive modes `1..M-1` into one branch
    #   so total joint scenarios stays small (`<= M * 2^(MAX_BRANCH_WALKERS - 1) = 12`).
    # - For bailout suffixes `r > 0`, `[0, tb)` uses exact reactive survival and `[tb, T)`
    #   conservatively reverts to passive Mode 0 (when the robot retreats, walker stops yielding).
    surv_branch = {}   # (g, b_idx) -> (K_c, R, T)
    near_branch = {}
    mgap_branch = {}
    end_branch = {}    # (g, b_idx) -> (K_c, 2) or None (uses ends_null[g])
    branch_probs = {}  # g -> list of (b_idx, prob)
    xy_c = xy[cand_idx]
    yaw_c = yaw[cand_idx]

    for g in active_g:
        p_pi = post_pi_list[g]
        m_g = len(p_pi)
        surv_branch[(g, 0)] = surv_null[g]
        near_branch[(g, 0)] = near_null[g]
        mgap_branch[(g, 0)] = mgap_null[g]
        end_branch[(g, 0)] = None
        branches = [(0, float(p_pi[0]))]

        if g == active_g[0] and m_g > 2:
            # Individual branching for every reactive mode m = 1..M-1 on the primary walker
            mode_groups = [(m_i, [m_i], np.array([1.0]), float(p_pi[m_i])) for m_i in range(1, m_g)]
        else:
            w_r = p_pi[1:]
            mode_groups = [(1, list(range(1, m_g)), w_r, float(w_r.sum()))]

        for b_idx, m_indices, w_sub, prob_b in mode_groups:
            if prob_b <= 1e-12:
                continue
            mu_r = frames_m_list[g][cand_idx][:, :, m_indices, :]         # (K_c, T, M_sub, 2)
            sig_r = None if sig_list[g] is None else sig_list[g][cand_idx][:, :, m_indices]
            sr0, nr0, mgr0 = _mode_survival_and_soft(
                mu_r, sig_r, w_sub, xy_c, yaw_c, floors[g],
                quad_scale, quad_tau_s, planner.geometry, tb_decay_start=tb_dec, fields=fast_fields,
            )
            if prefix_safe:
                sr0 = np.minimum(sr0, np.minimum.accumulate(
                    np.concatenate((surv_null[g][:, 0, :tb], np.ones((k_c, frames - tb))), axis=1), axis=1))
                nr0[:, :tb] = np.maximum(nr0[:, :tb], near_null[g][:, 0, :tb])
                mgr0[:, :tb] = np.minimum(mgr0[:, :tb], mgap_null[g][:, 0, :tb])
            if n_r == 1:
                surv_branch[(g, b_idx)] = sr0[:, None, :]
                near_branch[(g, b_idx)] = nr0[:, None, :]
                mgap_branch[(g, b_idx)] = mgr0[:, None, :]
            else:
                sr = np.empty((k_c, n_r, frames), dtype=np.float64)
                nr = np.empty((k_c, n_r, frames), dtype=np.float64)
                mgr = np.empty((k_c, n_r, frames), dtype=np.float64)
                sr[:, 0, :] = sr0
                nr[:, 0, :] = nr0
                mgr[:, 0, :] = mgr0
                sr[:, 1:, :tb] = sr0[:, None, :tb]
                nr[:, 1:, :tb] = nr0[:, None, :tb]
                mgr[:, 1:, :tb] = mgr0[:, None, :tb]
                sr[:, 1:, tb:] = np.minimum(surv_null[g][:, 1:, tb:], sr0[:, None, tb - 1:tb])
                nr[:, 1:, tb:] = near_null[g][:, 1:, tb:]
                mgr[:, 1:, tb:] = mgap_null[g][:, 1:, tb:]
                surv_branch[(g, b_idx)] = sr
                near_branch[(g, b_idx)] = nr
                mgap_branch[(g, b_idx)] = mgr
            best_sub = m_indices[int(np.argmax(w_sub))]
            end_branch[(g, b_idx)] = frames_m_list[g][cand_idx, -1, best_sub]
            branches.append((b_idx, prob_b))
        branch_probs[g] = branches

    # Base survival / nearness from passive (non-branching) walkers
    base_surv = np.ones((k_c, n_r, frames), dtype=np.float64)
    base_near = np.zeros((k_c, n_r, frames), dtype=np.float64)
    base_mgap = np.full((k_c, n_r, frames), np.inf, dtype=np.float64)
    for g in passive_g:
        base_surv *= surv_null[g]
        base_near = np.maximum(base_near, near_null[g])
        base_mgap = np.minimum(base_mgap, mgap_null[g])

    # Common robot kinematics & wall terms for all (K_c, R)
    wall_b = walls_all < FLOOR_M
    wall_first = np.where(wall_b.any(2), wall_b.argmax(2), frames)    # (K_c, R)
    t_grid = np.arange(frames, dtype=np.int64)[None, None, :]
    before_wall = t_grid < wall_first[:, :, None]                     # (K_c, R, T)
    late = (2.0 - np.arange(frames, dtype=np.float64) / frames)[None, None, :]
    price = DISCARD if planner.walker_price is None else planner.walker_price
    breach_price = np.where(before_wall, price, DISCARD) * late       # (K_c, R, T)
    away = np.linalg.norm(xy_all - np.asarray(target, float)[None, None, None], axis=-1) > planner.arrive_m
    wall_soft = np.clip((SOFT_M - walls_all) / (SOFT_M - FLOOR_M), 0.0, 1.0)
    end_xy = xy_all[:, :, -1].reshape(-1, 2)                          # (K_c*R, 2)
    static_val = planner.fields.value(planner.fields.static(target), end_xy).reshape(k_c, n_r)
    static_fin = np.where(np.isfinite(static_val), static_val, 1e3)

    # Precompute all-null terminal field ONCE (Mode 0 is identical for all K_c and R!)
    ends_null = np.stack([frames_m_list[g][0, -1, 0] for g in range(n_pres)], axis=0)  # (n_pres, 2)
    field_cache = {}
    def _get_walker_field(ends_arr):
        key = tuple(np.round(ends_arr * 20.0).astype(np.int32).ravel().tolist())
        fld = field_cache.get(key)
        if fld is None:
            fld = planner.fields.with_walkers(target, ends_arr)
            field_cache[key] = fld
        return fld

    if planner.terminal == 'walkers':
        field_null = _get_walker_field(ends_null)
        aw_null = planner.fields.value(field_null, end_xy).reshape(k_c, n_r)
        sealed_null = ~np.isfinite(aw_null)
        aw_null = np.where(sealed_null, static_fin, aw_null)
    else:
        aw_null = static_fin
        sealed_null = np.zeros((k_c, n_r), dtype=bool)
    term_null = aw_null / V_REF + SEALED_S * sealed_null              # (K_c, R)

    # Enumerate joint scenarios over Cartesian product of active walkers' branches
    from itertools import product
    exp_total = np.zeros(k_c, dtype=np.float64)
    exp_time = np.zeros(k_c, dtype=np.float64)
    exp_soft = np.zeros(k_c, dtype=np.float64)
    exp_prog = np.zeros(k_c, dtype=np.float64)
    exp_clean = np.zeros(k_c, dtype=np.float64)
    exp_term = np.zeros(k_c, dtype=np.float64)
    exp_sealed = np.zeros(k_c, dtype=np.float64)
    min_clear_best = np.full(k_c, np.inf, dtype=np.float64)
    k_rows = np.arange(k_c, dtype=np.intp)

    scen_iter = product(*(branch_probs[g] for g in active_g)) if active_g else [()]
    for choice in scen_iter:
        prob = 1.0
        surv_s = base_surv.copy()
        near_s = base_near.copy()
        mgap_s = base_mgap.copy()
        has_any_react = False
        for g, (b_idx, p_b) in zip(active_g, choice):
            prob *= p_b
            surv_s *= surv_branch[(g, b_idx)]
            near_s = np.maximum(near_s, near_branch[(g, b_idx)])
            mgap_s = np.minimum(mgap_s, mgap_branch[(g, b_idx)])
            if b_idx != 0:
                has_any_react = True
        if prob <= 1e-12:
            continue

        survive = np.where(before_wall, surv_s, 0.0)                  # (K_c, R, T)
        before = np.concatenate((np.ones((k_c, n_r, 1), dtype=np.float64), survive[:, :, :-1]), axis=2)
        breach_at = before - survive
        discard = (breach_price * breach_at).sum(axis=2)              # (K_c, R)
        time_c = (survive * away).sum(axis=2) * FRAME_S               # (K_c, R)
        soft_c = (survive * np.maximum(wall_soft, near_s)).sum(axis=2) * FRAME_S * CLEARANCE_RATE

        # Terminal distance term: exact `with_walkers` for `r=0` when reactive walkers actually shifted
        # and `r=0` has non-trivial survival; conservative `term_null` for bailouts `r > 0`.
        term_s = term_null.copy()
        sealed_s = sealed_null.copy()
        clean = survive[:, :, -1]                                     # (K_c, R)
        if planner.terminal == 'walkers' and has_any_react:
            for ki in np.flatnonzero(clean[:, 0] > 1e-3):
                ends_k = ends_null.copy()
                shifted = False
                for g, (b_idx, _) in zip(active_g, choice):
                    eb = end_branch[(g, b_idx)]
                    if eb is not None:
                        ep = eb[ki]
                        if float(np.linalg.norm(ep - ends_null[g])) > 0.05:
                            ends_k[g] = ep
                            shifted = True
                if shifted:
                    val = float(planner.fields.value(_get_walker_field(ends_k), xy_all[ki, 0, -1:][0:1])[0])
                    is_sealed = not np.isfinite(val)
                    aw_k = static_fin[ki, 0] if is_sealed else val
                    term_s[ki, 0] = aw_k / V_REF + SEALED_S * is_sealed
                    sealed_s[ki, 0] = is_sealed

        prog_c = (1.0 - clean) * (static_fin / V_REF) + clean * term_s
        cost_s = time_c + soft_c + prog_c + discard                   # (K_c, R)

        best_r = cost_s.argmin(axis=1)                                # (K_c,)
        exp_total += prob * cost_s[k_rows, best_r]
        exp_time += prob * time_c[k_rows, best_r]
        exp_soft += prob * soft_c[k_rows, best_r]
        exp_prog += prob * prog_c[k_rows, best_r]
        exp_clean += prob * clean[k_rows, best_r]
        exp_term += prob * term_s[k_rows, best_r]
        exp_sealed += prob * sealed_s[k_rows, best_r].astype(np.float64)
        mc_s = np.minimum(walls_all[k_rows, best_r], mgap_s[k_rows, best_r]).min(axis=1)
        min_clear_best = np.minimum(min_clear_best, mc_s)

    total = np.empty(count, dtype=np.float64)
    terms = dict(
        time=np.empty(count, dtype=np.float64),
        clearance=np.empty(count, dtype=np.float64),
        progress=np.empty(count, dtype=np.float64),
        sealed=np.zeros(count, dtype=bool),
        breached=np.zeros(count, dtype=bool),
        minimum_clearance=np.empty(count, dtype=np.float64),
        clean=np.empty(count, dtype=np.float64),
        terminal=np.empty(count, dtype=np.float64),
    )
    if len(non_cand):
        ends_sub = getattr(planner.model, 'ends', None)
        ends_nc = None if ends_sub is None else ends_sub[non_cand]
        nc_tot, nc_terms = planner.expected_costs(
            snapshot, target, xy[non_cand], yaw[non_cand], walls[non_cand],
            walkers[non_cand], weights[non_cand], groups, ends=ends_nc,
        )
        total[non_cand] = nc_tot
        for key in terms:
            terms[key][non_cand] = nc_terms[key]
    total[cand_idx] = exp_total
    terms['time'][cand_idx] = exp_time
    terms['clearance'][cand_idx] = exp_soft
    terms['progress'][cand_idx] = exp_prog
    terms['clean'][cand_idx] = exp_clean
    terms['terminal'][cand_idx] = exp_term
    terms['breached'][cand_idx] = exp_clean < 0.5
    terms['sealed'][cand_idx] = (exp_sealed >= 0.5) & ~(exp_clean < 0.5)
    terms['minimum_clearance'][cand_idx] = min_clear_best
    return total, terms

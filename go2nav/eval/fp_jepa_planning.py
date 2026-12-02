"""Closed-Loop First-Person Interactive Planning Strictly from Frozen Pure-Latent JEPAs.

Zero VideoSAUR slots, zero objectness heads, zero size-distance calibration, zero 2-D ground-plane
lifting, and zero `(x, y)` world-model supervision!

Architecture:
1. Live first-person camera frames -> frozen DINOv2 ViT-S/14 (`8x8` pooled & standardized with
   `p100_train.npz` stats) -> **FROZEN JEPA encoder `z_t = E_theta(x_t)`**.
2. Lightweight **single-frame** frozen-latent safety readout `C_phi(z_t)` fitted STRICTLY on real
   encoded training frames `E_theta(x_train)` (NEVER trained on rollouts or counterfactual branches;
   NEVER backpropped into `E_theta` or `P_psi`!).
3. At test time on Paper 1's exact `fp_planning` interactive tasks (`seed_tag=114` dev; `seed_tag=116`
   strictly held-out final lock): CEM rolls out candidate action tapes purely in frozen JEPA latent
   space `z_hat_{t+1..t+H} = P_psi(z_hist, a_tape)` and evaluates `C_phi(z_hat_k)` along every tape.

Supports all `SpatialJEPA` rungs (`sj_0` Global LeWM, `sj_1` Frozen DINOv2, `sj_4` No-EMA/No-SIGReg,
`sj_3` Learned JEPA No-CF, `sj_2` SpatialJEPA+CF, `sj_5` Yaw-Geometric SpatialJEPA+CF) and `PanoJEPA`,
plus identical-weight causal ablations (`normal`, `zero_act`, `hold_z`, `blind`).
"""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from go2nav.data import reactive_balls as data
from go2nav.eval.fp_planning import (
    LIMIT,
    SPAN,
    drive_path,
    executed,
    frames_of,
    tasks,
)
from go2nav.eval.toy_planning import CLEARANCE_COST, CLEARANCE_PX, ELITES, ITERATIONS, REACHED_PX, SAMPLES, SEED
from go2nav.models.patch_world import pool
from go2nav.sim import first_person as fp
from go2nav.sim import reactive_balls as world_sim
from go2nav.training.pano_jepa import load_pano_jepa
from go2nav.training.spatial_jepa import load_spatial_jepa

SAFE_RADIUS_PX = CLEARANCE_PX + 2.5   # 10.0 px smooth early-warning radius (contact = 6.0 px, clearance = 7.5 px)
DANGER_PX = 10.0


def load_any_jepa(world_path: str, device: torch.device):
    """Load either a `SpatialJEPA` or `PanoJEPA` checkpoint strictly frozen."""
    st = torch.load(world_path, map_location='cpu', weights_only=False)
    cfg_dict = st['config']
    if 'pano_w' in cfg_dict:
        model, cfg = load_pano_jepa(world_path, device)
        kind = 'pano'
        grid = int(cfg.cam_w)
        n_tok = int(cfg.cam_h * cfg.cam_w)
    else:
        model, cfg = load_spatial_jepa(world_path, device)
        kind = 'spatial'
        grid = int(cfg.w)
        n_tok = int(cfg.tokens)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, cfg, kind, grid, n_tok


class FrozenClearanceReadout(nn.Module):
    """Lightweight single-frame safety readout `z_t -> (pen_hat, danger_logit, min_dist_hat)`.

    Uses 4 learned spatial attention-pooling queries when `n_tok > 1` (so up to 3 distinct obstacles
    and scene context can be read simultaneously) and a matched-width MLP for global latents (`n_tok=1`).
    """

    def __init__(self, n_tok: int, d_z: int, n_queries: int = 4, hidden: int = 128):
        super().__init__()
        self.n_tok = n_tok
        self.d_z = d_z
        if n_tok > 1:
            self.pos = nn.Parameter(torch.randn(1, n_tok, d_z) * 0.02)
            self.attn = nn.Linear(d_z, n_queries)
            in_d = d_z * (n_queries + 1)
        else:
            self.pos = None
            self.attn = None
            in_d = d_z
        self.net = nn.Sequential(
            nn.Linear(in_d, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 3),
        )

    def forward(self, z: torch.Tensor):
        """`z: (..., N, D_z)` -> `(pen_hat, danger_logit, min_dist_hat)` each `(...,)`."""
        orig_shape = z.shape[:-2]
        zf = z.reshape(-1, self.n_tok, self.d_z)
        if self.n_tok > 1:
            zp = zf + self.pos
            w = F.softmax(self.attn(zp), dim=1)                        # (M, N, Q)
            pooled = torch.einsum('mnq,mnd->mqd', w, zp).reshape(zf.shape[0], -1)
            feat = torch.cat((pooled, zf.mean(dim=1)), dim=-1)
        else:
            feat = zf[:, 0]
        out = self.net(feat).reshape(*orig_shape, 3)
        pen = F.softplus(out[..., 0])
        logit = out[..., 1]
        mdist = torch.sigmoid(out[..., 2]) * 32.0
        return pen, logit, mdist


def _auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    pos = labels > 0.5
    n_pos = int(pos.sum())
    n_neg = int((~pos).sum())
    if n_pos == 0 or n_neg == 0:
        return float('nan')
    order = np.argsort(scores)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(scores) + 1)
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def _frame_targets(active_ep, vis_ep, dist_ep):
    """Instantaneous visible-obstacle clearance violation, binary danger, and min distance."""
    act_1d = np.asarray(active_ep).reshape(1, -1)                      # (1, K)
    valid = act_1d & (vis_ep > 0.5)                                    # (T, K)
    pen = np.where(valid, np.maximum(0.0, SAFE_RADIUS_PX - dist_ep), 0.0).sum(axis=-1)
    d_mask = np.where(valid, dist_ep, 32.0)
    min_d = np.minimum(d_mask.min(axis=-1), 32.0)
    danger = (min_d < DANGER_PX).astype(np.float32)
    return pen.astype(np.float32), danger, min_d.astype(np.float32)


def fit_and_eval_readout(world, cfg, n_tok: int, train_cache: str, val_cache: str,
                         device: torch.device, epochs: int = 20, seed: int = 0):
    """Fit `FrozenClearanceReadout` strictly on REAL encoded train frames, then evaluate zero-shot
    on REAL val frames AND 1/4/8-step rolled-out val latents."""
    ct = np.load(train_cache)
    cv = np.load(val_cache)
    tr_feats, tr_eps_ids = ct['features'], ct['episodes']
    va_feats, va_acts, va_eps_ids = cv['features'], cv['actions'], cv['episodes']
    _, lab_tr, _ = data.load(str(ct['data']), str(ct['policy']), 'train', 't2', mmap=True)
    _, lab_va, _ = data.load(str(cv['data']), str(cv['policy']), 'val', 't2', mmap=True)

    tr_vis_all = np.asarray(lab_tr['visible'])
    tr_act_all = np.asarray(lab_tr['active'])
    tr_dist_all = np.asarray(lab_tr['distance'])
    va_vis_all = np.asarray(lab_va['visible'])
    va_act_all = np.asarray(lab_va['active'])
    va_dist_all = np.asarray(lab_va['distance'])

    # Encode every 2nd frame of all training episodes (~48k real frames) with FROZEN E_theta
    ts_tr = np.arange(0, tr_feats.shape[1], 2)
    z_list, pen_list, dng_list, md_list = [], [], [], []
    with torch.no_grad():
        for i in range(0, len(tr_feats), 16):
            xb = torch.from_numpy(tr_feats[i:i + 16, ts_tr].astype(np.float32)).to(device)
            zb = world.encode(xb, target=False).float().cpu()          # (B, T_s, N, D_z)
            z_list.append(zb.reshape(-1, zb.shape[-2], zb.shape[-1]))
            for j in range(i, min(i + 16, len(tr_feats))):
                ep = int(tr_eps_ids[j])
                p_j, dg_j, md_j = _frame_targets(
                    tr_act_all[ep][None], tr_vis_all[ep, ts_tr], tr_dist_all[ep, ts_tr])
                pen_list.append(p_j)
                dng_list.append(dg_j)
                md_list.append(md_j)

    Z_tr = torch.cat(z_list, dim=0).to(device)
    Y_pen = torch.from_numpy(np.concatenate(pen_list)).to(device)
    Y_dng = torch.from_numpy(np.concatenate(dng_list)).to(device)
    Y_md = torch.from_numpy(np.concatenate(md_list)).to(device)

    torch.manual_seed(seed)
    readout = FrozenClearanceReadout(n_tok, int(cfg.z_dim)).to(device)
    opt = torch.optim.AdamW(readout.parameters(), lr=2e-3, weight_decay=1e-4)
    pos_rate = float(Y_dng.mean().item())
    pos_w = torch.tensor([(1.0 - pos_rate) / max(pos_rate, 1e-3)], device=device).clamp(1.0, 8.0)

    bs = 512
    for _ in range(epochs):
        perm = torch.randperm(len(Z_tr), device=device)
        for j in range(0, len(Z_tr), bs):
            idx = perm[j:j + bs]
            pen_h, log_h, md_h = readout(Z_tr[idx])
            # Upweight near-contact danger frames so clearance peaks aren't smoothed out
            w = 1.0 + 4.0 * Y_dng[idx]
            l_pen = (w * F.smooth_l1_loss(pen_h, Y_pen[idx], reduction='none', beta=0.5)).mean()
            l_dng = F.binary_cross_entropy_with_logits(log_h, Y_dng[idx], pos_weight=pos_w)
            l_md = F.smooth_l1_loss(md_h / 32.0, Y_md[idx] / 32.0, beta=0.1)
            loss = l_pen + 0.5 * l_dng + 2.0 * l_md
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    readout.eval()
    for p in readout.parameters():
        p.requires_grad_(False)

    # Zero-shot evaluation on REAL val frames AND 1/4/8-step ROLLED-OUT val latents
    horizons = (1, 4, 8)
    n_h = int(cfg.history)
    r_pen_p, r_pen_t, r_log_p, r_dng_t = [], [], [], []
    ro_pen_p = {k: [] for k in horizons}
    ro_pen_t = {k: [] for k in horizons}
    ro_log_p = {k: [] for k in horizons}
    ro_dng_t = {k: [] for k in horizons}

    with torch.no_grad():
        for i in range(len(va_feats)):
            ep = int(va_eps_ids[i])
            z_ep = world.encode(torch.from_numpy(va_feats[i].astype(np.float32))[None].to(device), target=False)[0].float()
            acts_ep = torch.from_numpy(va_acts[i].astype(np.float32)).to(device)
            p_all, dg_all, _ = _frame_targets(va_act_all[ep][None], va_vis_all[ep], va_dist_all[ep])

            ts = np.arange(n_h, len(z_ep) - max(horizons), 4)
            ph, lh, _ = readout(z_ep[ts])
            r_pen_p.append(ph.cpu().numpy())
            r_pen_t.append(p_all[ts])
            r_log_p.append(lh.cpu().numpy())
            r_dng_t.append(dg_all[ts])

            hz = torch.stack([z_ep[t - n_h + 1:t + 1] for t in ts])
            ha = torch.stack([acts_ep[t - n_h + 1:t + max(horizons)] for t in ts])
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=device.type == 'cuda'):
                ro = world.rollout_latent(hz, ha, max(horizons)).float()
            for k in horizons:
                pk, lk, _ = readout(ro[:, k - 1])
                tk = ts + k
                ro_pen_p[k].append(pk.cpu().numpy())
                ro_pen_t[k].append(p_all[tk])
                ro_log_p[k].append(lk.cpu().numpy())
                ro_dng_t[k].append(dg_all[tk])

    def _r2(pred, tgt):
        pred, tgt = np.concatenate(pred), np.concatenate(tgt)
        return round(float(1.0 - np.mean((pred - tgt) ** 2) / max(np.var(tgt), 1e-8)), 4)

    metrics = dict(
        train_pos_rate=round(pos_rate, 4),
        real_danger_auroc=round(_auroc(np.concatenate(r_log_p), np.concatenate(r_dng_t)), 4),
        real_pen_r2=_r2(r_pen_p, r_pen_t),
        roll_danger_auroc={
            str(k): round(_auroc(np.concatenate(ro_log_p[k]), np.concatenate(ro_dng_t[k])), 4)
            for k in horizons
        },
        roll_pen_r2={str(k): _r2(ro_pen_p[k], ro_pen_t[k]) for k in horizons},
    )
    return readout, metrics


class PureJEPAPerceiver:
    """Pure visual DINOv2 -> Frozen JEPA encoder `E_theta` perceiver (ZERO slots, ZERO lifting!)."""

    def __init__(self, world, stats_cache: str, grid: int, device: torch.device):
        from go2nav.data.first_person_features import load_encoder
        self.world = world
        self.grid = grid
        self.device = device
        self.encoder = load_encoder(device)
        st = np.load(stats_cache)
        self.mean = torch.from_numpy(st['mean'].astype(np.float32)).to(device)
        self.spread = torch.from_numpy(st['spread'].astype(np.float32)).to(device)
        self.z_hist = []

    def reset(self):
        self.z_hist = []

    @torch.no_grad()
    def observe(self, frames: np.ndarray):
        from go2nav.data.first_person_features import encode
        toks = encode(self.encoder, frames, self.device)               # (N, 256, 384) fp16/fp32
        p_toks = pool(toks.astype(np.float32), self.grid) if self.grid != 16 else toks.astype(np.float32)
        x = (torch.from_numpy(p_toks).to(self.device) - self.mean) / self.spread
        z = self.world.encode(x[:, None], target=False)[:, 0].float()  # (N, tokens, z_dim)
        self.z_hist.append(z)

    def last(self, k: int) -> torch.Tensor:
        s = self.z_hist[-k:]
        return torch.stack([s[0]] * (k - len(s)) + s, dim=1)           # (N, k, tokens, z_dim)


def plan_jepa_cem(cost_fn, moment, goal, rng, horizon: int, active=None,
                  samples: int = SAMPLES, iterations: int = ITERATIONS, elites: int = ELITES):
    """Exact `fp_planning.plan` CEM loop generalized to arbitrary per-tape cost function `cost_fn(moment, tapes)`."""
    n = len(goal)
    if active is None:
        idx = None
        m_act, g_act, m_n = moment, goal, n
    else:
        idx = np.flatnonzero(active)
        if not len(idx):
            rng.normal(size=(iterations, n, samples, horizon, 3))
            return np.zeros((n, 3))
        m_act = dict(agent=moment['agent'][idx], heading=moment['heading'][idx], idx=idx)
        g_act, m_n = goal[idx], len(idx)

    to = g_act - m_act['agent']
    bearing = np.arctan2(to[:, 1], to[:, 0]) - m_act['heading']
    bearing = (bearing + np.pi) % (2 * np.pi) - np.pi
    mean = np.zeros((m_n, horizon, 3))
    mean[..., 0] = SPAN[0]
    mean[..., 2] = np.clip(bearing, -fp.TURN, fp.TURN)[:, None]
    std = np.broadcast_to(SPAN / 2, (m_n, horizon, 3)).copy()
    best, best_cost = mean.copy(), np.full(m_n, np.inf)

    for _ in range(iterations):
        noise = rng.normal(size=(n, samples, horizon, 3))
        if idx is not None:
            noise = noise[idx]
        tapes = np.clip(mean[:, None] + std[:, None] * noise, -SPAN, SPAN)
        tapes[:, 0] = np.clip(mean, -SPAN, SPAN)
        c = cost_fn(m_act, tapes, g_act)                               # (m_n, samples)
        order = np.argsort(c, 1)[:, :elites]
        elite = np.take_along_axis(tapes, order[:, :, None, None], 1)
        mean, std = elite.mean(1), elite.std(1) + 0.05 * SPAN
        better = c[np.arange(m_n), order[:, 0]] < best_cost
        best[better] = tapes[np.arange(m_n), order[:, 0]][better]
        best_cost = np.minimum(best_cost, c[np.arange(m_n), order[:, 0]])

    if idx is None:
        return best[:, 0]
    out = np.zeros((n, 3))
    out[idx] = best[:, 0]
    return out


def make_jepa_cost_fn(perceiver: PureJEPAPerceiver, world, cfg, readout: FrozenClearanceReadout,
                      commands: list, device: torch.device, mode: str = 'normal',
                      clear_weight: float = CLEARANCE_COST, danger_weight: float = 15.0,
                      blind_weight: float = 2.5, chunk: int = 512):
    """Pure frozen-latent JEPA CEM tape cost function (ZERO slots, ZERO lifting!).

    Cost(tape) = ||agent_{t+H} - goal||
               + clear_weight * sum_{k=1..H} pen_hat(z_hat_k)
               + danger_weight * sum_{k=1..H} sigmoid(danger_logit(z_hat_k))
               + blind_weight * sum_{k=1..H} blind_motion_penalty(a_k)
    where `blind_motion_penalty` penalizes walking outside the front camera's forward cone
    (prevents gaming a single front camera by spinning away and sidestepping blindly).
    """
    n_hist = int(cfg.history)

    @torch.no_grad()
    def cost_fn(moment, tapes, goal):
        n, c, h, _ = tapes.shape
        idx = moment.get('idx')
        agent, _ = drive_path(moment['agent'], moment['heading'], tapes)  # (N, C, H, 2)
        reach = np.linalg.norm(agent[:, :, -1] - goal[:, None], axis=-1)  # (N, C)
        if mode == 'blind':
            return reach

        exec_tapes = executed(tapes)                                      # (N, C, H, 3)
        # Front-camera forward-cone motion alignment (100% obstacle-free general camera constraint)
        vx, vy = exec_tapes[..., 0], exec_tapes[..., 1]
        spd = np.hypot(vx, vy)
        cos_fwd = np.where(spd > 0.25, vx / np.maximum(spd, 1e-6), 1.0)
        blind_pen = np.maximum(0.0, 0.5 - cos_fwd) * spd                  # penalizes moving >60 deg off camera axis
        blind_cost = blind_weight * blind_pen.sum(axis=-1)                # (N, C)

        z_h = perceiver.last(n_hist)                                      # (N_all, n_hist, tokens, D_z)
        past = commands[-(n_hist - 1):] if commands else []
        if n_hist > 1:
            past_arr = np.stack([np.zeros((z_h.shape[0], 3))] * (n_hist - 1 - len(past)) + list(past), axis=1)
        else:
            past_arr = np.zeros((z_h.shape[0], 0, 3))
        if idx is not None:
            z_h = z_h[idx]
            past_arr = past_arr[idx]

        if mode == 'hold_z':
            # No predictor rollout: evaluate single-frame readout on current z_t only
            p0, l0, _ = readout(z_h[:, -1])
            risk_0 = (clear_weight * p0 + danger_weight * torch.sigmoid(l0)).cpu().numpy()  # (N,)
            return reach + blind_cost + risk_0[:, None] * h

        z_rep = z_h.repeat_interleave(c, dim=0)                           # (N*C, n_hist, tokens, D_z)
        fut_a = np.zeros_like(exec_tapes) if mode == 'zero_act' else exec_tapes
        act_all = np.concatenate((np.repeat(past_arr, c, axis=0), fut_a.reshape(n * c, h, 3)), axis=1)
        act_t = torch.from_numpy(act_all.astype(np.float32)).to(device)

        pen_parts, prob_parts = [], []
        for j in range(0, n * c, chunk):
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=device.type == 'cuda'):
                ro = world.rollout_latent(z_rep[j:j + chunk], act_t[j:j + chunk], h).float()
            pk, lk, _ = readout(ro)                                       # (B_c, H)
            pen_parts.append(pk.sum(dim=-1).cpu())
            prob_parts.append(torch.sigmoid(lk).sum(dim=-1).cpu())

        pen_sum = torch.cat(pen_parts, dim=0).numpy().reshape(n, c)
        prob_sum = torch.cat(prob_parts, dim=0).numpy().reshape(n, c)
        if mode == 'mean_risk':
            pen_sum = np.broadcast_to(pen_sum.mean(axis=1, keepdims=True), pen_sum.shape)
            prob_sum = np.broadcast_to(prob_sum.mean(axis=1, keepdims=True), prob_sum.shape)
        return reach + blind_cost + clear_weight * pen_sum + danger_weight * prob_sum

    return cost_fn


def run_planning(world_path: str, train_cache: str, val_cache: str, out_path: str,
                 episodes: int = 200, batch: int = 50, horizon: int = 6, limit: int = LIMIT,
                 seed_tag: int = 114, mode: str = 'normal', kinds: str = 'yielding',
                 clear_weight: float = CLEARANCE_COST, danger_weight: float = 15.0,
                 blind_weight: float = 2.5, chunk: int = 128,
                 samples: int = 32, iterations: int = 2, elites: int = 6,
                 readout_epochs: int = 20, readout_only: bool = False):
    device = torch.device('cuda')
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.cuda.set_per_process_memory_fraction(0.45)

    world, cfg, kind, grid, n_tok = load_any_jepa(world_path, device)
    t0 = time.time()
    readout, ro_metrics = fit_and_eval_readout(
        world, cfg, n_tok, train_cache, val_cache, device, epochs=readout_epochs, seed=0)
    print(f'readout ({time.time() - t0:.1f}s): {json.dumps(ro_metrics)}', flush=True)
    if readout_only:
        out = dict(world=world_path, kind=kind, mode=mode, readout=ro_metrics)
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        Path(out_path).write_text(json.dumps(out, indent=1) + '\n')
        return out

    perceiver = PureJEPAPerceiver(world, train_cache, grid, device)
    rng = np.random.default_rng(SEED + seed_tag)
    results = []
    t_plan = time.time()

    for start in range(0, episodes, batch):
        n = min(batch, episodes - start)
        state, goal, bars, heading, specks = tasks(start, n, seed_tag=seed_tag)
        if kinds == 'indifferent':
            state.kind[:] = world_sim.INDIFFERENT
        elif kinds == 'pausing':
            state.kind[:] = world_sim.PAUSING
        elif kinds == 'mixed':
            k_rng = np.random.default_rng((SEED, seed_tag + 999, start))
            state.kind[:] = k_rng.choice([world_sim.INDIFFERENT, world_sim.YIELDING, world_sim.PAUSING],
                                         size=state.kind.shape)
        perceiver.reset()
        commands = []
        for _ in range(3):                                                # exact fp_planning 3-step rest warm-up
            perceiver.observe(frames_of(state, heading, bars, specks, device))
            commands.append(np.zeros((n, 3)))
            state = world_sim.step(state, np.zeros((n, 2)))

        cost_fn = make_jepa_cost_fn(
            perceiver, world, cfg, readout, commands, device, mode=mode,
            clear_weight=clear_weight, danger_weight=danger_weight,
            blind_weight=blind_weight, chunk=chunk)

        done = np.zeros(n, dtype=bool)
        contacts = np.zeros(n, dtype=int)
        reached = np.full(n, -1, dtype=int)
        for t in range(limit):
            if done.all():
                break
            perceiver.observe(frames_of(state, heading, bars, specks, device))
            moment = dict(agent=state.agent.copy(), heading=heading.copy())
            a = np.where(done[:, None], 0.0, plan_jepa_cem(
                cost_fn, moment, goal, rng, horizon=horizon, active=~done,
                samples=samples, iterations=iterations, elites=elites))
            step, exec_cmd, heading = fp.drive(a, heading)
            state = world_sim.step(state, step)
            commands.append(exec_cmd)
            contacts += (state.contact.any(-1) & ~done)
            hit = ~done & (np.linalg.norm(state.agent - goal, axis=-1) < REACHED_PX)
            reached[hit] = t + 1
            done |= hit
            if (t + 1) % 12 == 0 or done.all():
                print(f'  batch {start}..{start + n} t={t + 1}/{limit} ({time.time() - t_plan:.0f}s) '
                      f'done={int(done.sum())}/{n} contacts={int((contacts > 0).sum())}/{n}', flush=True)

        for i in range(n):
            results.append(dict(reached=int(reached[i]), contacts=int(contacts[i])))
        clean_so_far = float(np.mean([r['reached'] > 0 and r['contacts'] == 0 for r in results]))
        succ_so_far = float(np.mean([r['reached'] > 0 for r in results]))
        cnt_so_far = float(np.mean([r['contacts'] for r in results]))
        print(f'{mode} ({Path(world_path).parent.name}): {start + n}/{episodes} ({time.time() - t_plan:.0f}s) '
              f'clean={clean_so_far:.3f} succ={succ_so_far:.3f} contacts={cnt_so_far:.3f}', flush=True)

    summary = dict(
        forecaster=f'pure_jepa_{mode}',
        world=world_path,
        kind=kind,
        mode=mode,
        kinds=kinds,
        horizon=horizon,
        limit=limit,
        seed_tag=seed_tag,
        episodes=len(results),
        clear_weight=clear_weight,
        danger_weight=danger_weight,
        blind_weight=blind_weight,
        success=float(np.mean([r['reached'] > 0 for r in results])),
        clean_success=float(np.mean([r['reached'] > 0 and r['contacts'] == 0 for r in results])),
        contacts=float(np.mean([r['contacts'] for r in results])),
        timeouts=float(np.mean([r['reached'] <= 0 for r in results])),
        any_contact=float(np.mean([r['contacts'] > 0 for r in results])),
        median_steps=float(np.median([r['reached'] for r in results if r['reached'] > 0])) if any(r['reached'] > 0 for r in results) else -1.0,
    )
    out = dict(summary=summary, readout=ro_metrics, episodes=results)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(out, indent=1) + '\n')
    print(json.dumps(summary), flush=True)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--world', required=True)
    p.add_argument('--train-cache', default='outputs/learned_slots/cache/p100_train.npz')
    p.add_argument('--val-cache', default='outputs/learned_slots/cache/p100_val.npz')
    p.add_argument('--out', required=True)
    p.add_argument('--episodes', type=int, default=200)
    p.add_argument('--batch', type=int, default=50)
    p.add_argument('--horizon', type=int, default=6)
    p.add_argument('--limit', type=int, default=LIMIT)
    p.add_argument('--seed-tag', type=int, default=114)
    p.add_argument('--mode', default='normal', choices=('normal', 'zero_act', 'mean_risk', 'hold_z', 'blind'))
    p.add_argument('--kinds', default='yielding', choices=('yielding', 'indifferent', 'pausing', 'mixed'))
    p.add_argument('--clear-weight', type=float, default=CLEARANCE_COST)
    p.add_argument('--danger-weight', type=float, default=15.0)
    p.add_argument('--blind-weight', type=float, default=2.5)
    p.add_argument('--chunk', type=int, default=128)
    p.add_argument('--samples', type=int, default=32)
    p.add_argument('--iterations', type=int, default=2)
    p.add_argument('--elites', type=int, default=6)
    p.add_argument('--readout-epochs', type=int, default=20)
    p.add_argument('--readout-only', action='store_true')
    a = p.parse_args()
    run_planning(
        a.world, a.train_cache, a.val_cache, a.out,
        episodes=a.episodes, batch=a.batch, horizon=a.horizon, limit=a.limit,
        seed_tag=a.seed_tag, mode=a.mode, kinds=a.kinds, clear_weight=a.clear_weight,
        danger_weight=a.danger_weight, blind_weight=a.blind_weight, chunk=a.chunk,
        samples=a.samples, iterations=a.iterations, elites=a.elites,
        readout_epochs=a.readout_epochs, readout_only=a.readout_only,
    )


if __name__ == '__main__':
    main()

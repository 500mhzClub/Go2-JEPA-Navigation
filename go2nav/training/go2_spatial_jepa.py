"""Stage 2 (Go2 Front-Camera RGB): Pure-Latent `SpatialJEPA` v2 Caching, Training & Frozen-Latent Eval.

Runs the **exact same general robotics `SpatialJEPA` architecture** (`go2nav/models/spatial_jepa.py`)
directly on Go2 front-camera DINOv2 ViT-S/14 patch tokens (`6x8 = 48` tokens, exact 4:3 Go2 aspect
ratio) and body-frame odometry displacements `(dx_body, dy_body, dyaw)` at `STEP_FRAMES = 4` (0.4 s) —
with **ZERO range sensor, ZERO 2-D ground-plane lifting, ZERO VideoSAUR slots, and ZERO `(x, y)`
world-model supervision**.

Subcommands:
  cache: Pool pre-extracted 24x32 DINOv2 `.npy` features into standardized `6x8` Go2 JEPA caches
         (subsampled at 0.4 s) with exact body-frame odometry actions + eval-only walker metadata.
  train: Train any rung of the Go2 JEPA ablation ladder (`global_pool`, `use_learned_encoder`,
         `use_ema`, `sigreg_weight`, `use_yaw_geom`) strictly on visual tokens + odometry.
  eval:  Strict unfakeable frozen-latent Go2 evaluation (effective rank, single-frame frozen-latent
         probe fitted strictly on real encoded `train` frames and applied zero-shot to real and
         0.4 / 1.6 / 3.2 s rolled-out `val`/`test` latents — plus zero-action sensitivity control).
"""
import argparse
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from go2nav.data.go2_lifted import STEP_FRAMES
from go2nav.models.spatial_jepa import SpatialJEPA, SpatialJEPAConfig, episode_losses
from go2nav.training.balls import schedule
from go2nav.training.run_log import RunLog
from go2nav.training.spatial_jepa import load_spatial_jepa

GO2_FOV_DEG = 78.323
GO2_CAM_AZ_SIGN = -1.0         # Z-up right-handed Go2 yaw: +wz = turn left = +bearing on left side of image
WALKER_RANGE_M = 3.5           # max distance for visible walker localization probe
DANGER_M = 1.5                 # imminent walker proximity danger threshold (meters)


def _wrap_angle(a: np.ndarray) -> np.ndarray:
    return (a + np.pi) % (2.0 * np.pi) - np.pi


def _pool_2d(feat: np.ndarray, src_h: int, src_w: int, dst_h: int, dst_w: int) -> np.ndarray:
    """Average-pool `(T, src_h*src_w, D)` -> `(T, dst_h*dst_w, D)` cleanly in float32."""
    t, _, d = feat.shape
    fh, fw = src_h // dst_h, src_w // dst_w
    x = feat.astype(np.float32).reshape(t, dst_h, fh, dst_w, fw, d)
    return x.mean(axis=(2, 4)).reshape(t, dst_h * dst_w, d)


def _body_odometry_actions(pose_sub: np.ndarray) -> np.ndarray:
    """Compute exact 0.4-s body-frame odometry actions `(T-1, 3) = (dx_body, dy_body, dyaw)` from `pose (T, 3)`."""
    dx_w = pose_sub[1:, 0] - pose_sub[:-1, 0]
    dy_w = pose_sub[1:, 1] - pose_sub[:-1, 1]
    dyaw = _wrap_angle(pose_sub[1:, 2] - pose_sub[:-1, 2])
    mid = pose_sub[:-1, 2] + 0.5 * dyaw
    c, s = np.cos(mid), np.sin(mid)
    dx_b = c * dx_w + s * dy_w
    dy_b = -s * dx_w + c * dy_w
    return np.stack((dx_b, dy_b, dyaw), axis=-1).astype(np.float32)


def cache_go2_split(slots_cache: str, feat_dir: str, role: str, out_path: str,
                    stats_from: str = None, grid_h: int = 6, grid_w: int = 8,
                    step_frames: int = STEP_FRAMES):
    """Build a compact Go2 pure-visual `grid_h x grid_w` DINOv2 patch cache subsampled at `step_frames`."""
    t0 = time.time()
    sc = np.load(slots_cache, allow_pickle=True)
    starts = sc['starts'].astype(np.int64)
    unit_names = [str(u) for u in sc['unit_names']]
    pose_all = sc['pose'].astype(np.float32)
    req_all = sc['requested'].astype(np.float32)
    walkers_all = sc['walkers_xy'].astype(np.float32)
    in_sight_all = sc['in_sight'].astype(bool)

    feat_root = Path(feat_dir)
    idx_meta = json.loads((feat_root / 'index.json').read_text())
    src_h, src_w = int(idx_meta['grid'][0]), int(idx_meta['grid'][1])
    role_dir = feat_root / role

    feat_chunks, act_chunks, pose_chunks, req_chunks, wk_chunks, vis_chunks = [], [], [], [], [], []
    sub_starts = [0]
    kept_names, kept_kinds, kept_behs = [], [], []
    unit_kinds = [str(x) for x in sc['unit_kinds']]
    unit_behs = [str(x) for x in sc['unit_behaviours']]

    for u_i, uname in enumerate(unit_names):
        s0, s1 = int(starts[u_i]), int(starts[u_i + 1])
        npy_path = role_dir / f'{Path(uname).name}.npy'
        if not npy_path.exists():
            raise FileNotFoundError(f'Missing DINOv2 feature file: {npy_path}')
        raw = np.load(npy_path, mmap_mode='r')
        t_len = min(s1 - s0, len(raw))
        sub_idx = np.arange(0, t_len, step_frames)
        if len(sub_idx) < 16:
            continue
        f_sub = _pool_2d(np.asarray(raw[sub_idx]), src_h, src_w, grid_h, grid_w)  # (Ts, H*W, 384) fp32
        p_sub = pose_all[s0 + sub_idx]                                             # (Ts, 3)
        a_sub = np.zeros((len(sub_idx), 3), dtype=np.float32)
        a_sub[:-1] = _body_odometry_actions(p_sub)
        feat_chunks.append(f_sub)
        act_chunks.append(a_sub)
        pose_chunks.append(p_sub)
        req_chunks.append(req_all[s0 + sub_idx])
        wk_chunks.append(walkers_all[s0 + sub_idx])
        vis_chunks.append(in_sight_all[s0 + sub_idx])
        sub_starts.append(sub_starts[-1] + len(sub_idx))
        kept_names.append(uname)
        kept_kinds.append(unit_kinds[u_i])
        kept_behs.append(unit_behs[u_i])
        if (u_i + 1) % 100 == 0 or (u_i + 1) == len(unit_names):
            print(f'cached {role}: {u_i + 1}/{len(unit_names)} units ({time.time() - t0:.1f}s)', flush=True)

    feats = np.concatenate(feat_chunks, axis=0)                                    # (N_tot, H*W, 384) fp32
    if stats_from is not None:
        st = np.load(stats_from)
        mean = st['mean'].astype(np.float32)
        spread = st['spread'].astype(np.float32)
    else:
        # Compute per-channel mean & std on a uniform subsample of train steps
        samp = feats[::max(1, len(feats) // 8000)].reshape(-1, feats.shape[-1])
        mean = samp.mean(axis=0).astype(np.float32)
        spread = np.maximum(samp.std(axis=0), 1e-4).astype(np.float32)

    # Standardize in-place to save RAM, then cast to float16
    feats -= mean[None, None, :]
    feats /= spread[None, None, :]
    feats_f16 = feats.astype(np.float16)

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_p,
        features=feats_f16,
        actions=np.concatenate(act_chunks, axis=0).astype(np.float32),
        starts=np.array(sub_starts, dtype=np.int64),
        mean=mean,
        spread=spread,
        grid_h=np.int32(grid_h),
        grid_w=np.int32(grid_w),
        step_frames=np.int32(step_frames),
        role=role,
        # Evaluation-only metadata (NEVER read during JEPA training!)
        pose=np.concatenate(pose_chunks, axis=0).astype(np.float32),
        requested=np.concatenate(req_chunks, axis=0).astype(np.float32),
        walkers_xy=np.concatenate(wk_chunks, axis=0).astype(np.float32),
        in_sight=np.concatenate(vis_chunks, axis=0),
        unit_names=np.array(kept_names),
        unit_kinds=np.array(kept_kinds),
        unit_behaviours=np.array(kept_behs),
    )
    print(f'saved {out_p}: {len(kept_names)} units, {len(feats_f16)} steps, '
          f'grid={grid_h}x{grid_w} ({feats_f16.nbytes / 1e9:.2f} GB) in {time.time() - t0:.1f}s', flush=True)


def _valid_window_starts(starts: np.ndarray, window: int) -> np.ndarray:
    """All valid flat indices `i` where `[i, i + window)` stays strictly inside one Go2 episode."""
    idx_parts = []
    for u in range(len(starts) - 1):
        s0, s1 = int(starts[u]), int(starts[u + 1])
        if s1 - s0 >= window:
            idx_parts.append(np.arange(s0, s1 - window + 1, dtype=np.int64))
    return np.concatenate(idx_parts, axis=0)


def train_go2(train_cache: str, out: str, val_cache: str = None, steps: int = 6000,
              batch: int = 16, lr: float = 3e-4, warmup: int = 600, clip: float = 1.0,
              rollout: int = 8, seed: int = 0, mem_frac: float = 0.45, cfg_overrides=None):
    """Train pure-latent Go2 `SpatialJEPA` strictly on front-camera DINOv2 tokens + body odometry."""
    device = torch.device('cuda')
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.cuda.set_per_process_memory_fraction(mem_frac)
    torch.manual_seed(2026120230 + seed)
    np.random.seed(2026120230 + seed)

    out_p = Path(out)
    out_p.mkdir(parents=True, exist_ok=True)
    ct = np.load(train_cache)
    x_cpu = ct['features']                                           # (N_tot, H*W, 384) fp16
    a_cpu = ct['actions'].astype(np.float32)                         # (N_tot, 3)
    starts = ct['starts'].astype(np.int64)
    gh, gw = int(ct['grid_h']), int(ct['grid_w'])
    dim = int(x_cpu.shape[-1])

    base_cfg = dict(
        feature_dim=dim,
        grid=gw,
        grid_h=gh,
        grid_w=gw,
        action_dim=3,
        use_learned_encoder=True,
        use_ema=True,
        sigreg_weight=0.05,
        use_action_rel_bias=True,
        on_manifold_norm=True,
        cos_loss_weight=0.5,
        detach_after=3,
        use_yaw_geom=True,
        fov_deg=GO2_FOV_DEG,
        cam_az_sign=GO2_CAM_AZ_SIGN,
    )
    if cfg_overrides:
        base_cfg.update(cfg_overrides)
    config = SpatialJEPAConfig(**base_cfg)
    world = SpatialJEPA(config).to(device)

    window = config.history + rollout
    tr_valid = _valid_window_starts(starts, window)
    # Compute action stats strictly over valid transitions
    act_valid = a_cpu[tr_valid]
    world.set_action_stats(act_valid.mean(axis=0), act_valid.std(axis=0))

    optimiser = torch.optim.AdamW([p for p in world.parameters() if p.requires_grad], lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimiser, schedule(warmup, steps))
    np_rng = np.random.default_rng(seed)

    (out_p / 'config.json').write_text(json.dumps(dict(
        cache=str(train_cache), steps=steps, batch=batch, lr=lr, warmup=warmup,
        rollout=rollout, seed=seed, model=config.to_dict(),
    ), indent=1) + '\n')

    validation = None
    if val_cache is not None:
        cv = np.load(val_cache)
        vx_cpu = cv['features']
        va_cpu = cv['actions'].astype(np.float32)
        v_starts = _valid_window_starts(cv['starts'].astype(np.int64), window)
        v_rng = np.random.default_rng(0)
        v_pick = v_starts[v_rng.choice(len(v_starts), size=min(256, len(v_starts)), replace=False)]
        validation = (vx_cpu, va_cpu, v_pick)

    @torch.no_grad()
    def validate():
        world.eval()
        vx_c, va_c, vp = validation
        offs = np.arange(window)[None]
        sums, count = {}, 0
        for j in range(0, len(vp), batch):
            idx = vp[j:j + batch, None] + offs
            xb = torch.from_numpy(vx_c[idx].astype(np.float32)).to(device)
            ab = torch.from_numpy(va_c[idx[:, :-1]]).to(device)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                res = episode_losses(world, xb, ab, rollout)
            for k, v_t in res.items():
                sums[k] = sums.get(k, 0.0) + float(v_t.detach()) * len(idx)
            count += len(idx)
        world.train()
        return {f'val_{k}': round(v / count, 5) for k, v in sums.items()}

    n_params = sum(p.numel() for p in world.parameters() if p.requires_grad)
    print(f'Go2 SpatialJEPA params={n_params / 1e6:.2f}M steps={steps} grid={gh}x{gw} '
          f'tokens={config.tokens} z_dim={config.z_dim} enc={config.use_learned_encoder} '
          f'ema={config.use_ema} sig={config.sigreg_weight} yaw={config.use_yaw_geom} '
          f'global={config.global_pool} train_windows={len(tr_valid)}', flush=True)

    offs = np.arange(window)[None]
    t_start = time.time()
    with RunLog(out_p / 'metrics.jsonl', len(tr_valid), batch, 1) as log:
        for step in range(1, steps + 1):
            pick = tr_valid[np_rng.integers(0, len(tr_valid), size=batch)]
            idx = pick[:, None] + offs
            xb = torch.from_numpy(x_cpu[idx].astype(np.float32)).to(device)
            ab = torch.from_numpy(a_cpu[idx[:, :-1]]).to(device)

            optimiser.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                terms = episode_losses(world, xb, ab, rollout)
                loss = terms['world']
            loss.backward()
            torch.nn.utils.clip_grad_norm_(world.parameters(), clip)
            optimiser.step()
            world.update_ema()
            scheduler.step()

            extra = validate() if validation is not None and (step % 500 == 0 or step == steps) else None
            if step % 250 == 0 or step == steps or extra:
                log.write(step, terms, scheduler.get_last_lr()[0], extra)
            if step % 1000 == 0 or step == steps:
                msg = f'step {step:5d}/{steps} ({time.time() - t_start:.0f}s) ' + ' '.join(
                    f'{k}={float(v.detach()):.4f}' for k, v in terms.items())
                if extra:
                    msg += ' | ' + ' '.join(f'{k}={v:.4f}' for k, v in extra.items())
                print(msg, flush=True)

    torch.save(dict(config=config.to_dict(), model=world.state_dict(), step=steps), out_p / 'world.pt')
    print(f'saved {out_p / "world.pt"}', flush=True)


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


def _walker_body_targets(pose: np.ndarray, walkers_xy: np.ndarray, in_sight: np.ndarray):
    """Per-frame nearest visible walker targets strictly in Go2 body frame `(dx_fwd, dy_left)` in meters."""
    rel = walkers_xy - pose[:, None, :2]                             # (N, W, 2)
    valid = in_sight & np.isfinite(rel).all(axis=-1)
    dist = np.where(valid, np.linalg.norm(rel, axis=-1), 1e9)        # (N, W)
    near_i = dist.argmin(axis=1)
    near_d = dist[np.arange(len(pose)), near_i]
    has_vis = near_d < WALKER_RANGE_M
    near_rel = rel[np.arange(len(pose)), near_i]
    yaw = pose[:, 2]
    c, s = np.cos(yaw), np.sin(yaw)
    bx = c * near_rel[:, 0] + s * near_rel[:, 1]
    by = -s * near_rel[:, 0] + c * near_rel[:, 1]
    body_xy = np.where(has_vis[:, None], np.stack((bx, by), axis=-1), 0.0).astype(np.float32)
    danger = (near_d < DANGER_M).astype(np.float32)
    pen = np.where(valid, np.maximum(0.0, DANGER_M - dist), 0.0).sum(axis=-1).astype(np.float32)
    return has_vis.astype(np.float32), body_xy, danger, pen


class Go2FrozenProbe(nn.Module):
    """Lightweight single-frame frozen-latent Go2 walker probe (identical budget for spatial & global)."""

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
            nn.Linear(hidden, 5),  # [vis_logit, bx_m, by_m, danger_logit, pen_raw]
        )

    def forward(self, z: torch.Tensor):
        orig = z.shape[:-2]
        zf = z.reshape(-1, self.n_tok, self.d_z)
        if self.n_tok > 1:
            zp = zf + self.pos
            w = F.softmax(self.attn(zp), dim=1)
            pooled = torch.einsum('mnq,mnd->mqd', w, zp).reshape(zf.shape[0], -1)
            feat = torch.cat((pooled, zf.mean(dim=1)), dim=-1)
        else:
            feat = zf[:, 0]
        out = self.net(feat).reshape(*orig, 5)
        return out[..., 0], out[..., 1:3], out[..., 3], F.softplus(out[..., 4])


def eval_go2_frozen(world_path: str, train_cache: str, eval_cache: str, out_json: str = None,
                    probe_epochs: int = 20, seed: int = 0, save_probe: str = None):
    """Strict unfakeable frozen-latent Go2 evaluation on `val` or `test` (NEVER touches `confirm`!)."""
    dev = torch.device('cuda')
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    world, cfg = load_spatial_jepa(world_path, dev)
    world.eval()
    for p in world.parameters():
        p.requires_grad_(False)

    ct = np.load(train_cache)
    ce = np.load(eval_cache)
    tr_x = ct['features']
    ev_x = ce['features']
    ev_a = ce['actions'].astype(np.float32)
    ev_starts = ce['starts'].astype(np.int64)

    # 1. Latent geometry on held-out eval split (effective rank & unit-RMS manifold check)
    ev_samp_idx = np.arange(0, len(ev_x), max(1, len(ev_x) // 2000))
    z_samp_parts = []
    with torch.no_grad():
        for j in range(0, len(ev_samp_idx), 128):
            xb = torch.from_numpy(ev_x[ev_samp_idx[j:j + 128]].astype(np.float32)).to(dev)
            z_samp_parts.append(world.encode(xb[:, None], target=False)[:, 0].float().cpu())
    z_samp = torch.cat(z_samp_parts, dim=0).reshape(-1, cfg.z_dim)
    mean_z_sq = float(z_samp.square().mean().item())
    zc = z_samp - z_samp.mean(dim=0, keepdim=True)
    cov = (zc.T @ zc) / max(len(zc) - 1, 1)
    eig = torch.linalg.eigvalsh(cov).clamp(min=0.0)
    pe = eig / eig.sum().clamp(min=1e-12)
    eff_rank = float(torch.exp(-(pe * pe.clamp(min=1e-12).log()).sum()).item())

    # 2. Fit single-frame frozen-latent Go2 walker probe STRICTLY on real encoded train frames (~40k frames)
    tr_step = max(1, len(tr_x) // 40000)
    tr_idx = np.arange(0, len(tr_x), tr_step)
    y_vis_tr, y_xy_tr, y_dng_tr, y_pen_tr = _walker_body_targets(
        ct['pose'][tr_idx], ct['walkers_xy'][tr_idx], ct['in_sight'][tr_idx])
    z_tr_parts = []
    with torch.no_grad():
        for j in range(0, len(tr_idx), 256):
            xb = torch.from_numpy(tr_x[tr_idx[j:j + 256]].astype(np.float32)).to(dev)
            z_tr_parts.append(world.encode(xb[:, None], target=False)[:, 0].float().cpu())
    Z_tr = torch.cat(z_tr_parts, dim=0).to(dev)
    Y_vis = torch.from_numpy(y_vis_tr).to(dev)
    Y_xy = torch.from_numpy(y_xy_tr).to(dev)
    Y_dng = torch.from_numpy(y_dng_tr).to(dev)
    Y_pen = torch.from_numpy(y_pen_tr).to(dev)

    torch.manual_seed(seed)
    probe = Go2FrozenProbe(cfg.tokens, cfg.z_dim).to(dev)
    opt = torch.optim.AdamW(probe.parameters(), lr=2e-3, weight_decay=1e-4)
    pos_w_v = torch.tensor([(1.0 - float(Y_vis.mean())) / max(float(Y_vis.mean()), 1e-3)], device=dev).clamp(1.0, 6.0)
    pos_w_d = torch.tensor([(1.0 - float(Y_dng.mean())) / max(float(Y_dng.mean()), 1e-3)], device=dev).clamp(1.0, 10.0)

    bs = 512
    for _ in range(probe_epochs):
        perm = torch.randperm(len(Z_tr), device=dev)
        for j in range(0, len(Z_tr), bs):
            idx = perm[j:j + bs]
            lv, pxy, ld, ppen = probe(Z_tr[idx])
            l_vis = F.binary_cross_entropy_with_logits(lv, Y_vis[idx], pos_weight=pos_w_v)
            vm = Y_vis[idx] > 0.5
            l_xy = F.smooth_l1_loss(pxy[vm], Y_xy[idx][vm], beta=0.2) if vm.any() else lv.new_zeros(())
            l_dng = F.binary_cross_entropy_with_logits(ld, Y_dng[idx], pos_weight=pos_w_d)
            l_pen = ((1.0 + 4.0 * Y_dng[idx]) * F.smooth_l1_loss(ppen, Y_pen[idx], reduction='none', beta=0.2)).mean()
            loss = l_vis + 2.0 * l_xy + l_dng + 2.0 * l_pen
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    probe.eval()
    if save_probe:
        sp = Path(save_probe)
        sp.parent.mkdir(parents=True, exist_ok=True)
        torch.save(dict(
            probe=probe.state_dict(),
            n_tok=int(cfg.tokens),
            d_z=int(cfg.z_dim),
            grid_h=int(ct['grid_h']),
            grid_w=int(ct['grid_w']),
            mean=ct['mean'].astype(np.float32),
            spread=ct['spread'].astype(np.float32),
            world=str(world_path),
        ), sp)

    # 3. Evaluate zero-shot on REAL eval frames AND 1/4/8-step (0.4/1.6/3.2s) rolled-out latents (normal & zero_act!)
    horizons = (1, 4, 8)
    n_h = cfg.history
    window = n_h + max(horizons)
    ev_valid = _valid_window_starts(ev_starts, window)
    ev_pick = ev_valid[::max(1, len(ev_valid) // 3000)]              # ~3,000 evenly spaced eval windows
    ev_pose_all = ce['pose'].astype(np.float32)
    ev_vis_all, ev_xy_all, ev_dng_all, ev_pen_all = _walker_body_targets(
        ev_pose_all, ce['walkers_xy'], ce['in_sight'])

    def _body_to_world(pose_arr, body_xy):
        c_y, s_y = np.cos(pose_arr[:, 2]), np.sin(pose_arr[:, 2])
        wx = pose_arr[:, 0] + c_y * body_xy[:, 0] - s_y * body_xy[:, 1]
        wy = pose_arr[:, 1] + s_y * body_xy[:, 0] + c_y * body_xy[:, 1]
        return np.stack((wx, wy), axis=-1)

    offs = np.arange(window)[None]
    # Encode history + real targets and run rollouts
    real_v_s, real_v_y, real_err, real_d_s, real_d_y, real_p_p, real_p_t = [], [], [], [], [], [], []
    roll_res = {mode: {k: dict(vs=[], vy=[], err=[], ds=[], dy=[], pp=[], pt=[], cos=[],
                               mov_jepa=[], mov_hold=[], mov_disp=[]) for k in horizons}
                for mode in ('normal', 'zero_act')}

    with torch.no_grad():
        for j in range(0, len(ev_pick), 128):
            p_b = ev_pick[j:j + 128]
            idx = p_b[:, None] + offs
            xb = torch.from_numpy(ev_x[idx].astype(np.float32)).to(dev)
            ab = torch.from_numpy(ev_a[idx[:, :-1]]).to(dev)
            zb = world.encode(xb, target=False).float()              # (B, n_h + 8, tokens, D_z)

            # Real anchor frame t = n_h - 1
            t_now = p_b + (n_h - 1)
            lv, pxy, ld, ppen = probe(zb[:, n_h - 1])
            real_v_s.append(lv.cpu().numpy()); real_v_y.append(ev_vis_all[t_now])
            real_d_s.append(ld.cpu().numpy()); real_d_y.append(ev_dng_all[t_now])
            real_p_p.append(ppen.cpu().numpy()); real_p_t.append(ev_pen_all[t_now])
            vm = ev_vis_all[t_now] > 0.5
            if vm.any():
                real_err.append(np.linalg.norm(pxy.cpu().numpy()[vm] - ev_xy_all[t_now][vm], axis=-1))
            w_now_true = _body_to_world(ev_pose_all[t_now], ev_xy_all[t_now])

            for mode in ('normal', 'zero_act'):
                a_in = torch.zeros_like(ab) if mode == 'zero_act' else ab
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    ro = world.rollout_latent(zb[:, :n_h], a_in, max(horizons)).float()
                for k in horizons:
                    tk = p_b + (n_h - 1) + k
                    zk = ro[:, k - 1]
                    zt = zb[:, n_h - 1 + k]
                    cos_k = F.cosine_similarity(zk, zt, dim=-1).mean(dim=-1).cpu().numpy()
                    lvk, pxyk, ldk, ppenk = probe(zk)
                    pxy_np = pxyk.cpu().numpy()
                    d = roll_res[mode][k]
                    d['cos'].append(cos_k)
                    d['vs'].append(lvk.cpu().numpy()); d['vy'].append(ev_vis_all[tk])
                    d['ds'].append(ldk.cpu().numpy()); d['dy'].append(ev_dng_all[tk])
                    d['pp'].append(ppenk.cpu().numpy()); d['pt'].append(ev_pen_all[tk])
                    vmk = ev_vis_all[tk] > 0.5
                    if vmk.any():
                        d['err'].append(np.linalg.norm(pxy_np[vmk] - ev_xy_all[tk][vmk], axis=-1))
                    # Moving-walker world-trajectory test: same walker visible at t & t+k that moved >= 0.20 m
                    both_v = (ev_vis_all[t_now] > 0.5) & vmk
                    if both_v.any():
                        w_fut_true = _body_to_world(ev_pose_all[tk], ev_xy_all[tk])
                        w_fut_pred = _body_to_world(ev_pose_all[tk], pxy_np)
                        w_disp = np.linalg.norm(w_fut_true - w_now_true, axis=-1)
                        # Cap at 2.5 m so switching to a different walker doesn't corrupt the moving subset
                        mov = both_v & (w_disp >= 0.20) & (w_disp <= 2.50)
                        if mov.any():
                            d['mov_jepa'].append(np.linalg.norm(w_fut_pred[mov] - w_fut_true[mov], axis=-1))
                            d['mov_hold'].append(w_disp[mov])
                            d['mov_disp'].append(w_disp[mov])

    def _r2(p_list, t_list):
        p_a, t_a = np.concatenate(p_list), np.concatenate(t_list)
        return round(float(1.0 - np.mean((p_a - t_a) ** 2) / max(np.var(t_a), 1e-8)), 4)

    def _mov_stats(d):
        if not d['mov_jepa']:
            return dict(n=0)
        je = np.concatenate(d['mov_jepa'])
        he = np.concatenate(d['mov_hold'])
        r2_m = float(1.0 - np.mean(je ** 2) / max(np.mean(he ** 2), 1e-8))
        return dict(
            n=int(len(je)),
            jepa_med_m=round(float(np.median(je)), 4),
            static_hold_med_m=round(float(np.median(he)), 4),
            motion_r2=round(r2_m, 4),
        )

    summary = dict(
        world=str(world_path),
        eval_cache=str(eval_cache),
        eval_windows=int(len(ev_pick)),
        z_dim=int(cfg.z_dim),
        tokens=int(cfg.tokens),
        eff_rank=round(eff_rank, 2),
        mean_z_sq=round(mean_z_sq, 4),
        real=dict(
            vis_auroc=round(_auroc(np.concatenate(real_v_s), np.concatenate(real_v_y)), 4),
            pos_med_m=round(float(np.median(np.concatenate(real_err))), 4),
            danger_auroc=round(_auroc(np.concatenate(real_d_s), np.concatenate(real_d_y)), 4),
            pen_r2=_r2(real_p_p, real_p_t),
        ),
    )
    for mode in ('normal', 'zero_act'):
        summary[f'roll_{mode}'] = {
            str(k): dict(
                latent_cos=round(float(np.mean(np.concatenate(roll_res[mode][k]['cos']))), 4),
                vis_auroc=round(_auroc(np.concatenate(roll_res[mode][k]['vs']), np.concatenate(roll_res[mode][k]['vy'])), 4),
                pos_med_m=round(float(np.median(np.concatenate(roll_res[mode][k]['err']))), 4),
                danger_auroc=round(_auroc(np.concatenate(roll_res[mode][k]['ds']), np.concatenate(roll_res[mode][k]['dy'])), 4),
                pen_r2=_r2(roll_res[mode][k]['pp'], roll_res[mode][k]['pt']),
                moving_walker=_mov_stats(roll_res[mode][k]),
            )
            for k in horizons
        }

    if out_json:
        Path(out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(out_json).write_text(json.dumps(summary, indent=1) + '\n')
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='cmd', required=True)

    ca = sub.add_parser('cache')
    ca.add_argument('--slots-cache', required=True)
    ca.add_argument('--feat-dir', required=True)
    ca.add_argument('--role', required=True)
    ca.add_argument('--out', required=True)
    ca.add_argument('--stats-from', default=None)
    ca.add_argument('--grid-h', type=int, default=6)
    ca.add_argument('--grid-w', type=int, default=8)

    tr = sub.add_parser('train')
    tr.add_argument('--cache', required=True)
    tr.add_argument('--val-cache', default=None)
    tr.add_argument('--out', required=True)
    tr.add_argument('--steps', type=int, default=6000)
    tr.add_argument('--batch', type=int, default=16)
    tr.add_argument('--lr', type=float, default=3e-4)
    tr.add_argument('--warmup', type=int, default=600)
    tr.add_argument('--rollout', type=int, default=8)
    tr.add_argument('--seed', type=int, default=0)
    tr.add_argument('--set', action='append', default=[])

    ev = sub.add_parser('eval')
    ev.add_argument('--world', required=True)
    ev.add_argument('--train-cache', required=True)
    ev.add_argument('--eval-cache', required=True)
    ev.add_argument('--out', default=None)
    ev.add_argument('--save-probe', default=None)
    ev.add_argument('--probe-epochs', type=int, default=20)
    ev.add_argument('--seed', type=int, default=0)

    a = p.parse_args()
    if a.cmd == 'cache':
        cache_go2_split(a.slots_cache, a.feat_dir, a.role, a.out,
                        stats_from=a.stats_from, grid_h=a.grid_h, grid_w=a.grid_w)
    elif a.cmd == 'train':
        ov = {}
        for kv in a.set:
            k, v = kv.split('=', 1)
            try:
                ov[k] = json.loads(v)
            except json.JSONDecodeError:
                ov[k] = v
        train_go2(a.cache, a.out, val_cache=a.val_cache, steps=a.steps, batch=a.batch,
                  lr=a.lr, warmup=a.warmup, rollout=a.rollout, seed=a.seed, cfg_overrides=ov)
    elif a.cmd == 'eval':
        res = eval_go2_frozen(a.world, a.train_cache, a.eval_cache, out_json=a.out,
                              probe_epochs=a.probe_epochs, seed=a.seed, save_probe=a.save_probe)
        print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()

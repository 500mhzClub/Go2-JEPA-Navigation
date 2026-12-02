"""Stage 2 Multimodal (`RGB + 360° LiDAR`) Go2 JEPA: LiDAR Sidecar Caching, Training & 360° Eval.

Uses the real Unitree Go2's exact raw onboard sensor suite (`6x8` front-camera DINOv2 patches +
raw 720-ray 360° LiDAR binned into `36` 10° sectors + body-frame odometry) with **ZERO `(x, y)`
world-model supervision, ZERO VideoSAUR slots, ZERO wall-map subtraction, and ZERO range lifting**.

Subcommands:
  cache-lidar: Build compact `36x44` raw 360° LiDAR sidecar caches aligned 1-to-1 with `go2_*_6x8.npz`.
  train:       Train `MultiModalSpatialJEPA` (full `RGB+LiDAR`, `Global LeWM`, `No-EMA/No-SIGReg`,
               `LiDAR-only`, or `RGB-only`) strictly in pure latent space.
  eval:        Fit a lightweight single-frame 360° multi-walker polar probe strictly on REAL encoded
               `train` latents and evaluate zero-shot on real and 0.4 / 1.6 / 3.2 s rolled-out
               `val`/`test` latents (all walkers in all 360°, plus `zero_act` sensitivity control).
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

from go2nav.models.mm_spatial_jepa import (
    MultiModalJEPAConfig,
    MultiModalSpatialJEPA,
    lidar_sector_azimuths,
    mm_episode_losses,
    sectorize_lidar,
)
from go2nav.training.balls import schedule
from go2nav.training.go2_spatial_jepa import _auroc, _valid_window_starts
from go2nav.training.run_log import RunLog

RANGE_MAX_PROBE_M = 4.0      # detect & localize all walkers within 4.0 m in full 360 deg
DANGER_360_M = 1.5           # 360-deg imminent walker proximity threshold (meters)


def load_mm_jepa(path: str, device: torch.device):
    st = torch.load(path, map_location='cpu', weights_only=False)
    cfg = MultiModalJEPAConfig(**st['config'])
    model = MultiModalSpatialJEPA(cfg).to(device).eval()
    model.load_state_dict(st['model'])
    return model, cfg


def cache_lidar_sidecar(cam_cache: str, corpus_root: str, ranges_root: str, out_path: str,
                        stats_from: str = None, n_sectors: int = 36):
    """Build raw 360° LiDAR `(N_tot, 36, 44)` sidecar aligned 1-to-1 with `cam_cache`."""
    t0 = time.time()
    cc = np.load(cam_cache, allow_pickle=True)
    unit_names = [str(u) for u in cc['unit_names']]
    starts = cc['starts'].astype(np.int64)
    step_frames = int(cc['step_frames'])
    c_root = Path(corpus_root)
    r_root = Path(ranges_root)

    chunks = []
    for u_i, uname in enumerate(unit_names):
        n_steps = int(starts[u_i + 1] - starts[u_i])
        r_path = c_root / uname / 'range.npz'
        if not r_path.exists():
            r_path = r_root / uname / 'range.npz'
        if not r_path.exists():
            raise FileNotFoundError(f'Missing raw range scan: {r_path}')
        rd = np.load(r_path)
        rm, rv = rd['ranges_m'], rd['valid']
        sub_idx = np.arange(n_steps) * step_frames
        sub_idx = np.minimum(sub_idx, len(rm) - 1)
        sec = sectorize_lidar(rm[sub_idx], rv[sub_idx], n_sectors=n_sectors)  # (Ts, 36, 44) fp32
        chunks.append(sec)
        if (u_i + 1) % 150 == 0 or (u_i + 1) == len(unit_names):
            print(f'lidar sidecar: {u_i + 1}/{len(unit_names)} units ({time.time() - t0:.1f}s)', flush=True)

    lid = np.concatenate(chunks, axis=0)                                       # (N_tot, 36, 44) fp32
    assert len(lid) == int(starts[-1]), f'Length mismatch: {len(lid)} vs {int(starts[-1])}'

    if stats_from is not None:
        st = np.load(stats_from)
        mean = st['mean'].astype(np.float32)
        spread = st['spread'].astype(np.float32)
    else:
        samp = lid[::max(1, len(lid) // 10000)].reshape(-1, lid.shape[-1])
        mean = samp.mean(axis=0).astype(np.float32)
        spread = np.maximum(samp.std(axis=0), 1e-4).astype(np.float32)

    lid -= mean[None, None, :]
    lid /= spread[None, None, :]
    lid_f16 = lid.astype(np.float16)

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_p,
        lidar=lid_f16,
        mean=mean,
        spread=spread,
        n_sectors=np.int32(n_sectors),
        starts=starts,
    )
    print(f'saved {out_p}: {len(lid_f16)} steps x {n_sectors}x{lid_f16.shape[-1]} '
          f'({lid_f16.nbytes / 1e9:.2f} GB) in {time.time() - t0:.1f}s', flush=True)


def train_mm_go2(cam_cache: str, lid_cache: str, out: str,
                 val_cam_cache: str = None, val_lid_cache: str = None,
                 steps: int = 6000, batch: int = 16, lr: float = 3e-4, warmup: int = 600,
                 clip: float = 1.0, rollout: int = 8, seed: int = 0, mem_frac: float = 0.45,
                 cfg_overrides=None):
    """Train pure-latent Multimodal `RGB + 360° LiDAR` Spatial JEPA (ZERO `(x, y)` labels!)."""
    device = torch.device('cuda')
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.cuda.set_per_process_memory_fraction(mem_frac)
    torch.manual_seed(2026120240 + seed)
    np.random.seed(2026120240 + seed)

    out_p = Path(out)
    out_p.mkdir(parents=True, exist_ok=True)
    cc = np.load(cam_cache)
    lc = np.load(lid_cache)
    xc_cpu = cc['features']                                           # (N_tot, 48, 384) fp16
    xl_cpu = lc['lidar']                                              # (N_tot, 36, 44) fp16
    a_cpu = cc['actions'].astype(np.float32)
    starts = cc['starts'].astype(np.int64)

    base_cfg = dict(
        cam_dim=int(xc_cpu.shape[-1]),
        cam_h=int(cc['grid_h']),
        cam_w=int(cc['grid_w']),
        lidar_dim=int(xl_cpu.shape[-1]),
        lidar_sectors=int(lc['n_sectors']),
        action_dim=3,
    )
    if cfg_overrides:
        base_cfg.update(cfg_overrides)
    config = MultiModalJEPAConfig(**base_cfg)
    world = MultiModalSpatialJEPA(config).to(device)

    window = config.history + rollout
    tr_valid = _valid_window_starts(starts, window)
    act_valid = a_cpu[tr_valid]
    world.set_action_stats(act_valid.mean(axis=0), act_valid.std(axis=0))

    optimiser = torch.optim.AdamW([p for p in world.parameters() if p.requires_grad], lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimiser, schedule(warmup, steps))
    np_rng = np.random.default_rng(seed)

    (out_p / 'config.json').write_text(json.dumps(dict(
        cam_cache=str(cam_cache), lid_cache=str(lid_cache), steps=steps, batch=batch,
        lr=lr, warmup=warmup, rollout=rollout, seed=seed, model=config.to_dict(),
    ), indent=1) + '\n')

    validation = None
    if val_cam_cache is not None and val_lid_cache is not None:
        vc = np.load(val_cam_cache)
        vl = np.load(val_lid_cache)
        v_starts = _valid_window_starts(vc['starts'].astype(np.int64), window)
        v_rng = np.random.default_rng(0)
        v_pick = v_starts[v_rng.choice(len(v_starts), size=min(256, len(v_starts)), replace=False)]
        validation = (vc['features'], vl['lidar'], vc['actions'].astype(np.float32), v_pick)

    @torch.no_grad()
    def validate():
        world.eval()
        vxc, vxl, va, vp = validation
        offs = np.arange(window)[None]
        sums, count = {}, 0
        for j in range(0, len(vp), batch):
            idx = vp[j:j + batch, None] + offs
            xcb = torch.from_numpy(vxc[idx].astype(np.float32)).to(device) if config.use_cam else None
            xlb = torch.from_numpy(vxl[idx].astype(np.float32)).to(device) if config.use_lidar else None
            ab = torch.from_numpy(va[idx[:, :-1]]).to(device)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                res = mm_episode_losses(world, xcb, xlb, ab, rollout)
            for k, v_t in res.items():
                sums[k] = sums.get(k, 0.0) + float(v_t.detach()) * len(idx)
            count += len(idx)
        world.train()
        return {f'val_{k}': round(v / count, 5) for k, v in sums.items()}

    n_params = sum(p.numel() for p in world.parameters() if p.requires_grad)
    print(f'Go2 MM-SpatialJEPA params={n_params / 1e6:.2f}M steps={steps} cam={config.use_cam} '
          f'lidar={config.use_lidar} tokens={config.tokens} global={config.global_pool} '
          f'ema={config.use_ema} sig={config.sigreg_weight} norm={config.on_manifold_norm}', flush=True)

    offs = np.arange(window)[None]
    t_start = time.time()
    with RunLog(out_p / 'metrics.jsonl', len(tr_valid), batch, 1) as log:
        for step in range(1, steps + 1):
            pick = tr_valid[np_rng.integers(0, len(tr_valid), size=batch)]
            idx = pick[:, None] + offs
            xcb = torch.from_numpy(xc_cpu[idx].astype(np.float32)).to(device) if config.use_cam else None
            xlb = torch.from_numpy(xl_cpu[idx].astype(np.float32)).to(device) if config.use_lidar else None
            ab = torch.from_numpy(a_cpu[idx[:, :-1]]).to(device)

            optimiser.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                terms = mm_episode_losses(world, xcb, xlb, ab, rollout)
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


def _polar360_targets(pose: np.ndarray, walkers_xy: np.ndarray, lid_norm: np.ndarray,
                      lid_mean: np.ndarray, lid_spread: np.ndarray, n_sectors: int = 36):
    """Build exact LINE-OF-SIGHT 360° multi-walker polar targets `(has, dist_m, d_az_norm)` of shape `(N, 36)`
    for ALL unoccluded walkers within `RANGE_MAX_PROBE_M` in ANY direction around Go2 (front, sides, behind!).

    A walker at `(dist, sector s)` is observable by the 360° LiDAR iff `dist <= sec_max_lidar_m[s] + 0.45`
    (filters out walkers hidden behind solid corridor walls, without using any maze map!).
    """
    from go2nav.models.mm_spatial_jepa import LIDAR_MAX_M

    n, w_n, _ = walkers_xy.shape
    sec_az = lidar_sector_azimuths(n_sectors)                         # (36,) in [-pi, pi)
    bin_w = 2.0 * math.pi / float(n_sectors)
    # Recover per-sector max observable LiDAR range (m) from feature index 42 (s_max = max(lin_r))
    sec_max_m = np.clip((lid_norm[..., 42].astype(np.float32) * lid_spread[42] + lid_mean[42]) * LIDAR_MAX_M,
                        0.0, LIDAR_MAX_M)                             # (N, 36)
    has = np.zeros((n, n_sectors), dtype=np.float32)
    dist_t = np.full((n, n_sectors), RANGE_MAX_PROBE_M, dtype=np.float32)
    daz_t = np.zeros((n, n_sectors), dtype=np.float32)

    rel = walkers_xy - pose[:, None, :2]                              # (N, W, 2)
    valid = np.isfinite(rel).all(axis=-1)
    rel_safe = np.where(valid[..., None], rel, 0.0)
    yaw = pose[:, 2:3]
    c, s = np.cos(yaw), np.sin(yaw)
    bx = c * rel_safe[..., 0] + s * rel_safe[..., 1]
    by = -s * rel_safe[..., 0] + c * rel_safe[..., 1]
    dist = np.where(valid, np.hypot(bx, by), 1e9)                     # (N, W)
    bearing = np.arctan2(by, bx)                                      # [-pi, pi)

    sec_idx = np.floor((bearing + math.pi) / bin_w).astype(np.int64) % n_sectors
    # Line-of-sight check using max range of sector s and its immediate neighbors (s-1, s+1)
    sec_los = np.maximum(sec_max_m, np.maximum(np.roll(sec_max_m, 1, axis=1), np.roll(sec_max_m, -1, axis=1)))
    los_valid = np.zeros((n, w_n), dtype=bool)
    for wi in range(w_n):
        si_all = sec_idx[:, wi]
        ray_lim = sec_los[np.arange(n), si_all] + 0.45
        ok = valid[:, wi] & (dist[:, wi] < RANGE_MAX_PROBE_M) & (dist[:, wi] <= ray_lim)
        los_valid[:, wi] = ok
        if not ok.any():
            continue
        rows = np.flatnonzero(ok)
        si = si_all[rows]
        di = dist[rows, wi]
        closer = di < dist_t[rows, si]
        rows, si, di = rows[closer], si[closer], di[closer]
        has[rows, si] = 1.0
        dist_t[rows, si] = di
        d_az = (bearing[rows, wi] - sec_az[si] + math.pi) % (2.0 * math.pi) - math.pi
        daz_t[rows, si] = np.clip(d_az / (0.5 * bin_w), -1.0, 1.0)

    dist_los = np.where(los_valid, dist, 1e9)
    min_d = dist_los.min(axis=1)
    dng_360 = (min_d < DANGER_360_M).astype(np.float32)
    pen_360 = np.where(los_valid, np.maximum(0.0, DANGER_360_M - dist), 0.0).sum(axis=-1).astype(np.float32)
    return has, dist_t, daz_t, dng_360, pen_360, np.stack((bx, by), axis=-1), los_valid


class Polar360WalkerProbe(nn.Module):
    """Single-frame 360° multi-walker polar readout from frozen JEPA tokens.

    Predicts per-sector `(walker_logit, dist_m, d_az_norm)` across all `36` 10° sectors (handling
    0, 1, 2, 3, or 4 walkers in all 360° simultaneously!) plus a global 360° danger score.
    """

    def __init__(self, n_tok: int, d_z: int, n_sectors: int = 36, hidden: int = 128):
        super().__init__()
        self.n_tok = n_tok
        self.d_z = d_z
        self.n_sectors = n_sectors
        if n_tok > 1:
            # 36 learned sector queries cross-attend to all frozen spatial JEPA tokens!
            self.tok_pos = nn.Parameter(torch.randn(1, n_tok, d_z) * 0.02)
            self.sec_q = nn.Parameter(torch.randn(1, n_sectors, d_z) * 0.02)
            self.q_proj = nn.Linear(d_z, d_z, bias=False)
            self.k_proj = nn.Linear(d_z, d_z, bias=False)
            self.v_proj = nn.Linear(d_z, d_z, bias=False)
            self.sec_mlp = nn.Sequential(nn.Linear(d_z * 2, hidden), nn.SiLU(), nn.Linear(hidden, 3))
        else:
            # Global-latent LeWM baseline: matched-width MLP outputting all 36 sectors
            self.tok_pos = None
            self.global_mlp = nn.Sequential(
                nn.Linear(d_z, hidden * 2),
                nn.SiLU(),
                nn.Linear(hidden * 2, hidden * 2),
                nn.SiLU(),
                nn.Linear(hidden * 2, n_sectors * 3),
            )

    def forward(self, z: torch.Tensor):
        """`z: (..., N_tok, D_z)` -> `(sec_logit, dist_m, d_az_norm)` each `(..., 36)`."""
        orig = z.shape[:-2]
        zf = z.reshape(-1, self.n_tok, self.d_z)
        m = zf.shape[0]
        if self.n_tok > 1:
            zp = zf + self.tok_pos
            q = self.q_proj(self.sec_q).expand(m, -1, -1)             # (M, 36, D)
            k = self.k_proj(zp)                                        # (M, N, D)
            v = self.v_proj(zp)                                        # (M, N, D)
            attn = F.softmax(torch.matmul(q, k.transpose(-2, -1)) * (self.d_z ** -0.5), dim=-1)
            sec_ctx = torch.matmul(attn, v)                            # (M, 36, D)
            g_ctx = zf.mean(dim=1, keepdim=True).expand(-1, self.n_sectors, -1)
            out = self.sec_mlp(torch.cat((sec_ctx, g_ctx), dim=-1))   # (M, 36, 3)
        else:
            out = self.global_mlp(zf[:, 0]).reshape(m, self.n_sectors, 3)
        out = out.reshape(*orig, self.n_sectors, 3)
        logit = out[..., 0]
        dist_m = torch.sigmoid(out[..., 1]) * RANGE_MAX_PROBE_M
        d_az = torch.tanh(out[..., 2])
        return logit, dist_m, d_az


def decode_polar360_peaks(prob: np.ndarray, dist_m: np.ndarray, d_az_norm: np.ndarray,
                          thresh: float = 0.5, max_walkers: int = 4):
    """Circular non-maximum suppression on `(36,)` sector predictions -> list of body `(bx, by, prob)`."""
    n_sec = len(prob)
    sec_az = lidar_sector_azimuths(n_sec)
    bin_w = 2.0 * math.pi / float(n_sec)
    # Circular local peaks (strictly >= both neighbors, or tie-broken left)
    left = np.roll(prob, 1)
    right = np.roll(prob, -1)
    is_peak = (prob >= thresh) & (prob >= left) & (prob > right)
    idx = np.flatnonzero(is_peak)
    if len(idx) == 0:
        return np.zeros((0, 2), dtype=np.float32)
    order = idx[np.argsort(-prob[idx])][:max_walkers]
    az = sec_az[order] + d_az_norm[order] * (0.5 * bin_w)
    r = dist_m[order]
    return np.stack((r * np.cos(az), r * np.sin(az)), axis=-1).astype(np.float32)


def eval_mm_go2(world_path: str, tr_cam: str, tr_lid: str, ev_cam: str, ev_lid: str,
                out_json: str = None, save_probe: str = None, probe_epochs: int = 20, seed: int = 0):
    """Strict frozen-latent 360° multi-walker evaluation on `val` or `test` (NEVER touches `confirm`!)."""
    dev = torch.device('cuda')
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    world, cfg = load_mm_jepa(world_path, dev)
    world.eval()
    for p in world.parameters():
        p.requires_grad_(False)

    ct_c, ct_l = np.load(tr_cam), np.load(tr_lid)
    ce_c, ce_l = np.load(ev_cam), np.load(ev_lid)
    tr_xc, tr_xl = ct_c['features'], ct_l['lidar']
    ev_xc, ev_xl = ce_c['features'], ce_l['lidar']
    ev_a = ce_c['actions'].astype(np.float32)
    ev_starts = ce_c['starts'].astype(np.int64)
    n_sec = int(ct_l['n_sectors'])

    # 1. Latent geometry (effective rank & unit-RMS manifold check)
    ev_samp = np.arange(0, len(ev_xc), max(1, len(ev_xc) // 2000))
    zs_parts = []
    with torch.no_grad():
        for j in range(0, len(ev_samp), 128):
            ii = ev_samp[j:j + 128]
            xc = torch.from_numpy(ev_xc[ii].astype(np.float32)).to(dev)[:, None] if cfg.use_cam else None
            xl = torch.from_numpy(ev_xl[ii].astype(np.float32)).to(dev)[:, None] if cfg.use_lidar else None
            zs_parts.append(world.encode(xc, xl, target=False)[:, 0].float().cpu())
    zs = torch.cat(zs_parts, dim=0).reshape(-1, cfg.z_dim)
    mean_z_sq = float(zs.square().mean().item())
    zc = zs - zs.mean(dim=0, keepdim=True)
    eig = torch.linalg.eigvalsh((zc.T @ zc) / max(len(zc) - 1, 1)).clamp(min=0.0)
    pe = eig / eig.sum().clamp(min=1e-12)
    eff_rank = float(torch.exp(-(pe * pe.clamp(min=1e-12).log()).sum()).item())

    # 2. Fit single-frame 360° Polar360WalkerProbe STRICTLY on REAL encoded train frames (~40k frames)
    lid_mean = ct_l['mean'].astype(np.float32)
    lid_spread = ct_l['spread'].astype(np.float32)
    tr_step = max(1, len(tr_xc) // 40000)
    tr_idx = np.arange(0, len(tr_xc), tr_step)
    y_has, y_dist, y_daz, _, _, _, _ = _polar360_targets(
        ct_c['pose'][tr_idx], ct_c['walkers_xy'][tr_idx], tr_xl[tr_idx], lid_mean, lid_spread, n_sec)

    z_tr_parts = []
    with torch.no_grad():
        for j in range(0, len(tr_idx), 256):
            ii = tr_idx[j:j + 256]
            xc = torch.from_numpy(tr_xc[ii].astype(np.float32)).to(dev)[:, None] if cfg.use_cam else None
            xl = torch.from_numpy(tr_xl[ii].astype(np.float32)).to(dev)[:, None] if cfg.use_lidar else None
            z_tr_parts.append(world.encode(xc, xl, target=False)[:, 0].float().cpu())
    Z_tr = torch.cat(z_tr_parts, dim=0).to(dev)
    Y_has = torch.from_numpy(y_has).to(dev)
    Y_dist = torch.from_numpy(y_dist).to(dev)
    Y_daz = torch.from_numpy(y_daz).to(dev)

    torch.manual_seed(seed)
    probe = Polar360WalkerProbe(cfg.tokens, cfg.z_dim, n_sectors=n_sec).to(dev)
    opt = torch.optim.AdamW(probe.parameters(), lr=2e-3, weight_decay=1e-4)
    pos_rate = float(Y_has.mean().item())
    pos_w = torch.tensor([(1.0 - pos_rate) / max(pos_rate, 1e-4)], device=dev).clamp(1.0, 5.0)

    bs = 512
    for _ in range(probe_epochs):
        perm = torch.randperm(len(Z_tr), device=dev)
        for j in range(0, len(Z_tr), bs):
            idx = perm[j:j + bs]
            lg, pd, pa = probe(Z_tr[idx])
            l_has = F.binary_cross_entropy_with_logits(lg, Y_has[idx], pos_weight=pos_w)
            pm = Y_has[idx] > 0.5
            if pm.any():
                l_dist = F.smooth_l1_loss(pd[pm], Y_dist[idx][pm], beta=0.2)
                l_daz = F.smooth_l1_loss(pa[pm], Y_daz[idx][pm], beta=0.2)
            else:
                l_dist = l_daz = lg.new_zeros(())
            loss = l_has + 3.0 * l_dist + 1.0 * l_daz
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
            n_sectors=n_sec,
            grid_h=int(ct_c['grid_h']),
            grid_w=int(ct_c['grid_w']),
            cam_mean=ct_c['mean'].astype(np.float32),
            cam_spread=ct_c['spread'].astype(np.float32),
            lid_mean=ct_l['mean'].astype(np.float32),
            lid_spread=ct_l['spread'].astype(np.float32),
            world=str(world_path),
        ), sp)

    # 3. Zero-shot 360° evaluation on REAL eval frames AND 1/4/8-step (0.4/1.6/3.2 s) rollouts (normal & zero_act)
    horizons = (1, 4, 8)
    n_h = cfg.history
    window = n_h + max(horizons)
    ev_valid = _valid_window_starts(ev_starts, window)
    ev_pick = ev_valid[::max(1, len(ev_valid) // 3000)]
    ev_has, ev_dist, _, ev_dng, ev_pen, ev_bxy, ev_wvalid = _polar360_targets(
        ce_c['pose'], ce_c['walkers_xy'], ev_xl, lid_mean, lid_spread, n_sec)

    def _score_batch(lg_np, pd_np, pa_np, t_arr):
        prob_np = 1.0 / (1.0 + np.exp(-np.clip(lg_np, -20.0, 20.0)))
        # Per-sector presence & masked distance error
        has_t = ev_has[t_arr]
        dist_t = ev_dist[t_arr]
        pos_m = has_t > 0.5
        d_err = np.abs(pd_np[pos_m] - dist_t[pos_m]) if pos_m.any() else np.zeros(0)
        # 360° imminent danger score = max over sectors of prob * sigmoid((DANGER_360_M + 0.25 - dist_m) * 4)
        near_score = (prob_np * (1.0 / (1.0 + np.exp(-4.0 * (DANGER_360_M + 0.25 - pd_np))))).max(axis=-1)
        # 360° predicted penalty sum
        pen_pred = (prob_np * np.maximum(0.0, DANGER_360_M - pd_np)).sum(axis=-1)
        # Multi-walker matched Euclidean error (m) via decoded peaks
        m_errs = []
        for bi, ti in enumerate(t_arr):
            if not ev_wvalid[ti].any():
                continue
            gt_pts = ev_bxy[ti, ev_wvalid[ti]]                        # (W_v, 2)
            # Use top-K peaks (thresh=0.4)
            pk_pts = decode_polar360_peaks(prob_np[bi], pd_np[bi], pa_np[bi], thresh=0.4, max_walkers=4)
            if len(pk_pts) == 0:
                # fallback to argmax sector
                s0 = int(prob_np[bi].argmax())
                az0 = lidar_sector_azimuths(n_sec)[s0] + pa_np[bi, s0] * (math.pi / n_sec)
                pk_pts = np.array([[pd_np[bi, s0] * math.cos(az0), pd_np[bi, s0] * math.sin(az0)]], np.float32)
            # Distance from each true walker to nearest predicted peak
            dists = np.linalg.norm(gt_pts[:, None, :] - pk_pts[None, :, :], axis=-1).min(axis=1)
            m_errs.append(dists)
        m_err = np.concatenate(m_errs) if m_errs else np.zeros(0)
        return (lg_np.reshape(-1), has_t.reshape(-1), d_err, m_err,
                near_score, ev_dng[t_arr], pen_pred, ev_pen[t_arr])

    offs = np.arange(window)[None]
    real_acc = [[] for _ in range(8)]
    roll_acc = {mode: {k: [[] for _ in range(9)] for k in horizons} for mode in ('normal', 'zero_act')}

    with torch.no_grad():
        for j in range(0, len(ev_pick), 128):
            p_b = ev_pick[j:j + 128]
            idx = p_b[:, None] + offs
            xc = torch.from_numpy(ev_xc[idx].astype(np.float32)).to(dev) if cfg.use_cam else None
            xl = torch.from_numpy(ev_xl[idx].astype(np.float32)).to(dev) if cfg.use_lidar else None
            ab = torch.from_numpy(ev_a[idx[:, :-1]]).to(dev)
            zb = world.encode(xc, xl, target=False).float()

            t_now = p_b + (n_h - 1)
            lg0, pd0, pa0 = probe(zb[:, n_h - 1])
            sc0 = _score_batch(lg0.cpu().numpy(), pd0.cpu().numpy(), pa0.cpu().numpy(), t_now)
            for qi in range(8):
                real_acc[qi].append(sc0[qi])

            for mode in ('normal', 'zero_act'):
                a_in = torch.zeros_like(ab) if mode == 'zero_act' else ab
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    ro = world.rollout_latent(zb[:, :n_h], a_in, max(horizons)).float()
                for k in horizons:
                    tk = p_b + (n_h - 1) + k
                    zk = ro[:, k - 1]
                    zt = zb[:, n_h - 1 + k]
                    cos_k = F.cosine_similarity(zk, zt, dim=-1).mean(dim=-1).cpu().numpy()
                    lgk, pdk, pak = probe(zk)
                    sck = _score_batch(lgk.cpu().numpy(), pdk.cpu().numpy(), pak.cpu().numpy(), tk)
                    for qi in range(8):
                        roll_acc[mode][k][qi].append(sck[qi])
                    roll_acc[mode][k][8].append(cos_k)

    def _summarize(acc):
        sec_lg = np.concatenate(acc[0]); sec_y = np.concatenate(acc[1])
        d_err = np.concatenate(acc[2]); m_err = np.concatenate(acc[3])
        dng_s = np.concatenate(acc[4]); dng_y = np.concatenate(acc[5])
        pen_p = np.concatenate(acc[6]); pen_t = np.concatenate(acc[7])
        r2_p = float(1.0 - np.mean((pen_p - pen_t) ** 2) / max(np.var(pen_t), 1e-8))
        out = dict(
            sec_auroc_360=round(_auroc(sec_lg, sec_y), 4),
            sec_dist_med_m=round(float(np.median(d_err)), 4) if len(d_err) else float('nan'),
            walker_360_med_m=round(float(np.median(m_err)), 4) if len(m_err) else float('nan'),
            danger_360_auroc=round(_auroc(dng_s, dng_y), 4),
            pen_360_r2=round(r2_p, 4),
        )
        if len(acc) > 8:
            out['latent_cos'] = round(float(np.mean(np.concatenate(acc[8]))), 4)
        return out

    summary = dict(
        world=str(world_path),
        eval_cam=str(ev_cam),
        eval_windows=int(len(ev_pick)),
        use_cam=bool(cfg.use_cam),
        use_lidar=bool(cfg.use_lidar),
        global_pool=bool(cfg.global_pool),
        tokens=int(cfg.tokens),
        z_dim=int(cfg.z_dim),
        eff_rank=round(eff_rank, 2),
        mean_z_sq=round(mean_z_sq, 4),
        real=_summarize(real_acc),
        roll_normal={str(k): _summarize(roll_acc['normal'][k]) for k in horizons},
        roll_zero_act={str(k): _summarize(roll_acc['zero_act'][k]) for k in horizons},
    )
    if out_json:
        Path(out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(out_json).write_text(json.dumps(summary, indent=1) + '\n')
    return summary


GAP_CAP_M = 2.5
BREACH_RISK_M = 0.25         # FLOOR_M=0.15 + 0.10 safety margin
SOFT_RISK_M = 0.70           # SOFT_M=0.65 + 0.05 safety margin


def _clearance360_targets(pose: np.ndarray, walkers_xy: np.ndarray, lid_norm: np.ndarray,
                          lid_mean: np.ndarray, lid_spread: np.ndarray, n_sectors: int = 36):
    """Exact Planner-aligned continuous minimum walker clearance `gap_m` (rectangle_gap - RADIUS_M)
    over all line-of-sight 360° walkers, plus binary `breach (<0.25m)` and `soft (<0.70m)` targets."""
    from go2nav.sim import kinematic as kin
    from go2nav.sim import obstacles as moving

    _, _, _, _, _, _, los_valid = _polar360_targets(pose, walkers_xy, lid_norm, lid_mean, lid_spread, n_sectors)
    w_safe = np.where(los_valid[..., None], walkers_xy, 1e6)
    gaps = kin.rectangle_gap(w_safe, pose[:, None, :2], pose[:, None, 2]) - moving.RADIUS_M
    gaps = np.where(los_valid, gaps, GAP_CAP_M)
    min_gap = np.clip(gaps.min(axis=1), 0.0, GAP_CAP_M).astype(np.float32)
    is_breach = (min_gap < BREACH_RISK_M).astype(np.float32)
    is_soft = (min_gap < SOFT_RISK_M).astype(np.float32)
    return min_gap, is_breach, is_soft


class Clearance360Readout(nn.Module):
    """Direct continuous frozen-latent 360° walker clearance readout `z_t -> (gap_m, breach_logit, soft_logit)`.

    Zero `(x, y)` peak decoding, zero hard thresholds, handles 0..4 walkers in all 360° natively!
    """

    def __init__(self, n_tok: int, d_z: int, n_queries: int = 6, hidden: int = 128):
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
            nn.Linear(hidden, 3),   # [gap_norm, breach_logit, soft_logit]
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
        out = self.net(feat).reshape(*orig, 3)
        gap_m = torch.sigmoid(out[..., 0]) * GAP_CAP_M
        return gap_m, out[..., 1], out[..., 2]


def fit_eval_clearance360(world_path: str, tr_cam: str, tr_lid: str, ev_cam: str, ev_lid: str,
                          out_json: str = None, save_readout: str = None, epochs: int = 20, seed: int = 0,
                          include_rollouts: bool = False):
    """Fit `Clearance360Readout` on frozen JEPA latents & evaluate on real and 0.4/1.6/3.2 s rollouts.

    When `include_rollouts=False` (default): fits strictly on REAL encoded train frames (zero-shot transfer).
    When `include_rollouts=True`: fits on frozen REAL + rolled-out train latents (`k=0,1,2,4,6,8`) with
    unweighted BCE so `sigmoid(breach_logit)` and `sigmoid(soft_logit)` are calibrated true probabilities
    for expected-risk planning. The JEPA `(E_theta, P_psi)` remains 100% frozen in both modes.
    """
    dev = torch.device('cuda')
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    world, cfg = load_mm_jepa(world_path, dev)
    world.eval()
    for p in world.parameters():
        p.requires_grad_(False)

    ct_c, ct_l = np.load(tr_cam), np.load(tr_lid)
    ce_c, ce_l = np.load(ev_cam), np.load(ev_lid)
    tr_xc, tr_xl = ct_c['features'], ct_l['lidar']
    tr_a = ct_c['actions'].astype(np.float32)
    tr_starts = ct_c['starts'].astype(np.int64)
    ev_xc, ev_xl = ce_c['features'], ce_l['lidar']
    ev_a = ce_c['actions'].astype(np.float32)
    ev_starts = ce_c['starts'].astype(np.int64)
    n_sec = int(ct_l['n_sectors'])
    lid_mean, lid_spread = ct_l['mean'].astype(np.float32), ct_l['spread'].astype(np.float32)

    horizons = (1, 4, 8)
    n_h = cfg.history
    window = n_h + max(horizons)

    if not include_rollouts:
        tr_idx = np.arange(0, len(tr_xc), max(1, len(tr_xc) // 45000))
        y_gap, y_br, y_sf = _clearance360_targets(
            ct_c['pose'][tr_idx], ct_c['walkers_xy'][tr_idx], tr_xl[tr_idx], lid_mean, lid_spread, n_sec)
        z_parts = []
        with torch.no_grad():
            for j in range(0, len(tr_idx), 256):
                ii = tr_idx[j:j + 256]
                xc = torch.from_numpy(tr_xc[ii].astype(np.float32)).to(dev)[:, None] if cfg.use_cam else None
                xl = torch.from_numpy(tr_xl[ii].astype(np.float32)).to(dev)[:, None] if cfg.use_lidar else None
                z_parts.append(world.encode(xc, xl, target=False)[:, 0].float().cpu())
        Z_tr = torch.cat(z_parts, dim=0).to(dev)
        Y_gap = torch.from_numpy(y_gap).to(dev)
        Y_br = torch.from_numpy(y_br).to(dev)
        Y_sf = torch.from_numpy(y_sf).to(dev)
    else:
        tr_gap_all, tr_br_all, tr_sf_all = _clearance360_targets(
            ct_c['pose'], ct_c['walkers_xy'], tr_xl, lid_mean, lid_spread, n_sec)
        tr_valid = _valid_window_starts(tr_starts, window)
        tr_pick = tr_valid[::max(1, len(tr_valid) // 14000)]
        ro_ks = (1, 2, 4, 6, 8)
        offs_tr = np.arange(window)[None]
        z_parts, g_parts, b_parts, s_parts = [], [], [], []
        with torch.no_grad():
            for j in range(0, len(tr_pick), 128):
                pb = tr_pick[j:j + 128]
                idx = pb[:, None] + offs_tr
                xc = torch.from_numpy(tr_xc[idx[:, :n_h]].astype(np.float32)).to(dev) if cfg.use_cam else None
                xl = torch.from_numpy(tr_xl[idx[:, :n_h]].astype(np.float32)).to(dev) if cfg.use_lidar else None
                ab = torch.from_numpy(tr_a[idx[:, :-1]]).to(dev)
                z_hist = world.encode(xc, xl, target=False).float()
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    ro = world.rollout_latent(z_hist, ab, max(ro_ks)).float()
                t0 = pb + (n_h - 1)
                z_parts.append(z_hist[:, -1].cpu())
                g_parts.append(tr_gap_all[t0])
                b_parts.append(tr_br_all[t0])
                s_parts.append(tr_sf_all[t0])
                for k in ro_ks:
                    z_parts.append(ro[:, k - 1].cpu())
                    g_parts.append(tr_gap_all[t0 + k])
                    b_parts.append(tr_br_all[t0 + k])
                    s_parts.append(tr_sf_all[t0 + k])
        Z_tr = torch.cat(z_parts, dim=0)                              # keep on CPU if large, slice to GPU
        Y_gap = torch.from_numpy(np.concatenate(g_parts, axis=0))
        Y_br = torch.from_numpy(np.concatenate(b_parts, axis=0))
        Y_sf = torch.from_numpy(np.concatenate(s_parts, axis=0))

    torch.manual_seed(seed)
    ro_net = Clearance360Readout(cfg.tokens, cfg.z_dim).to(dev)
    opt = torch.optim.AdamW(ro_net.parameters(), lr=2e-3, weight_decay=1e-4)
    if include_rollouts:
        # Unweighted BCE -> calibrated true probabilities for expected-risk planning!
        pw_br = torch.tensor([1.0], device=dev)
        pw_sf = torch.tensor([1.0], device=dev)
    else:
        pw_br = torch.tensor([(1.0 - float(Y_br.mean())) / max(float(Y_br.mean()), 1e-4)], device=dev).clamp(1.0, 10.0)
        pw_sf = torch.tensor([(1.0 - float(Y_sf.mean())) / max(float(Y_sf.mean()), 1e-4)], device=dev).clamp(1.0, 6.0)

    n_tr = len(Z_tr)
    for _ in range(epochs):
        perm = torch.randperm(n_tr)
        for j in range(0, n_tr, 512):
            idx = perm[j:j + 512]
            zb = Z_tr[idx].to(dev, non_blocking=True)
            gb = Y_gap[idx].to(dev, non_blocking=True)
            bb = Y_br[idx].to(dev, non_blocking=True)
            sb = Y_sf[idx].to(dev, non_blocking=True)
            pg, lb, ls = ro_net(zb)
            w = 1.0 + 3.0 * sb + 4.0 * bb
            l_gap = (w * F.smooth_l1_loss(pg, gb, reduction='none', beta=0.15)).mean()
            l_br = F.binary_cross_entropy_with_logits(lb, bb, pos_weight=pw_br)
            l_sf = F.binary_cross_entropy_with_logits(ls, sb, pos_weight=pw_sf)
            loss = 2.0 * l_gap + l_br + l_sf
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    ro_net.eval()

    if save_readout:
        sp = Path(save_readout)
        sp.parent.mkdir(parents=True, exist_ok=True)
        torch.save(dict(
            readout=ro_net.state_dict(),
            n_tok=int(cfg.tokens),
            d_z=int(cfg.z_dim),
            n_sectors=n_sec,
            grid_h=int(ct_c['grid_h']),
            grid_w=int(ct_c['grid_w']),
            cam_mean=ct_c['mean'].astype(np.float32),
            cam_spread=ct_c['spread'].astype(np.float32),
            lid_mean=lid_mean,
            lid_spread=lid_spread,
            include_rollouts=bool(include_rollouts),
            calibrated=bool(include_rollouts),
            world=str(world_path),
        ), sp)

    ev_valid = _valid_window_starts(ev_starts, window)
    ev_pick = ev_valid[::max(1, len(ev_valid) // 3000)]
    ev_gap, ev_br, ev_sf = _clearance360_targets(
        ce_c['pose'], ce_c['walkers_xy'], ev_xl, lid_mean, lid_spread, n_sec)

    offs = np.arange(window)[None]
    real_acc = [[] for _ in range(6)]
    roll_acc = {mode: {k: [[] for _ in range(6)] for k in horizons} for mode in ('normal', 'zero_act')}

    with torch.no_grad():
        for j in range(0, len(ev_pick), 128):
            pb = ev_pick[j:j + 128]
            idx = pb[:, None] + offs
            xc = torch.from_numpy(ev_xc[idx].astype(np.float32)).to(dev) if cfg.use_cam else None
            xl = torch.from_numpy(ev_xl[idx].astype(np.float32)).to(dev) if cfg.use_lidar else None
            ab = torch.from_numpy(ev_a[idx[:, :-1]]).to(dev)
            zb = world.encode(xc, xl, target=False).float()

            t0 = pb + (n_h - 1)
            pg0, lb0, ls0 = ro_net(zb[:, n_h - 1])
            for qi, arr in enumerate((pg0.cpu().numpy(), ev_gap[t0], lb0.cpu().numpy(), ev_br[t0], ls0.cpu().numpy(), ev_sf[t0])):
                real_acc[qi].append(arr)

            for mode in ('normal', 'zero_act'):
                a_in = torch.zeros_like(ab) if mode == 'zero_act' else ab
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    ro = world.rollout_latent(zb[:, :n_h], a_in, max(horizons)).float()
                for k in horizons:
                    tk = t0 + k
                    pgk, lbk, lsk = ro_net(ro[:, k - 1])
                    for qi, arr in enumerate((pgk.cpu().numpy(), ev_gap[tk], lbk.cpu().numpy(), ev_br[tk], lsk.cpu().numpy(), ev_sf[tk])):
                        roll_acc[mode][k][qi].append(arr)

    def _sum(acc):
        pg, tg = np.concatenate(acc[0]), np.concatenate(acc[1])
        lb, tb = np.concatenate(acc[2]), np.concatenate(acc[3])
        ls, ts = np.concatenate(acc[4]), np.concatenate(acc[5])
        pb = 1.0 / (1.0 + np.exp(-np.clip(lb, -20.0, 20.0)))
        close = tg < 1.2
        return dict(
            gap_r2=round(float(1.0 - np.mean((pg - tg) ** 2) / max(np.var(tg), 1e-8)), 4),
            gap_mae_m=round(float(np.mean(np.abs(pg - tg))), 4),
            close_mae_m=round(float(np.mean(np.abs(pg[close] - tg[close]))), 4) if close.any() else float('nan'),
            breach_auroc=round(_auroc(lb, tb), 4),
            breach_brier=round(float(np.mean((pb - tb) ** 2)), 4),
            breach_p_mean=round(float(pb.mean()), 4),
            breach_rate=round(float(tb.mean()), 4),
            soft_auroc=round(_auroc(ls, ts), 4),
        )

    out = dict(
        world=str(world_path),
        eval_cam=str(ev_cam),
        tokens=int(cfg.tokens),
        global_pool=bool(cfg.global_pool),
        include_rollouts=bool(include_rollouts),
        real=_sum(real_acc),
        roll_normal={str(k): _sum(roll_acc['normal'][k]) for k in horizons},
        roll_zero_act={str(k): _sum(roll_acc['zero_act'][k]) for k in horizons},
    )
    if out_json:
        Path(out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(out_json).write_text(json.dumps(out, indent=1) + '\n')
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='cmd', required=True)

    cl = sub.add_parser('cache-lidar')
    cl.add_argument('--cam-cache', required=True)
    cl.add_argument('--corpus', required=True)
    cl.add_argument('--ranges-root', required=True)
    cl.add_argument('--out', required=True)
    cl.add_argument('--stats-from', default=None)
    cl.add_argument('--sectors', type=int, default=36)

    tr = sub.add_parser('train')
    tr.add_argument('--cam-cache', required=True)
    tr.add_argument('--lid-cache', required=True)
    tr.add_argument('--val-cam-cache', default=None)
    tr.add_argument('--val-lid-cache', default=None)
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
    ev.add_argument('--tr-cam', required=True)
    ev.add_argument('--tr-lid', required=True)
    ev.add_argument('--ev-cam', required=True)
    ev.add_argument('--ev-lid', required=True)
    ev.add_argument('--out', default=None)
    ev.add_argument('--save-probe', default=None)
    ev.add_argument('--probe-epochs', type=int, default=20)
    ev.add_argument('--seed', type=int, default=0)

    c3 = sub.add_parser('clearance360')
    c3.add_argument('--world', required=True)
    c3.add_argument('--tr-cam', required=True)
    c3.add_argument('--tr-lid', required=True)
    c3.add_argument('--ev-cam', required=True)
    c3.add_argument('--ev-lid', required=True)
    c3.add_argument('--out', default=None)
    c3.add_argument('--save-readout', default=None)
    c3.add_argument('--epochs', type=int, default=20)
    c3.add_argument('--include-rollouts', action='store_true')
    c3.add_argument('--seed', type=int, default=0)

    a = p.parse_args()
    if a.cmd == 'cache-lidar':
        cache_lidar_sidecar(a.cam_cache, a.corpus, a.ranges_root, a.out, stats_from=a.stats_from, n_sectors=a.sectors)
    elif a.cmd == 'train':
        ov = {}
        for kv in a.set:
            k, v = kv.split('=', 1)
            try:
                ov[k] = json.loads(v)
            except json.JSONDecodeError:
                ov[k] = v
        train_mm_go2(a.cam_cache, a.lid_cache, a.out, val_cam_cache=a.val_cam_cache,
                     val_lid_cache=a.val_lid_cache, steps=a.steps, batch=a.batch,
                     lr=a.lr, warmup=a.warmup, rollout=a.rollout, seed=a.seed, cfg_overrides=ov)
    elif a.cmd == 'eval':
        res = eval_mm_go2(a.world, a.tr_cam, a.tr_lid, a.ev_cam, a.ev_lid,
                          out_json=a.out, save_probe=a.save_probe,
                          probe_epochs=a.probe_epochs, seed=a.seed)
        print(json.dumps(res, indent=1))
    elif a.cmd == 'clearance360':
        res = fit_eval_clearance360(a.world, a.tr_cam, a.tr_lid, a.ev_cam, a.ev_lid,
                                    out_json=a.out, save_readout=a.save_readout,
                                    epochs=a.epochs, seed=a.seed, include_rollouts=a.include_rollouts)
        print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()

"""Pure Pose-Aligned 72-Token Spatial JEPA (`PoseAlignedJEPA`) and Frozen-Latent Readouts.

100% pure Joint-Embedding Predictive Architecture (JEPA):
- **Stage 1 (`PoseAlignedJEPA`):** Pretrained strictly in latent space with zero task labels,
  zero floorplan, zero walker labels, and zero scan reconstruction:
  1. Circular 1D-Conv + 2-layer Scan Encoder `E_theta(O_t) -> z_t in R^{72 x D}` encoding all
     720 raw 0.5-deg LiDAR rays into 72 high-resolution 5-deg spatial latent tokens.
  2. Stop-gradient EMA Target Encoder `E_bar(O_{t+dt}) -> z_target in R^{72 x D}`.
  3. Pose-Aligned Latent Predictor `P_phi(z_{t-H+1:t}, poses, target_pose, dt) -> z_hat in R^{72 x D}`:
     aligns context ray tokens in stationary ego metric coordinates via odometry and cross-attends
     the 72 target rays using exact pose-only ray-to-ray geometric attention bias (eliminating
     ego-polar rotational aliasing during tight bay turns).
  4. Pure latent loss: Smooth-L1 + cosine prediction loss (full-ring + top-16 hard tokens) + SIGReg.
- **Stage 2 (Frozen-JEPA Readouts, zero raw-LiDAR bypass, zero gradient into `E_theta` / `P_phi`):**
  1. `FrozenJEPAStaticReadout`: reads `M=8` episodic frozen JEPA latent keyframes `z` + poses to
     predict continuous metric wall clearance `d_stat(x, y)` (queried at oriented chassis points).
  2. `FrozenJEPADynamicReadout`: reads current frozen latent `z_t` paired with JEPA-predicted
     future latent `z_hat_{t+dt} = P_phi(...)` to predict calibrated `(occ_logit, soft_logit, clear_m)`.
"""
from copy import deepcopy
from dataclasses import asdict, dataclass
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from go2nav.models.lewm import SIGReg
from go2nav.models.mm_spatial_jepa import LIDAR_MAX_M, LIDAR_RAYS
from go2nav.models.spacetime_field import _ManualMHA
from go2nav.planning.sampling import RING_MOUNT_M


def _fourier_2d(xy: torch.Tensor, n_freqs: int = 6) -> torch.Tensor:
    """2D multi-frequency sinusoidal positional encoding -> `(..., 4 * n_freqs)`."""
    freqs = (2.0 ** torch.arange(n_freqs, device=xy.device, dtype=xy.dtype)) * (math.pi / 4.0)
    ang = xy.unsqueeze(-1) * freqs
    return torch.cat((torch.sin(ang), torch.cos(ang)), dim=-1).flatten(-2)


@dataclass
class PoseAlignedJEPAConfig:
    n_rays: int = LIDAR_RAYS       # 720 raw 0.5-deg rays
    n_tokens: int = 72             # 72 5-deg spatial latent tokens
    n_hist: int = 8                # 8 context frames at 0.3 s cadence = -2.1 .. 0.0 s
    d_model: int = 192
    n_heads: int = 6
    n_scan_layers: int = 2
    n_ctx_layers: int = 2
    n_pred_layers: int = 2
    ff_mult: int = 3
    dropout: float = 0.05
    sigreg_weight: float = 0.05
    cos_loss_weight: float = 0.5
    topk_tokens: int = 16
    ema_tau: float = 0.996

    def to_dict(self):
        return asdict(self)


class _SelfBlock(nn.Module):
    def __init__(self, d: int, n_heads: int, ff_mult: int = 3, dropout: float = 0.05):
        super().__init__()
        self.n1 = nn.LayerNorm(d)
        self.attn = _ManualMHA(d, n_heads, dropout=dropout)
        self.n2 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, d * ff_mult), nn.GELU(), nn.Dropout(dropout),
                                nn.Linear(d * ff_mult, d))

    def forward(self, x, kv_pad_mask=None, attn_bias=None):
        h = self.n1(x)
        x = x + self.attn(h, h, kv_pad_mask=kv_pad_mask, attn_bias=attn_bias)
        return x + self.ff(self.n2(x))


class _CrossBlock(nn.Module):
    def __init__(self, d: int, n_heads: int, ff_mult: int = 3, dropout: float = 0.05):
        super().__init__()
        self.nq = nn.LayerNorm(d)
        self.nm = nn.LayerNorm(d)
        self.xattn = _ManualMHA(d, n_heads, dropout=dropout)
        self.n2 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, d * ff_mult), nn.GELU(), nn.Dropout(dropout),
                                nn.Linear(d * ff_mult, d))

    def forward(self, q, mem, kv_pad_mask=None, attn_bias=None):
        q = q + self.xattn(self.nq(q), self.nm(mem), kv_pad_mask=kv_pad_mask, attn_bias=attn_bias)
        return q + self.ff(self.n2(q))


class CircularLidarEncoder(nn.Module):
    """JEPA Scan Encoder `E_theta`: 720 raw 0.5-deg rays -> 72 high-resolution 5-deg latent tokens."""

    def __init__(self, cfg: PoseAlignedJEPAConfig):
        super().__init__()
        assert cfg.n_rays % cfg.n_tokens == 0
        self.n_rays = cfg.n_rays
        self.n_tokens = cfg.n_tokens
        self.stride = cfg.n_rays // cfg.n_tokens
        d = cfg.d_model

        # 5 per-ray channels: [r_norm, inv_r, valid, dr_left, dr_right]
        self.conv1 = nn.Conv1d(5, 48, kernel_size=5, stride=1, padding=0)
        self.conv2 = nn.Conv1d(48, 96, kernel_size=5, stride=1, padding=0)
        self.conv3 = nn.Conv1d(96, d, kernel_size=self.stride, stride=self.stride, padding=0)
        self.stat_proj = nn.Linear(4, d)
        self.in_norm = nn.LayerNorm(d)

        # Circular relative azimuth bias (S, S, 2) -> (H, S, S) for scan self-attention
        az_all = torch.linspace(-math.pi, math.pi, cfg.n_rays + 1)[:-1]
        bin_az = az_all.view(cfg.n_tokens, self.stride).mean(dim=-1)
        self.register_buffer('bin_az', bin_az)
        da = bin_az[:, None] - bin_az[None, :]
        self.register_buffer('rel_az', torch.stack((torch.cos(da), torch.sin(da)), dim=-1))
        self.rel_bias = nn.Sequential(nn.Linear(2, 32), nn.GELU(), nn.Linear(32, cfg.n_heads))

        self.blocks = nn.ModuleList([
            _SelfBlock(d, cfg.n_heads, cfg.ff_mult, cfg.dropout) for _ in range(cfg.n_scan_layers)
        ])
        self.out_proj = nn.Linear(d, d)

    def forward(self, ranges_m: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        """Encode `(..., 720)` raw LiDAR scans -> `(..., 72, D)` spatial JEPA latent tokens."""
        if ranges_m.shape[-1] != self.n_rays:
            raise ValueError(f'Expected {self.n_rays} LiDAR rays, got {ranges_m.shape[-1]}')
        lead = ranges_m.shape[:-1]
        r = ranges_m.reshape(-1, self.n_rays).float().clamp(0.05, LIDAR_MAX_M)
        v = valid.reshape(-1, self.n_rays).float()
        r_eff = torch.where(v > 0.5, r, torch.full_like(r, LIDAR_MAX_M))
        r_norm = r_eff / LIDAR_MAX_M
        inv_r = torch.where(v > 0.5, (0.30 / r_eff).clamp(0.0, 2.0), torch.zeros_like(r_eff))
        dr_l = (r_norm - torch.roll(r_norm, 1, dims=-1)).clamp(-0.5, 0.5)
        dr_r = (torch.roll(r_norm, -1, dims=-1) - r_norm).clamp(-0.5, 0.5)
        x = torch.stack((r_norm, inv_r, v, dr_l, dr_r), dim=1)  # (N, 5, 720)

        x = F.gelu(self.conv1(F.pad(x, (2, 2), mode='circular')))
        x = F.gelu(self.conv2(F.pad(x, (2, 2), mode='circular')))
        x = self.conv3(x).transpose(1, 2)  # (N, 72, D)

        r_bin = r_eff.view(-1, self.n_tokens, self.stride)
        v_bin = v.view(-1, self.n_tokens, self.stride)
        r_sorted, _ = torch.sort(r_bin, dim=-1)
        r_min = r_sorted[..., 0]
        r_p20 = r_sorted[..., max(1, self.stride // 5)]
        r_med = r_sorted[..., self.stride // 2]
        v_frac = v_bin.mean(dim=-1)
        stats = torch.stack((r_min / LIDAR_MAX_M, r_p20 / LIDAR_MAX_M, r_med / LIDAR_MAX_M, v_frac), dim=-1)
        h = self.in_norm(x + self.stat_proj(stats))

        bias = self.rel_bias(self.rel_az).permute(2, 0, 1).unsqueeze(0)  # (1, H, S, S)
        for blk in self.blocks:
            h = blk(h, attn_bias=bias)
        z = self.out_proj(h)
        return z.view(*lead, self.n_tokens, -1)


class PoseAlignedJEPA(nn.Module):
    """Pure Pose-Aligned 72-Token Spatial JEPA: `E_theta` + EMA `E_bar` + Metric Predictor `P_phi`."""

    def __init__(self, cfg: PoseAlignedJEPAConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        self.encoder = CircularLidarEncoder(cfg)
        self.target_encoder = deepcopy(self.encoder)
        for p in self.target_encoder.parameters():
            p.requires_grad_(False)
        self.register_buffer('bin_az', self.encoder.bin_az.clone())

        # Context spacetime encoder: fuses metric pose + ray direction + age into `H x 72` tokens
        self.ctx_pose_mlp = nn.Sequential(nn.Linear(24 + 5, d), nn.GELU(), nn.Linear(d, d))
        self.ctx_blocks = nn.ModuleList([
            _SelfBlock(d, cfg.n_heads, cfg.ff_mult, cfg.dropout) for _ in range(cfg.n_ctx_layers)
        ])
        self.ctx_norm = nn.LayerNorm(d)

        # Target ray query embedding: Fourier(target_orig_xy) + [cos_a, sin_a, dt/6.4]
        self.tgt_query_mlp = nn.Sequential(nn.Linear(24 + 3, d), nn.GELU(), nn.Linear(d, d))
        # Pose-only ray-to-ray geometric attention bias:
        # [dx_o, dy_o, along_ctx, abs_perp_ctx, perp_ctx, cos_da, sin_da, (dt + age)/8.0]
        self.ray_geo_bias = nn.Sequential(nn.Linear(8, 48), nn.GELU(), nn.Linear(48, cfg.n_heads))
        self.pred_xblocks = nn.ModuleList([
            _CrossBlock(d, cfg.n_heads, cfg.ff_mult, cfg.dropout) for _ in range(cfg.n_pred_layers)
        ])
        # Circular self-attention across the 72 predicted rays for full-ring spatial coherence
        da = self.bin_az[:, None] - self.bin_az[None, :]
        self.register_buffer('rel_az', torch.stack((torch.cos(da), torch.sin(da)), dim=-1))
        self.tgt_rel_bias = nn.Sequential(nn.Linear(2, 32), nn.GELU(), nn.Linear(32, cfg.n_heads))
        self.pred_sblock = _SelfBlock(d, cfg.n_heads, cfg.ff_mult, cfg.dropout)
        self.pred_out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d))

        self.sigreg = SIGReg(num_proj=256)

    @torch.no_grad()
    def update_ema(self, tau: float = None):
        t = self.cfg.ema_tau if tau is None else float(tau)
        for po, pt in zip(self.encoder.parameters(), self.target_encoder.parameters()):
            pt.data.mul_(t).add_(po.data, alpha=1.0 - t)

    def encode_context(self, hist_z: torch.Tensor, hist_xy: torch.Tensor,
                       hist_yaw: torch.Tensor, hist_age: torch.Tensor,
                       hist_mask: torch.Tensor = None) -> dict:
        """Contextualize `H` recent encoded JEPA scans in stationary ego metric coordinates.

        Args:
            hist_z: `(B, H, 72, D)`
            hist_xy: `(B, H, 2)` ego-frame poses of context scans
            hist_yaw: `(B, H)` ego-frame headings of context scans
            hist_age: `(B, H)` seconds in the past (`>= 0`, `0.0` at current scan)
            hist_mask: optional `(B, H)` bool (`True` = valid)
        """
        B, H, S, D = hist_z.shape
        ang = hist_yaw[:, :, None] + self.bin_az[None, None, :]  # (B, H, S)
        ca, sa = torch.cos(ang), torch.sin(ang)
        ox = hist_xy[:, :, 0:1] + RING_MOUNT_M * torch.cos(hist_yaw[:, :, None])
        oy = hist_xy[:, :, 1:2] + RING_MOUNT_M * torch.sin(hist_yaw[:, :, None])
        orig_xy = torch.stack((ox.expand(-1, -1, S), oy.expand(-1, -1, S)), dim=-1)  # (B, H, S, 2)
        age_e = (hist_age[:, :, None] / 4.0).expand(-1, -1, S).unsqueeze(-1)
        pose_in = torch.cat((
            _fourier_2d(orig_xy.clamp(-6.0, 6.0)),
            orig_xy.clamp(-6.0, 6.0) / 4.0,
            ca.unsqueeze(-1),
            sa.unsqueeze(-1),
            age_e,
        ), dim=-1)
        x = (hist_z + self.ctx_pose_mlp(pose_in)).reshape(B, H * S, D)

        pad_mask = None
        if hist_mask is not None:
            pad_mask = (~hist_mask[:, :, None].expand(B, H, S)).reshape(B, H * S)
        for blk in self.ctx_blocks:
            x = blk(x, kv_pad_mask=pad_mask)
        x = self.ctx_norm(x)

        return dict(
            tokens=x,
            pad_mask=pad_mask,
            orig_xy=orig_xy.reshape(B, H * S, 2),
            ray_dir=torch.stack((ca, sa), dim=-1).reshape(B, H * S, 2),
            age=hist_age[:, :, None].expand(B, H, S).reshape(B, H * S),
        )

    def predict_from_context(self, ctx: dict, tgt_xy: torch.Tensor,
                             tgt_yaw: torch.Tensor, tgt_dt: torch.Tensor) -> torch.Tensor:
        """Predict future 72-token JEPA latent `z_hat (B, K, 72, D)` at `K` target poses/horizons.

        Args:
            ctx: output of `encode_context`
            tgt_xy: `(B, K, 2)` target robot positions in current ego frame
            tgt_yaw: `(B, K)` target robot headings in current ego frame
            tgt_dt: `(B, K)` target future times in seconds
        """
        B, K, _ = tgt_xy.shape
        S = self.cfg.n_tokens
        ang_t = tgt_yaw[:, :, None] + self.bin_az[None, None, :]  # (B, K, S)
        ct, st = torch.cos(ang_t), torch.sin(ang_t)
        ox_t = tgt_xy[:, :, 0:1] + RING_MOUNT_M * torch.cos(tgt_yaw[:, :, None])
        oy_t = tgt_xy[:, :, 1:2] + RING_MOUNT_M * torch.sin(tgt_yaw[:, :, None])
        orig_t = torch.stack((ox_t.expand(-1, -1, S), oy_t.expand(-1, -1, S)), dim=-1)  # (B, K, S, 2)
        dt_e = (tgt_dt[:, :, None] / 6.4).expand(-1, -1, S).unsqueeze(-1)
        q_in = torch.cat((
            _fourier_2d(orig_t.clamp(-6.0, 6.0)),
            ct.unsqueeze(-1),
            st.unsqueeze(-1),
            dt_e,
        ), dim=-1)
        q = self.tgt_query_mlp(q_in).reshape(B, K * S, self.cfg.d_model)

        # Pose-only ray-to-ray geometric bias (B, K*S, H*S, 8) -> (B, Heads, K*S, H*S)
        q_ox = orig_t[..., 0].reshape(B, K * S, 1)
        q_oy = orig_t[..., 1].reshape(B, K * S, 1)
        q_ct = ct.reshape(B, K * S, 1)
        q_st = st.reshape(B, K * S, 1)
        q_dt = tgt_dt[:, :, None].expand(B, K, S).reshape(B, K * S, 1)

        c_ox = ctx['orig_xy'][:, None, :, 0]
        c_oy = ctx['orig_xy'][:, None, :, 1]
        c_ca = ctx['ray_dir'][:, None, :, 0]
        c_sa = ctx['ray_dir'][:, None, :, 1]
        c_age = ctx['age'][:, None, :]

        dx = q_ox - c_ox
        dy = q_oy - c_oy
        along = (dx * c_ca + dy * c_sa).clamp(-4.0, 6.0) / 3.0
        perp = (-dx * c_sa + dy * c_ca).clamp(-4.0, 4.0) / 3.0
        abs_perp = perp.abs()
        cos_da = q_ct * c_ca + q_st * c_sa
        sin_da = q_st * c_ca - q_ct * c_sa
        tot_t = ((q_dt + c_age) / 8.0).clamp(0.0, 2.0)

        geo = torch.stack((dx.clamp(-6.0, 6.0) / 3.0, dy.clamp(-6.0, 6.0) / 3.0,
                           along, abs_perp, perp, cos_da, sin_da, tot_t), dim=-1)
        bias = self.ray_geo_bias(geo).permute(0, 3, 1, 2)  # (B, Heads, K*S, H*S)

        for blk in self.pred_xblocks:
            q = blk(q, ctx['tokens'], kv_pad_mask=ctx['pad_mask'], attn_bias=bias)

        # Per-target circular self-attention across the 72 predicted rays
        q_ring = q.view(B * K, S, self.cfg.d_model)
        ring_bias = self.tgt_rel_bias(self.rel_az).permute(2, 0, 1).unsqueeze(0)
        q_ring = self.pred_sblock(q_ring, attn_bias=ring_bias)
        z_hat = self.pred_out(q_ring).view(B, K, S, self.cfg.d_model)
        return z_hat

    def jepa_loss(self, hist_r, hist_v, hist_xy, hist_yaw, hist_age,
                  fut_r, fut_v, fut_xy, fut_yaw, fut_dt, hist_mask=None):
        """100% pure JEPA pretraining loss in latent space (Smooth-L1 + cosine + top-K + SIGReg)."""
        z_hist = self.encoder(hist_r, hist_v)  # (B, H, 72, D)
        ctx = self.encode_context(z_hist, hist_xy, hist_yaw, hist_age, hist_mask=hist_mask)
        z_hat = self.predict_from_context(ctx, fut_xy, fut_yaw, fut_dt)  # (B, K, 72, D)
        with torch.no_grad():
            z_tgt = self.target_encoder(fut_r, fut_v).detach()

        # Float32 prediction loss: full-ring mean + top-K hard tokens (pure latent space, zero labels!)
        zh = z_hat.float()
        zt = z_tgt.float()
        l1 = F.smooth_l1_loss(zh, zt, reduction='none', beta=0.5).mean(dim=-1)          # (B, K, 72)
        cos = 1.0 - F.cosine_similarity(zh, zt, dim=-1, eps=1e-6)                       # (B, K, 72)
        per_tok = l1 + self.cfg.cos_loss_weight * cos                                   # (B, K, 72)
        loss_mean = per_tok.mean()
        k_top = min(self.cfg.topk_tokens, per_tok.shape[-1])
        loss_top = torch.topk(per_tok, k=k_top, dim=-1).values.mean()
        loss_pred = 0.5 * loss_mean + 0.5 * loss_top

        # SIGReg on the 2 most recent online encoder frames (keeps peak VRAM < 80 MB, zero collapse)
        z_sig = z_hist[:, -2:]
        B, Hs, S, D = z_sig.shape
        zf = z_sig.float().permute(1, 0, 2, 3).reshape(Hs, B * S, D)
        loss_sig = self.sigreg(zf) / float(S)

        total = loss_pred + self.cfg.sigreg_weight * loss_sig
        cos_mean = float((1.0 - cos).mean().detach())
        return dict(total=total, pred=loss_pred, mean_tok=loss_mean, top_tok=loss_top,
                    sigreg=loss_sig, cos_sim=cos_mean)


# ==============================================================================
# Stage 2: Thin Frozen-JEPA Readouts (strictly reading frozen JEPA latents!)
# ==============================================================================

@dataclass
class FrozenStaticReadoutConfig:
    z_dim: int = 192
    n_tokens: int = 72
    n_mem: int = 8
    d_model: int = 192
    n_heads: int = 6
    n_dec_layers: int = 2
    max_clear_m: float = 1.5
    dropout: float = 0.0

    def to_dict(self):
        return asdict(self)


class FrozenJEPAStaticReadout(nn.Module):
    """Decodes continuous metric static wall clearance `d_stat(x, y)` strictly from frozen JEPA latents."""

    def __init__(self, cfg: FrozenStaticReadoutConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        az_all = torch.linspace(-math.pi, math.pi, LIDAR_RAYS + 1)[:-1]
        self.register_buffer('bin_az', az_all.view(cfg.n_tokens, -1).mean(dim=-1))

        self.z_proj = nn.Sequential(nn.LayerNorm(cfg.z_dim), nn.Linear(cfg.z_dim, d))
        self.pose_mlp = nn.Sequential(nn.Linear(24 + 4, d), nn.GELU(), nn.Linear(d, d))
        self.mem_norm = nn.LayerNorm(d)

        self.q_mlp = nn.Sequential(nn.Linear(24 + 3, d), nn.GELU(), nn.Linear(d, d))
        # Pose-only ray-to-query geometric attention bias (zero raw LiDAR bypass!)
        self.geo_bias = nn.Sequential(nn.Linear(4, 32), nn.GELU(), nn.Linear(32, cfg.n_heads))
        self.dec_layers = nn.ModuleList([
            _CrossBlock(d, cfg.n_heads, ff_mult=3, dropout=cfg.dropout) for _ in range(cfg.n_dec_layers)
        ])
        self.dec_norm = nn.LayerNorm(d)
        self.clear_head = nn.Sequential(nn.Linear(d, d // 2), nn.GELU(), nn.Linear(d // 2, 1))
        self.wall_head = nn.Sequential(nn.Linear(d, d // 2), nn.GELU(), nn.Linear(d // 2, 1))

    def encode_memory(self, mem_z: torch.Tensor, mem_xy: torch.Tensor,
                      mem_yaw: torch.Tensor, mem_mask: torch.Tensor = None) -> dict:
        B, M, S, _ = mem_z.shape
        ang = mem_yaw[:, :, None] + self.bin_az[None, None, :]
        ca, sa = torch.cos(ang), torch.sin(ang)
        ox = mem_xy[:, :, 0:1] + RING_MOUNT_M * torch.cos(mem_yaw[:, :, None])
        oy = mem_xy[:, :, 1:2] + RING_MOUNT_M * torch.sin(mem_yaw[:, :, None])
        orig_xy = torch.stack((ox.expand(-1, -1, S), oy.expand(-1, -1, S)), dim=-1)
        p_in = torch.cat((_fourier_2d(orig_xy.clamp(-6.0, 6.0)),
                          orig_xy.clamp(-6.0, 6.0) / 4.0, ca.unsqueeze(-1), sa.unsqueeze(-1)), dim=-1)
        tok = self.mem_norm(self.z_proj(mem_z) + self.pose_mlp(p_in)).reshape(B, M * S, self.cfg.d_model)
        pad_mask = None
        if mem_mask is not None:
            pad_mask = (~mem_mask[:, :, None].expand(B, M, S)).reshape(B, M * S)
        return dict(
            tokens=tok,
            pad_mask=pad_mask,
            orig_xy=orig_xy.reshape(B, M * S, 2),
            ray_dir=torch.stack((ca, sa), dim=-1).reshape(B, M * S, 2),
        )

    def decode_queries(self, mem_state: dict, query_xy: torch.Tensor) -> dict:
        q_norm = (query_xy / 4.0).clamp(-2.0, 2.0)
        q_rad = torch.linalg.norm(query_xy, dim=-1, keepdim=True).clamp(0.0, 6.0) / 4.0
        qh = self.q_mlp(torch.cat((_fourier_2d(query_xy.clamp(-6.0, 6.0)), q_norm, q_rad), dim=-1))

        dx = query_xy[:, :, None, 0] - mem_state['orig_xy'][:, None, :, 0]
        dy = query_xy[:, :, None, 1] - mem_state['orig_xy'][:, None, :, 1]
        rc = mem_state['ray_dir'][:, None, :, 0]
        rs = mem_state['ray_dir'][:, None, :, 1]
        along = (dx * rc + dy * rs).clamp(-2.0, 6.0) / 3.0
        perp = (-dx * rs + dy * rc).clamp(-3.0, 3.0) / 3.0
        dist_o = torch.sqrt(dx * dx + dy * dy + 1e-4).clamp(0.0, 6.0) / 3.0
        bias = self.geo_bias(torch.stack((along, perp.abs(), perp, dist_o), dim=-1)).permute(0, 3, 1, 2)

        for blk in self.dec_layers:
            qh = blk(qh, mem_state['tokens'], kv_pad_mask=mem_state['pad_mask'], attn_bias=bias)
        qh = self.dec_norm(qh)
        return dict(
            clear_m=torch.sigmoid(self.clear_head(qh).squeeze(-1)) * self.cfg.max_clear_m,
            wall_logit=self.wall_head(qh).squeeze(-1),
        )

    def forward(self, mem_z, mem_xy, mem_yaw, query_xy, mem_mask=None):
        return self.decode_queries(self.encode_memory(mem_z, mem_xy, mem_yaw, mem_mask=mem_mask), query_xy)


@dataclass
class FrozenDynamicReadoutConfig:
    z_dim: int = 192
    n_tokens: int = 72
    d_model: int = 192
    n_heads: int = 6
    n_dec_layers: int = 2
    max_clear_m: float = 3.0
    dropout: float = 0.05

    def to_dict(self):
        return asdict(self)


class FrozenJEPADynamicReadout(nn.Module):
    """Decodes dynamic occupancy & clearance strictly from frozen JEPA `(z_t, z_hat_{t+dt})` latents.

    Given current frozen latent `z_now (B, 72, D)` and JEPA-predicted future latent `z_fut (B, 72, D)`
    imagined at horizon `dt` from the current robot pose, cross-attends metric queries `q_xy (B, Q, 2)`
    using pose-only ray-to-query geometric attention bias (`144` tokens total -> ultra-fast!).
    """

    def __init__(self, cfg: FrozenDynamicReadoutConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        az_all = torch.linspace(-math.pi, math.pi, LIDAR_RAYS + 1)[:-1]
        self.register_buffer('bin_az', az_all.view(cfg.n_tokens, -1).mean(dim=-1))

        # Per-token fusion of [z_now, z_fut, z_fut - z_now] + horizon dt -> sharp change/motion readout!
        self.now_proj = nn.Sequential(nn.LayerNorm(cfg.z_dim), nn.Linear(cfg.z_dim, d))
        self.fut_proj = nn.Sequential(nn.LayerNorm(cfg.z_dim), nn.Linear(cfg.z_dim, d))
        self.diff_proj = nn.Sequential(nn.LayerNorm(cfg.z_dim), nn.Linear(cfg.z_dim, d))
        self.type_emb = nn.Parameter(torch.randn(2, d) * 0.02)
        self.ray_mlp = nn.Sequential(nn.Linear(3, d), nn.GELU(), nn.Linear(d, d))
        self.kv_norm = nn.LayerNorm(d)

        self.q_mlp = nn.Sequential(nn.Linear(24 + 4, d), nn.GELU(), nn.Linear(d, d))
        self.geo_bias = nn.Sequential(nn.Linear(6, 32), nn.GELU(), nn.Linear(32, cfg.n_heads))
        self.dec_layers = nn.ModuleList([
            _CrossBlock(d, cfg.n_heads, ff_mult=3, dropout=cfg.dropout) for _ in range(cfg.n_dec_layers)
        ])
        self.dec_norm = nn.LayerNorm(d)
        self.occ_head = nn.Sequential(nn.Linear(d, d // 2), nn.GELU(), nn.Linear(d // 2, 1))
        self.soft_head = nn.Sequential(nn.Linear(d, d // 2), nn.GELU(), nn.Linear(d // 2, 1))
        self.clear_head = nn.Sequential(nn.Linear(d, d // 2), nn.GELU(), nn.Linear(d // 2, 1))

    def forward(self, z_now: torch.Tensor, z_fut: torch.Tensor, dt_s: torch.Tensor,
                query_xy: torch.Tensor) -> dict:
        """
        Args:
            z_now: `(B, 72, z_dim)` frozen JEPA latent at `t = 0`
            z_fut: `(B, 72, z_dim)` frozen JEPA predicted latent at `t + dt_s` (from current ego pose)
            dt_s: `(B,)` horizon in seconds
            query_xy: `(B, Q, 2)` ego-frame metric query coordinates
        """
        B, S, _ = z_now.shape
        Q = query_xy.shape[1]
        ca = torch.cos(self.bin_az)[None, :, None].expand(B, S, 1)
        sa = torch.sin(self.bin_az)[None, :, None].expand(B, S, 1)
        dt_n = (dt_s[:, None, None] / 6.4).expand(B, S, 1)
        ray_e = self.ray_mlp(torch.cat((ca, sa, dt_n), dim=-1))

        # 2*S = 144 KV tokens: [now_tokens, fut_tokens + diff_tokens]
        tok_now = self.now_proj(z_now) + ray_e + self.type_emb[0]
        tok_fut = self.fut_proj(z_fut) + self.diff_proj(z_fut - z_now) + ray_e + self.type_emb[1]
        kv = self.kv_norm(torch.cat((tok_now, tok_fut), dim=1))  # (B, 144, D)

        q_norm = (query_xy / 4.0).clamp(-2.0, 2.0)
        q_rad = torch.linalg.norm(query_xy, dim=-1, keepdim=True).clamp(0.0, 6.0) / 4.0
        q_dt = (dt_s[:, None, None] / 6.4).expand(B, Q, 1)
        qh = self.q_mlp(torch.cat((_fourier_2d(query_xy.clamp(-6.0, 6.0)), q_norm, q_rad, q_dt), dim=-1))

        # Pose-only ray-to-query bias relative to mount (RING_MOUNT_M, 0) in ego frame
        dx = (query_xy[:, :, 0] - RING_MOUNT_M)[:, :, None]     # (B, Q, 1)
        dy = query_xy[:, :, 1][:, :, None]                      # (B, Q, 1)
        rc = torch.cos(self.bin_az)[None, None, :].repeat(1, 1, 2)  # (1, 1, 144)
        rs = torch.sin(self.bin_az)[None, None, :].repeat(1, 1, 2)
        along = (dx * rc + dy * rs).clamp(-2.0, 6.0) / 3.0
        perp = (-dx * rs + dy * rc).clamp(-3.0, 3.0) / 3.0
        dist_o = (torch.sqrt(dx * dx + dy * dy + 1e-4).clamp(0.0, 6.0) / 3.0).expand(-1, -1, 2 * S)
        is_fut = torch.cat((torch.zeros(S, device=z_now.device), torch.ones(S, device=z_now.device)))[None, None, :].expand(B, Q, -1)
        dt_b = (dt_s[:, None, None] / 6.4).expand(B, Q, 2 * S)
        geo = torch.stack((along, perp.abs(), perp, dist_o, is_fut, dt_b), dim=-1)
        bias = self.geo_bias(geo).permute(0, 3, 1, 2)  # (B, Heads, Q, 144)

        for blk in self.dec_layers:
            qh = blk(qh, kv, attn_bias=bias)
        qh = self.dec_norm(qh)
        return dict(
            occ_logit=self.occ_head(qh).squeeze(-1),
            soft_logit=self.soft_head(qh).squeeze(-1),
            clear_m=torch.sigmoid(self.clear_head(qh).squeeze(-1)) * self.cfg.max_clear_m,
        )


@dataclass
class FrozenReachabilityReadoutConfig:
    z_dim: int = 192
    n_tokens: int = 72
    n_mem: int = 16                # Global episodic keyframes across explored maze
    mem_pool: int = 4              # Pool 72 -> 18 20-deg tokens per global keyframe (16*18 = 288 KV tokens)
    d_model: int = 192
    n_heads: int = 6
    n_enc_layers: int = 2
    n_dec_layers: int = 2
    max_excess_m: float = 6.0
    dropout: float = 0.05

    def to_dict(self):
        return asdict(self)


class FrozenJEPAReachabilityReadout(nn.Module):
    """Global dynamic reachability & corridor-sealing readout strictly on frozen `PoseAlignedJEPA` latents.

    Given:
      - Global episodic frozen JEPA keyframes `mem_z (B, M, 72, z_dim)` across the explored maze,
      - Current frozen JEPA latent `z_now (B, 72, z_dim)` and JEPA-predicted 6.3 s latent `z_fut (B, 72, z_dim)`,
      - Goal coordinate `goal_xy (B, 2)` and candidate terminal positions `query_xy (B, Q, 2)`,
    predicts `(sealed_logit, excess_m)` — whether the predicted 6.3 s moving obstacle globally disconnects
    `query_xy` from `goal_xy` (and any extra geodesic detour distance in meters).

    100% self-supervised from raw LiDAR ray-consistency reachability graphs (zero floorplan, zero walker labels).
    """

    def __init__(self, cfg: FrozenReachabilityReadoutConfig):
        super().__init__()
        self.cfg = cfg
        assert cfg.n_tokens % cfg.mem_pool == 0
        self.n_mem_tok = cfg.n_tokens // cfg.mem_pool  # 18
        d = cfg.d_model

        az_all = torch.linspace(-math.pi, math.pi, LIDAR_RAYS + 1)[:-1]
        bin_az = az_all.view(cfg.n_tokens, -1).mean(dim=-1)
        self.register_buffer('bin_az', bin_az)
        self.register_buffer('pool_az', bin_az.view(self.n_mem_tok, cfg.mem_pool).mean(dim=-1))

        # Global episodic memory tokens (pooled 72 -> 18 per keyframe) + pose & goal embedding
        self.mem_z_proj = nn.Sequential(nn.LayerNorm(cfg.z_dim), nn.Linear(cfg.z_dim, d))
        self.mem_pose_mlp = nn.Sequential(nn.Linear(24 + 6, d), nn.GELU(), nn.Linear(d, d))

        # High-res 6.3 s future JEPA prediction tokens (72 tokens: [z_now, z_fut, z_fut - z_now])
        self.now_proj = nn.Sequential(nn.LayerNorm(cfg.z_dim), nn.Linear(cfg.z_dim, d))
        self.fut_proj = nn.Sequential(nn.LayerNorm(cfg.z_dim), nn.Linear(cfg.z_dim, d))
        self.diff_proj = nn.Sequential(nn.LayerNorm(cfg.z_dim), nn.Linear(cfg.z_dim, d))
        self.fut_pose_mlp = nn.Sequential(nn.Linear(24 + 4, d), nn.GELU(), nn.Linear(d, d))
        self.type_emb = nn.Parameter(torch.randn(2, d) * 0.02)

        self.enc_layers = nn.ModuleList([
            _SelfBlock(d, cfg.n_heads, ff_mult=3, dropout=cfg.dropout) for _ in range(cfg.n_enc_layers)
        ])
        self.enc_norm = nn.LayerNorm(d)

        # Query encoder conditioned on BOTH candidate end-point `q_xy`, `goal_xy`, and vector `g - q`
        self.q_mlp = nn.Sequential(nn.Linear(24 + 24 + 7, d), nn.GELU(), nn.Linear(d, d))
        self.geo_bias = nn.Sequential(nn.Linear(5, 32), nn.GELU(), nn.Linear(32, cfg.n_heads))
        self.dec_layers = nn.ModuleList([
            _CrossBlock(d, cfg.n_heads, ff_mult=3, dropout=cfg.dropout) for _ in range(cfg.n_dec_layers)
        ])
        self.dec_norm = nn.LayerNorm(d)
        self.sealed_head = nn.Sequential(nn.Linear(d, d // 2), nn.GELU(), nn.Linear(d // 2, 1))
        self.excess_head = nn.Sequential(nn.Linear(d, d // 2), nn.GELU(), nn.Linear(d // 2, 1))

    def encode_scene(self, mem_z: torch.Tensor, mem_xy: torch.Tensor, mem_yaw: torch.Tensor,
                     z_now: torch.Tensor, z_fut: torch.Tensor, goal_xy: torch.Tensor,
                     mem_mask: torch.Tensor = None) -> dict:
        """Fuse global episodic JEPA memory + 6.3 s JEPA prediction once per plan step."""
        B, M, S, D_z = mem_z.shape
        Sm = self.n_mem_tok
        # Pool 72 -> 18 tokens per global episodic keyframe
        mz_p = mem_z.view(B, M, Sm, self.cfg.mem_pool, D_z).mean(dim=3)
        ang_m = mem_yaw[:, :, None] + self.pool_az[None, None, :]
        cm, sm = torch.cos(ang_m), torch.sin(ang_m)
        ox_m = mem_xy[:, :, 0:1] + RING_MOUNT_M * torch.cos(mem_yaw[:, :, None])
        oy_m = mem_xy[:, :, 1:2] + RING_MOUNT_M * torch.sin(mem_yaw[:, :, None])
        orig_m = torch.stack((ox_m.expand(-1, -1, Sm), oy_m.expand(-1, -1, Sm)), dim=-1)
        g_rel_m = (goal_xy[:, None, None, :] - orig_m).clamp(-8.0, 8.0) / 4.0
        mp_in = torch.cat((
            _fourier_2d(orig_m.clamp(-6.0, 6.0)),
            orig_m.clamp(-6.0, 6.0) / 4.0,
            g_rel_m,
            cm.unsqueeze(-1), sm.unsqueeze(-1),
        ), dim=-1)
        tok_m = (self.mem_z_proj(mz_p) + self.mem_pose_mlp(mp_in) + self.type_emb[0]).reshape(B, M * Sm, self.cfg.d_model)

        # 72 high-res 6.3 s future JEPA tokens at current ego origin (RING_MOUNT_M, 0)
        cf = torch.cos(self.bin_az)[None, :, None].expand(B, S, 1)
        sf = torch.sin(self.bin_az)[None, :, None].expand(B, S, 1)
        orig_f = torch.zeros((B, S, 2), device=z_now.device, dtype=z_now.dtype)
        orig_f[..., 0] = RING_MOUNT_M
        g_f = (goal_xy[:, None, :].expand(B, S, 2)).clamp(-8.0, 8.0) / 4.0
        fp_in = torch.cat((_fourier_2d(goal_xy[:, None, :].expand(B, S, 2).clamp(-6.0, 6.0)), g_f, cf, sf), dim=-1)
        tok_f = (self.now_proj(z_now) + self.fut_proj(z_fut) + self.diff_proj(z_fut - z_now)
                 + self.fut_pose_mlp(fp_in) + self.type_emb[1])

        kv = torch.cat((tok_m, tok_f), dim=1)  # (B, M*18 + 72, D)
        pad_mask = None
        if mem_mask is not None:
            pad_m = (~mem_mask[:, :, None].expand(B, M, Sm)).reshape(B, M * Sm)
            pad_f = torch.zeros((B, S), dtype=torch.bool, device=z_now.device)
            pad_mask = torch.cat((pad_m, pad_f), dim=1)

        for blk in self.enc_layers:
            kv = blk(kv, kv_pad_mask=pad_mask)
        kv = self.enc_norm(kv)

        orig_all = torch.cat((orig_m.reshape(B, M * Sm, 2), orig_f), dim=1)
        dir_all = torch.cat((torch.stack((cm, sm), dim=-1).reshape(B, M * Sm, 2),
                             torch.cat((cf, sf), dim=-1)), dim=1)
        is_fut = torch.cat((torch.zeros(M * Sm, device=z_now.device), torch.ones(S, device=z_now.device)))
        return dict(tokens=kv, pad_mask=pad_mask, orig_xy=orig_all, ray_dir=dir_all, is_fut=is_fut, goal_xy=goal_xy)

    def decode_queries(self, scene: dict, query_xy: torch.Tensor) -> dict:
        B, Q, _ = query_xy.shape
        g = scene['goal_xy'][:, None, :].expand(B, Q, 2)
        diff = g - query_xy
        d_goal = torch.linalg.norm(diff, dim=-1, keepdim=True).clamp(0.0, 10.0) / 5.0
        q_rad = torch.linalg.norm(query_xy, dim=-1, keepdim=True).clamp(0.0, 6.0) / 4.0
        q_in = torch.cat((
            _fourier_2d(query_xy.clamp(-6.0, 6.0)),
            _fourier_2d(diff.clamp(-6.0, 6.0)),
            query_xy.clamp(-6.0, 6.0) / 4.0,
            diff.clamp(-8.0, 8.0) / 4.0,
            d_goal, q_rad,
            torch.atan2(diff[..., 1:2], diff[..., 0:1]) / math.pi,
        ), dim=-1)
        qh = self.q_mlp(q_in)

        dx = query_xy[:, :, None, 0] - scene['orig_xy'][:, None, :, 0]
        dy = query_xy[:, :, None, 1] - scene['orig_xy'][:, None, :, 1]
        rc = scene['ray_dir'][:, None, :, 0]
        rs = scene['ray_dir'][:, None, :, 1]
        along = (dx * rc + dy * rs).clamp(-2.0, 6.0) / 3.0
        perp = (-dx * rs + dy * rc).clamp(-3.0, 3.0) / 3.0
        dist_o = torch.sqrt(dx * dx + dy * dy + 1e-4).clamp(0.0, 8.0) / 4.0
        isf = scene['is_fut'][None, None, :].expand(B, Q, -1)
        bias = self.geo_bias(torch.stack((along, perp.abs(), perp, dist_o, isf), dim=-1)).permute(0, 3, 1, 2)

        for blk in self.dec_layers:
            qh = blk(qh, scene['tokens'], kv_pad_mask=scene['pad_mask'], attn_bias=bias)
        qh = self.dec_norm(qh)
        return dict(
            sealed_logit=self.sealed_head(qh).squeeze(-1),
            excess_m=F.softplus(self.excess_head(qh).squeeze(-1)).clamp(0.0, self.cfg.max_excess_m),
        )

    def forward(self, mem_z, mem_xy, mem_yaw, z_now, z_fut, goal_xy, query_xy, mem_mask=None):
        scene = self.encode_scene(mem_z, mem_xy, mem_yaw, z_now, z_fut, goal_xy, mem_mask=mem_mask)
        return self.decode_queries(scene, query_xy)

"""Multimodal `RGB + 360° LiDAR` Spatial JEPA (`MultiModalSpatialJEPA`).

Pure latent-space multimodal robotics world model operating strictly on raw onboard sensors:
- Front-camera DINOv2 ViT-S/14 patch tokens `(B, T, cam_h*cam_w, 384)` (48 tokens for 6x8 Go2)
- Raw 360° 720-ray LiDAR scan grouped into `36` uniform 10° azimuthal sector tokens `(B, T, 36, 44)`
- Body-frame robot odometry `(B, T, 3) = (dx_body, dy_body, dyaw)`

**Zero `(x, y)` world-model supervision, zero VideoSAUR slots, zero wall-map subtraction, zero
blob clustering, and zero hand-coded range lifting!**

Core mechanisms (exact same general JEPA recipe proven in Stage 1 & Stage 2 RGB):
1. Strictly local per-token modality encoders (`E_cam: 384->128`, `E_lid: 44->128`) projecting
   both modalities onto the same unit-RMS 128-D hypersphere (`E[z^2] = 1`), paired with EMA
   target encoders (`E_ema`) and per-modality `SIGReg` anti-collapse regularisation.
2. Unified cross-modal `ActionRelBlock` spatial Transformer over all `48 + 36 = 84` tokens using
   exact physical circular relative coordinates `(sin d_az, cos d_az, d_elev, |d_az|, same_mod, d_mod)`
   so front-camera semantic patches naturally align with co-located 360° LiDAR sectors.
3. Multi-step autoregressive latent rollout (`detach_after=3`) with `L1 + 0.5*(1 - cos)` loss
   balanced equally across modalities.
4. Clean toggles for controlled ablations: `use_cam`, `use_lidar`, `global_pool` (Multimodal LeWM),
   `use_ema`, `sigreg_weight`, `on_manifold_norm`.
"""
import copy
from dataclasses import asdict, dataclass
import math

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from go2nav.models.lewm import Embedder, SIGReg
from go2nav.models.norm import LayerNorm
from go2nav.models.spatial_jepa import ActionRelBlock, _cam_azimuths, _rms_norm

LIDAR_RAYS = 720
LIDAR_MAX_M = 6.0


def sectorize_lidar(ranges_m: np.ndarray, valid: np.ndarray, n_sectors: int = 36) -> np.ndarray:
    """Convert raw 360° LiDAR scan `(..., 720)` + `valid (..., 720)` into `(..., n_sectors, 44)` raw features.

    Zero wall subtraction, zero object detection, zero `(x, y)` coordinates: strictly raw per-sector
    inverse-range rays (`20`), linear range rays (`20`), and 4 sector summary stats (`min, med, max, valid_frac`).
    """
    orig = ranges_m.shape[:-1]
    n_rays = ranges_m.shape[-1]
    assert n_rays % n_sectors == 0, f'n_rays={n_rays} not divisible by n_sectors={n_sectors}'
    k = n_rays // n_sectors
    r = np.asarray(ranges_m, dtype=np.float32).reshape(*orig, n_sectors, k)
    v = np.asarray(valid, dtype=bool).reshape(*orig, n_sectors, k)
    r_clip = np.where(v, np.clip(r, 0.08, LIDAR_MAX_M), LIDAR_MAX_M)
    inv_r = np.where(v, 1.0 / (r_clip + 0.25), 0.0)                    # sharp resolution near 0.2-2.0 m
    lin_r = r_clip / LIDAR_MAX_M                                       # linear corridor geometry in [0, 1]
    s_min = lin_r.min(axis=-1, keepdims=True)
    s_med = np.median(lin_r, axis=-1, keepdims=True)
    s_max = lin_r.max(axis=-1, keepdims=True)
    s_vfr = v.astype(np.float32).mean(axis=-1, keepdims=True)
    return np.concatenate((inv_r, lin_r, s_min, s_med, s_max, s_vfr), axis=-1).astype(np.float32)


def lidar_sector_azimuths(n_sectors: int = 36) -> np.ndarray:
    """Exact center azimuths `(n_sectors,)` in `[-pi, pi)` matching `go2nav.perception.range.AZIMUTHS`."""
    az = np.linspace(-np.pi, np.pi, LIDAR_RAYS, endpoint=False, dtype=np.float32)
    return az.reshape(n_sectors, LIDAR_RAYS // n_sectors).mean(axis=-1)


@dataclass
class MultiModalJEPAConfig:
    cam_dim: int = 384
    cam_h: int = 6
    cam_w: int = 8
    fov_deg: float = 78.323
    cam_az_sign: float = -1.0          # Z-up right-handed Go2 yaw (+wz = turn left = +bearing on left col)
    lidar_dim: int = 44                # 20 inv_r + 20 lin_r + 4 stats for 36 sectors of 720 rays
    lidar_sectors: int = 36
    use_cam: bool = True
    use_lidar: bool = True
    global_pool: bool = False          # True = Multimodal Global-Latent LeWM baseline (1 token/frame)
    latent_dim: int = 128
    pred_dim: int = 192
    history: int = 4
    depth: int = 4
    heads: int = 6
    head_dim: int = 32
    mlp_dim: int = 384
    rel_rank: int = 16
    action_dim: int = 3
    use_ema: bool = True
    ema_decay: float = 0.996
    sigreg_weight: float = 0.05
    on_manifold_norm: bool = True
    cos_loss_weight: float = 0.5
    use_action_rel_bias: bool = True
    pushforward: bool = True
    detach_after: int = 3
    lidar_circ_conv: bool = False      # 360° circular k=3 conv in LiDAR encoder (walker-vs-wall shape context)
    innov_weight: float = 0.0          # Self-supervised temporal-innovation sector weighting (0 = uniform)
    vel_weight: float = 0.0            # Pure-latent rollout velocity-difference (Δz) matching weight (0 = off)

    @property
    def n_cam(self) -> int:
        return (self.cam_h * self.cam_w) if self.use_cam else 0

    @property
    def n_lidar(self) -> int:
        return self.lidar_sectors if self.use_lidar else 0

    @property
    def tokens(self) -> int:
        return 1 if self.global_pool else (self.n_cam + self.n_lidar)

    @property
    def z_dim(self) -> int:
        return self.latent_dim

    def to_dict(self):
        return asdict(self)


def _mm_rel_coords(cfg: MultiModalJEPAConfig) -> torch.Tensor:
    """Exact unified physical circular relative coordinates `(N, N, 6)` across camera + 360° LiDAR tokens."""
    if cfg.global_pool:
        return torch.zeros(1, 1, 6)
    az_parts, el_parts, mod_parts = [], [], []
    if cfg.use_cam:
        c_az = _cam_azimuths(cfg.cam_w, cfg.fov_deg, cfg.cam_az_sign)  # (W,)
        c_el = torch.linspace(0.5, -0.5, cfg.cam_h)                    # (H,)
        ee, aa = torch.meshgrid(c_el, c_az, indexing='ij')
        az_parts.append(aa.reshape(-1))
        el_parts.append(ee.reshape(-1))
        mod_parts.append(torch.zeros(cfg.cam_h * cfg.cam_w))
    if cfg.use_lidar:
        l_az = torch.from_numpy(lidar_sector_azimuths(cfg.lidar_sectors))
        az_parts.append(l_az)
        el_parts.append(torch.zeros(cfg.lidar_sectors))
        mod_parts.append(torch.ones(cfg.lidar_sectors))
    az = torch.cat(az_parts, dim=0)
    el = torch.cat(el_parts, dim=0)
    mod = torch.cat(mod_parts, dim=0)

    da = az[:, None] - az[None, :]
    sa, ca = torch.sin(da), torch.cos(da)
    ang_dist = torch.atan2(sa, ca).abs() / math.pi                     # [0, 1] exact circular distance
    de = el[:, None] - el[None, :]
    same_mod = (mod[:, None] == mod[None, :]).float()
    diff_mod = mod[:, None] - mod[None, :]
    return torch.stack((sa, ca, de, ang_dist, same_mod, diff_mod), dim=-1)


class LocalModalityEncoder(nn.Module):
    """Strictly local per-token JEPA encoder (`in_dim -> hidden -> out_dim`) with optional unit-RMS norm."""

    def __init__(self, in_dim: int, out_dim: int, hidden: int = 256, on_manifold_norm: bool = True):
        super().__init__()
        self.on_manifold_norm = on_manifold_norm
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.SiLU(),
            LayerNorm(hidden),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.net(x)
        return _rms_norm(z) if self.on_manifold_norm else z


class CircularLiDAREncoder(nn.Module):
    """360°-equivariant circular k=3 LiDAR sector encoder (pure-latent local walker-vs-wall context)."""

    def __init__(self, in_dim: int, out_dim: int, hidden: int = 128, on_manifold_norm: bool = True):
        super().__init__()
        self.on_manifold_norm = on_manifold_norm
        self.in_proj = nn.Sequential(nn.Linear(in_dim, hidden), nn.SiLU(), LayerNorm(hidden))
        self.conv1 = nn.Conv1d(hidden, hidden, kernel_size=3, padding=1, padding_mode='circular')
        self.norm1 = LayerNorm(hidden)
        self.conv2 = nn.Conv1d(hidden, hidden, kernel_size=3, padding=1, padding_mode='circular')
        self.norm2 = LayerNorm(hidden)
        self.out_proj = nn.Linear(hidden, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig = x.shape[:-2]
        n_sec = x.shape[-2]
        h = self.in_proj(x).reshape(-1, n_sec, self.conv1.in_channels)
        # Layer 1 circular conv (30° receptive field)
        c1 = self.conv1(h.transpose(1, 2)).transpose(1, 2)
        h = self.norm1(h + F.silu(c1))
        # Layer 2 circular conv (50° receptive field)
        c2 = self.conv2(h.transpose(1, 2)).transpose(1, 2)
        h = self.norm2(h + F.silu(c2))
        z = self.out_proj(h).reshape(*orig, n_sec, -1)
        return _rms_norm(z) if self.on_manifold_norm else z


class MultiModalEncoder(nn.Module):
    """Encodes raw camera patches and/or raw 360° LiDAR sectors into unified JEPA tokens."""

    def __init__(self, cfg: MultiModalJEPAConfig):
        super().__init__()
        self.cfg = cfg
        self.cam_enc = LocalModalityEncoder(cfg.cam_dim, cfg.latent_dim, hidden=256,
                                            on_manifold_norm=cfg.on_manifold_norm) if cfg.use_cam else None
        lid_cls = CircularLiDAREncoder if cfg.lidar_circ_conv else LocalModalityEncoder
        self.lid_enc = lid_cls(cfg.lidar_dim, cfg.latent_dim, hidden=128,
                               on_manifold_norm=cfg.on_manifold_norm) if cfg.use_lidar else None
        if cfg.global_pool:
            in_g = (cfg.cam_dim if cfg.use_cam else 0) + (cfg.lidar_dim if cfg.use_lidar else 0)
            self.global_enc = LocalModalityEncoder(in_g, cfg.latent_dim, hidden=256,
                                                   on_manifold_norm=cfg.on_manifold_norm)
        else:
            self.global_enc = None

    def forward(self, x_cam: torch.Tensor = None, x_lid: torch.Tensor = None) -> torch.Tensor:
        c = self.cfg
        if c.global_pool:
            parts = []
            if c.use_cam:
                parts.append(x_cam.mean(dim=-2, keepdim=True))         # (B, T, 1, cam_dim)
            if c.use_lidar:
                parts.append(x_lid.mean(dim=-2, keepdim=True))         # (B, T, 1, lidar_dim)
            return self.global_enc(torch.cat(parts, dim=-1))           # (B, T, 1, D)
        parts = []
        if c.use_cam:
            parts.append(self.cam_enc(x_cam))                          # (B, T, N_cam, D)
        if c.use_lidar:
            parts.append(self.lid_enc(x_lid))                          # (B, T, N_lid, D)
        return torch.cat(parts, dim=-2)                                # (B, T, N_tot, D)


class MultiModalSpatialJEPA(nn.Module):
    """Unified Multimodal `RGB + 360° LiDAR` Spatial JEPA."""

    def __init__(self, config: MultiModalJEPAConfig):
        super().__init__()
        self.config = c = config
        if not (c.use_cam or c.use_lidar):
            raise ValueError('At least one of use_cam or use_lidar must be True')
        self.register_buffer('action_mean', torch.zeros(c.action_dim))
        self.register_buffer('action_std', torch.ones(c.action_dim))
        self.register_buffer('rel_feat', _mm_rel_coords(c), persistent=False)

        self.encoder = MultiModalEncoder(c)
        self.target_encoder = copy.deepcopy(self.encoder) if c.use_ema else self.encoder
        if c.use_ema:
            for p in self.target_encoder.parameters():
                p.requires_grad_(False)

        z_d = c.z_dim
        self.inp = nn.Sequential(nn.Linear(z_d, c.pred_dim), LayerNorm(c.pred_dim))
        self.action_encoder = Embedder(c.action_dim, 10, c.pred_dim, 4)
        self.pos_t = nn.Parameter(torch.randn(1, c.history, 1, c.pred_dim) * 0.02)
        self.pos_s = nn.Parameter(torch.randn(1, 1, c.tokens, c.pred_dim) * 0.02)
        self.blocks = nn.ModuleList([
            ActionRelBlock(c.pred_dim, c.heads, c.head_dim, c.mlp_dim,
                           c.use_action_rel_bias, c.rel_rank, c.tokens, use_yaw_geom=False)
            for _ in range(c.depth)
        ])
        self.out_norm = LayerNorm(c.pred_dim)
        self.out = nn.Linear(c.pred_dim, z_d)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

        self.sigreg = SIGReg() if c.sigreg_weight > 0.0 else None

    def set_action_stats(self, mean, std):
        self.action_mean.copy_(torch.as_tensor(mean, dtype=torch.float32, device=self.action_mean.device))
        self.action_std.copy_(torch.as_tensor(std, dtype=torch.float32, device=self.action_std.device).clamp(min=1e-4))

    def norm_actions(self, actions: torch.Tensor) -> torch.Tensor:
        return (actions - self.action_mean.to(dtype=actions.dtype)) / self.action_std.to(dtype=actions.dtype)

    def encode(self, x_cam: torch.Tensor = None, x_lid: torch.Tensor = None, target: bool = False) -> torch.Tensor:
        enc = self.target_encoder if (target and self.config.use_ema) else self.encoder
        if target and self.config.use_ema:
            with torch.no_grad():
                return enc(x_cam, x_lid)
        return enc(x_cam, x_lid)

    @torch.no_grad()
    def update_ema(self):
        if not self.config.use_ema:
            return
        tau = self.config.ema_decay
        for p_o, p_t in zip(self.encoder.parameters(), self.target_encoder.parameters()):
            p_t.data.mul_(tau).add_(p_o.data, alpha=1.0 - tau)

    def predict_latent(self, z: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        c = self.config
        b, t, n, _ = z.shape
        cond = self.action_encoder(self.norm_actions(actions))         # (B, T, pred_dim)
        h = (self.inp(z) + self.pos_t[:, :t] + self.pos_s).reshape(b, t * n, -1)
        frame_idx = torch.arange(t, device=z.device).repeat_interleave(n)
        causal_mask = frame_idx[:, None] >= frame_idx[None, :]
        rel = self.rel_feat.to(dtype=h.dtype)
        for blk in self.blocks:
            h = blk(h, cond, causal_mask, rel, t, n)
        delta = self.out(self.out_norm(h)).reshape(b, t, n, -1)
        out = z + delta
        return _rms_norm(out) if c.on_manifold_norm else out

    def rollout_latent(self, z_hist: torch.Tensor, actions: torch.Tensor, steps: int,
                       detach_feedback: bool = False, detach_after: int = None) -> torch.Tensor:
        n = self.config.history
        da = self.config.detach_after if detach_after is None else detach_after
        if z_hist.size(1) != n or actions.size(1) < n - 1 + steps:
            raise ValueError(f'{n} history frames and {n - 1 + steps} actions required')
        seq, preds = z_hist, []
        for k in range(steps):
            nxt = self.predict_latent(seq[:, -n:], actions[:, k:k + n])[:, -1:]
            preds.append(nxt)
            fb = nxt.detach() if (detach_feedback and (k + 1) >= da) else nxt
            seq = torch.cat((seq, fb), dim=1)
        return torch.cat(preds, dim=1)


def _pair_loss(pred: torch.Tensor, tgt: torch.Tensor, cos_w: float) -> torch.Tensor:
    l1 = (pred - tgt).abs().mean(dim=-1)
    if cos_w > 0.0:
        l_cos = 1.0 - F.cosine_similarity(pred.float(), tgt.float(), dim=-1)
        return l1 + cos_w * l_cos.to(dtype=l1.dtype)
    return l1


def _innov_weights(delta_norm: torch.Tensor, innov_weight: float) -> torch.Tensor:
    """Self-supervised per-sector innovation weights normalized to exact mean 1.0 across tokens."""
    rel = delta_norm.float() / delta_norm.float().mean(dim=-1, keepdim=True).clamp_min(1e-4)
    w = 1.0 + float(innov_weight) * (rel - 1.0).clamp_min(0.0)
    return (w / w.mean(dim=-1, keepdim=True).clamp_min(1e-4)).to(dtype=delta_norm.dtype)


def _velocity_loss(pred_seq: torch.Tensor, tgt_seq: torch.Tensor,
                   anchor_pred: torch.Tensor, anchor_tgt: torch.Tensor) -> torch.Tensor:
    """Pure-latent step-to-step velocity difference (`Δz_t = z_t - z_{t-1}`) L1 + dense-masked cosine loss."""
    p_prev = torch.cat((anchor_pred, pred_seq[..., :-1, :, :]), dim=-3)
    t_prev = torch.cat((anchor_tgt, tgt_seq[..., :-1, :, :]), dim=-3)
    dp = pred_seq - p_prev
    dt = tgt_seq - t_prev
    l1 = (dp - dt).abs().mean()
    w_act = (dt.float().norm(dim=-1) > 0.05).float()
    c_vel = 1.0 - F.cosine_similarity(dp.float(), dt.float(), dim=-1, eps=1e-6)
    l_cos = ((c_vel * w_act).sum() / w_act.sum().clamp_min(1.0)).to(dtype=l1.dtype)
    return l1 + 0.5 * l_cos


def mm_episode_losses(world: MultiModalSpatialJEPA, x_cam: torch.Tensor, x_lid: torch.Tensor,
                      actions: torch.Tensor, rollout_steps: int) -> dict:
    """Pure latent-space multimodal JEPA losses (balanced across camera & 360° LiDAR, ZERO `(x, y)` labels!)."""
    c = world.config
    n = c.history
    xc_ctx = x_cam[:, :n] if c.use_cam else None
    xl_ctx = x_lid[:, :n] if c.use_lidar else None
    xc_tgt = x_cam[:, 1:n + rollout_steps] if c.use_cam else None
    xl_tgt = x_lid[:, 1:n + rollout_steps] if c.use_lidar else None

    z_ctx = world.encode(xc_ctx, xl_ctx, target=False)
    z_tgt = world.encode(xc_tgt, xl_tgt, target=True).detach()
    z_tgt_ro = z_tgt[:, n - 1:n - 1 + rollout_steps]

    pred_tf = world.predict_latent(z_ctx, actions[:, :n])
    rolled = world.rollout_latent(z_ctx, actions, rollout_steps, detach_feedback=c.pushforward,
                                  detach_after=c.detach_after)

    l_tf_tok = _pair_loss(pred_tf, z_tgt[:, :n], c.cos_loss_weight)    # (B, n, N)
    l_ro_tok = _pair_loss(rolled, z_tgt_ro, c.cos_loss_weight)         # (B, S, N)

    if c.innov_weight > 0.0:
        # Self-supervised temporal innovation from frozen EMA targets (mean weight = 1.0 per frame)
        z_prev_ro = z_tgt[:, n - 2:n - 2 + rollout_steps]
        w_ro = _innov_weights((z_tgt_ro - z_prev_ro).norm(dim=-1), c.innov_weight)
        l_ro_tok = l_ro_tok * w_ro
        z_prev_tf = torch.cat((z_ctx[:, :1].detach(), z_tgt[:, :n - 1]), dim=1)
        w_tf = _innov_weights((z_tgt[:, :n] - z_prev_tf).norm(dim=-1), c.innov_weight)
        l_tf_tok = l_tf_tok * w_tf

    if (not c.global_pool) and c.use_cam and c.use_lidar:
        nc = c.n_cam
        loss_pred = 0.5 * l_tf_tok[..., :nc].mean() + 0.5 * l_tf_tok[..., nc:].mean()
        loss_roll = 0.5 * l_ro_tok[..., :nc].mean() + 0.5 * l_ro_tok[..., nc:].mean()
    else:
        loss_pred = l_tf_tok.mean()
        loss_roll = l_ro_tok.mean()

    if c.vel_weight > 0.0:
        loss_vel = _velocity_loss(rolled, z_tgt_ro, z_ctx[:, -1:].detach(), z_tgt[:, n - 2:n - 1])
    else:
        loss_vel = actions.new_zeros(())

    if world.sigreg is not None:
        if (not c.global_pool) and c.use_cam and c.use_lidar:
            nc, nl = c.n_cam, c.n_lidar
            zc_f = z_ctx[:, :, :nc].float().permute(1, 0, 2, 3).reshape(n, -1, c.z_dim)
            zl_f = z_ctx[:, :, nc:].float().permute(1, 0, 2, 3).reshape(n, -1, c.z_dim)
            loss_sig = 0.5 * (world.sigreg(zc_f) / float(nc)) + 0.5 * (world.sigreg(zl_f) / float(nl))
        else:
            zf = z_ctx.float().permute(1, 0, 2, 3).reshape(n, -1, c.z_dim)
            loss_sig = world.sigreg(zf) / float(z_ctx.shape[2])
    else:
        loss_sig = actions.new_zeros(())

    total = loss_pred + loss_roll + c.vel_weight * loss_vel + c.sigreg_weight * loss_sig
    return dict(world=total, pred=loss_pred, rollout=loss_roll, vel=loss_vel, sigreg=loss_sig)


def mm_cf_branch_losses(world: MultiModalSpatialJEPA, x_lid_hist: torch.Tensor, x_lid_fut: torch.Tensor,
                        actions: torch.Tensor, x_cam_hist: torch.Tensor = None, x_cam_fut: torch.Tensor = None,
                        cf_weight: float = 1.5) -> dict:
    """Pure-latent counterfactual branch-contrast losses from shared history across `K` candidate action tapes.

    Args:
        x_lid_hist: `(B, h, N_lid, D_lid)` shared raw LiDAR history.
        x_lid_fut:  `(B, K, S, N_lid, D_lid)` counterfactual future raw LiDAR scans under `K` tapes.
        actions:    `(B, K, h - 1 + S, 3)` body-frame odometry per branch (`[hist_acts, fut_acts]`).
    Zero `(x, y)` supervision, zero clearance labels, zero slots — strictly pure latent-space JEPA!
    """
    c = world.config
    b, k_br, steps = x_lid_fut.shape[:3]
    n_h = c.history
    xc_h = x_cam_hist if c.use_cam else None
    xl_h = x_lid_hist if c.use_lidar else None
    z_hist = world.encode(xc_h, xl_h, target=False)                    # (B, h, N, D)

    xc_f = x_cam_fut.reshape(b * k_br, steps, *x_cam_fut.shape[3:]) if (c.use_cam and x_cam_fut is not None) else None
    xl_f = x_lid_fut.reshape(b * k_br, steps, *x_lid_fut.shape[3:]) if c.use_lidar else None
    z_tgt = world.encode(xc_f, xl_f, target=True).detach().reshape(b, k_br, steps, c.tokens, c.z_dim)

    z_rep = z_hist[:, None].expand(b, k_br, n_h, c.tokens, c.z_dim).reshape(b * k_br, n_h, c.tokens, c.z_dim)
    act_flat = actions.reshape(b * k_br, actions.shape[2], 3)
    rolled = world.rollout_latent(z_rep, act_flat, steps, detach_feedback=c.pushforward,
                                  detach_after=c.detach_after).reshape(b, k_br, steps, c.tokens, c.z_dim)

    l_ro_tok = _pair_loss(rolled, z_tgt, c.cos_loss_weight)
    z_anc_t = None
    if c.innov_weight > 0.0 or c.vel_weight > 0.0:
        xc_a = xc_h[:, -1:] if xc_h is not None else None
        xl_a = xl_h[:, -1:] if xl_h is not None else None
        z_anc_t = world.encode(xc_a, xl_a, target=True).detach()[:, None].expand(b, k_br, 1, c.tokens, c.z_dim)
    if c.innov_weight > 0.0:
        z_prev = torch.cat((z_anc_t, z_tgt[:, :, :-1]), dim=2)
        l_ro_tok = l_ro_tok * _innov_weights((z_tgt - z_prev).norm(dim=-1), c.innov_weight)
    loss_roll = l_ro_tok.mean()

    if c.vel_weight > 0.0:
        z_anc_p = z_hist[:, -1:].detach()[:, None].expand(b, k_br, 1, c.tokens, c.z_dim)
        loss_vel = _velocity_loss(rolled, z_tgt, z_anc_p, z_anc_t)
    else:
        loss_vel = actions.new_zeros(())

    # Pairwise pure-latent counterfactual branch difference loss across all K*(K-1)/2 pairs
    cf_l1_sum, cf_cos_sum, n_pairs = actions.new_zeros(()), actions.new_zeros(()), 0
    for i in range(k_br):
        for j in range(i + 1, k_br):
            dp = rolled[:, i] - rolled[:, j]
            dt = z_tgt[:, i] - z_tgt[:, j]
            l1_tok = (dp - dt).abs().mean(dim=-1)
            dt_n = dt.float().norm(dim=-1)
            if c.innov_weight > 0.0:
                l1_tok = l1_tok * _innov_weights(dt_n, c.innov_weight)
            cf_l1_sum = cf_l1_sum + l1_tok.mean()
            # Focus directional cosine on tokens that actually diverge between branches (dense mask -> no nonzero/IndexBackward)
            w_act = (dt_n > 0.05).float()
            c_ij = 1.0 - F.cosine_similarity(dp.float(), dt.float(), dim=-1, eps=1e-6)
            cf_cos_sum = cf_cos_sum + ((c_ij * w_act).sum() / w_act.sum().clamp_min(1.0)).to(dtype=cf_l1_sum.dtype)
            n_pairs += 1
    loss_cf = (cf_l1_sum + 0.5 * cf_cos_sum) / max(n_pairs, 1)

    if world.sigreg is not None:
        zf = z_hist.float().permute(1, 0, 2, 3).reshape(n_h, -1, c.z_dim)
        loss_sig = world.sigreg(zf) / float(z_hist.shape[2])
    else:
        loss_sig = actions.new_zeros(())

    total = loss_roll + cf_weight * loss_cf + c.vel_weight * loss_vel + c.sigreg_weight * loss_sig
    return dict(world=total, rollout=loss_roll, cf=loss_cf, vel=loss_vel, sigreg=loss_sig)

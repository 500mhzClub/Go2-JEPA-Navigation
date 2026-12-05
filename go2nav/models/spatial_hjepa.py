"""Pure-Latent 2-Level Spatial H-JEPA (`L1 = 0.4 s`, `L2 = 1.6 s`, stride `4`, full `6.4 s` horizon).

Stacks a coarse spatial JEPA (`L2`, stride `4` = `1.6 s` per step, `4` steps = `6.4 s`) directly on top
of our proven fine 360° LiDAR Spatial JEPA (`L1`, `0.4 s` per step, `8` steps = `3.2 s`), combining:
- Uniform stride `4` hierarchy (Zhang et al., H-JEPA `arXiv:2610.06805`),
- Preserved `36`-sector spatial tokens at BOTH L1 and L2 (zero global pooling collapse),
- Strictly local per-token state encoders (`E1`, `E2`) with EMA targets (`E1_ema`, `E2_ema`),
  unit-RMS hypersphere normalisation (`E[z^2] = 1`), and `SIGReg` anti-collapse at every level,
- Macro-action encoder (`M2`) pooling `4` consecutive L1 body-odometry steps (+ composed net displacement)
  with H-JEPA inverse-dynamics and action-SIGReg regularisation,
- Pure-latent counterfactual branch-contrast losses at BOTH L1 (`0.4-3.2 s`) and L2 (`1.6-6.4 s`).

**Zero `(x, y)` supervision, zero `sealed` labels, zero slots, zero wall-map subtraction inside H-JEPA!**
"""
import copy
from dataclasses import asdict, dataclass
import math

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from go2nav.models.lewm import SIGReg
from go2nav.models.mm_spatial_jepa import (
    MultiModalJEPAConfig,
    MultiModalSpatialJEPA,
    _pair_loss,
    mm_cf_branch_losses,
    mm_episode_losses,
)
from go2nav.models.norm import LayerNorm
from go2nav.models.spatial_jepa import ActionRelBlock, _rms_norm


@dataclass
class SpatialHJEPAConfig:
    # Level 1 (0.4 s step, 36 spatial 360° LiDAR tokens)
    lidar_sectors: int = 36
    lidar_dim: int = 44
    z_dim: int = 128
    l1_history: int = 4
    l1_pred_dim: int = 192
    l1_depth: int = 4
    l1_heads: int = 6
    l1_head_dim: int = 32
    l1_mlp_dim: int = 384

    # Level 2 (1.6 s step, stride 4 from L1 -> 4 steps = 6.4 s!)
    l2_stride: int = 4
    l2_context: int = 2                # 2 L2 states (t=-1.6s, 0.0s)
    l2_macro_dim: int = 16
    l2_pred_dim: int = 192
    l2_depth: int = 4
    l2_heads: int = 6
    l2_head_dim: int = 32
    l2_mlp_dim: int = 384

    # Optional Level 3 (6.4 s step, stride 4 from L2 -> 1 step = 6.4 s, 2 steps = 12.8 s!)
    use_l3: bool = False
    l3_stride: int = 4
    l3_context: int = 2                # 2 L3 states (t=-6.4s, 0.0s)
    l3_macro_dim: int = 16
    l3_pred_dim: int = 192
    l3_depth: int = 4
    l3_heads: int = 6
    l3_head_dim: int = 32
    l3_mlp_dim: int = 384

    rel_rank: int = 16
    ema_decay: float = 0.996
    use_ema: bool = True
    on_manifold_norm: bool = True
    cos_loss_weight: float = 0.5
    sigreg_weight: float = 0.05
    action_sigreg_weight: float = 0.02
    inverse_weight: float = 0.1
    detach_after_l1: int = 3
    detach_after_l2: int = 2
    detach_after_l3: int = 2
    pushforward: bool = True
    l1_grad_scale: float = 1.0         # 0.0 = stop-gradient (sg) from L2/L3 into E1; 0.1 = soft damping; 1.0 = full
    lidar_circ_conv: bool = False      # 360° circular k=3 conv inside E1 (walker-vs-wall shape context)
    l1_innov_weight: float = 0.0       # Self-supervised temporal-innovation weighting on L1 losses
    l1_vel_weight: float = 0.0         # Pure-latent L1 rollout velocity (Δz) matching weight

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


def _scale_grad(x: torch.Tensor, scale: float) -> torch.Tensor:
    """Identity in forward pass; scales backward gradient by `scale` (`0.0` = exact stop-gradient)."""
    if scale <= 0.0:
        return x.detach()
    if scale >= 1.0:
        return x
    return x * float(scale) + x.detach() * (1.0 - float(scale))


def compose_body_odometry(acts: torch.Tensor) -> torch.Tensor:
    """Compose `stride` consecutive body-frame odometry steps `(..., stride, 3)` into net `(dx, dy, dyaw)`."""
    dx = acts[..., 0]
    dy = acts[..., 1]
    dyaw = acts[..., 2]
    # Cumulative heading before each step
    yaw_prev = torch.cumsum(dyaw, dim=-1) - dyaw
    mid = yaw_prev + 0.5 * dyaw
    cm, sm = torch.cos(mid), torch.sin(mid)
    net_x = (cm * dx - sm * dy).sum(dim=-1)
    net_y = (sm * dx + cm * dy).sum(dim=-1)
    net_yaw = torch.atan2(torch.sin(dyaw.sum(dim=-1)), torch.cos(dyaw.sum(dim=-1)))
    return torch.stack((net_x, net_y, net_yaw), dim=-1)


class CoarseSpatialEncoder(nn.Module):
    """Strictly local per-token L1 -> L2 spatial encoder (preserves 36-sector spatial geometry)."""

    def __init__(self, z_dim: int, hidden: int = 256, on_manifold_norm: bool = True):
        super().__init__()
        self.on_manifold_norm = on_manifold_norm
        self.net = nn.Sequential(
            LayerNorm(z_dim),
            nn.Linear(z_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, z_dim),
        )
        self.norm = LayerNorm(z_dim)

    def forward(self, z1: torch.Tensor) -> torch.Tensor:
        out = self.norm(z1 + self.net(z1))
        return _rms_norm(out) if self.on_manifold_norm else out


class CoarseSpatialLevel(nn.Module):
    """Coarse spatial JEPA level (`L2 = 1.6 s` or `L3 = 6.4 s`, `36` spatial tokens, stride `4`)."""

    def __init__(self, z_dim: int, n_tok: int, stride: int, context: int, lower_act_dim: int,
                 macro_dim: int, pred_dim: int, depth: int, heads: int, head_dim: int, mlp_dim: int,
                 rel_rank: int, rel_feat: torch.Tensor, ema_decay: float = 0.996, use_ema: bool = True,
                 on_manifold_norm: bool = True, detach_after: int = 2, is_raw_odom: bool = True):
        super().__init__()
        self.stride = stride
        self.context = context
        self.lower_act_dim = lower_act_dim
        self.macro_dim = macro_dim
        self.ema_decay = ema_decay
        self.use_ema = use_ema
        self.on_manifold_norm = on_manifold_norm
        self.detach_after = detach_after
        self.is_raw_odom = is_raw_odom

        self.encoder = CoarseSpatialEncoder(z_dim, hidden=256, on_manifold_norm=on_manifold_norm)
        self.target_encoder = copy.deepcopy(self.encoder) if use_ema else self.encoder
        if use_ema:
            for p in self.target_encoder.parameters():
                p.requires_grad_(False)

        # Macro-action encoder: stride * lower_act_dim + 3 composed net displacement -> macro_dim
        raw_act_d = stride * lower_act_dim + 3
        self.macro_encoder = nn.Sequential(
            nn.Linear(raw_act_d, 64),
            nn.GELU(),
            nn.Linear(64, macro_dim),
            LayerNorm(macro_dim),
        )
        self.macro_embed = nn.Sequential(
            nn.Linear(macro_dim, pred_dim),
            nn.SiLU(),
            nn.Linear(pred_dim, pred_dim),
        )
        self.inverse = nn.Sequential(
            nn.Linear(2 * z_dim, 256),
            nn.GELU(),
            nn.Linear(256, macro_dim),
        )

        self.inp = nn.Linear(z_dim, pred_dim)
        self.pos_t = nn.Parameter(torch.randn(1, context, 1, pred_dim) * 0.02)
        self.pos_s = nn.Parameter(torch.randn(1, 1, n_tok, pred_dim) * 0.02)
        self.register_buffer('rel_feat', rel_feat.clone(), persistent=False)
        self.blocks = nn.ModuleList([
            ActionRelBlock(pred_dim, heads, head_dim, mlp_dim, True, rel_rank, n_tok, use_yaw_geom=False)
            for _ in range(depth)
        ])
        self.out_norm = LayerNorm(pred_dim)
        self.out = nn.Linear(pred_dim, z_dim)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def encode(self, z_low: torch.Tensor, target: bool = False) -> torch.Tensor:
        enc = self.target_encoder if (target and self.use_ema) else self.encoder
        return enc(z_low)

    def update_ema(self):
        if not self.use_ema:
            return
        tau = self.ema_decay
        for p_o, p_t in zip(self.encoder.parameters(), self.target_encoder.parameters()):
            p_t.data.mul_(tau).add_(p_o.data, alpha=1.0 - tau)

    def encode_macro(self, lower_actions: torch.Tensor, raw_l1_actions: torch.Tensor = None) -> torch.Tensor:
        """Group `(B, T_hi * stride, lower_act_dim)` lower actions + composed net displacement -> `(B, T_hi, macro_dim)`."""
        b, n, a_d = lower_actions.shape
        s = self.stride
        if n % s != 0:
            raise ValueError(f'{n} lower actions not divisible by stride {s}')
        t_hi = n // s
        scale = torch.tensor([0.25, 0.25, 0.40], device=lower_actions.device, dtype=torch.float32)
        if self.is_raw_odom:
            blk = lower_actions.float().reshape(b, t_hi, s, 3)
            net = compose_body_odometry(blk) / (scale * float(s))
            flat = torch.cat(((blk / scale).reshape(b, t_hi, s * 3), net), dim=-1)
        else:
            blk = lower_actions.float().reshape(b, t_hi, s * a_d)
            if raw_l1_actions is not None:
                # raw_l1_actions: (B, T_hi * period, 3) -> compose exact net displacement over full coarse step
                per = raw_l1_actions.shape[1] // t_hi
                r_blk = raw_l1_actions.float().reshape(b, t_hi, per, 3)
                net = compose_body_odometry(r_blk) / (scale * float(per))
            else:
                net = blk.new_zeros((b, t_hi, 3))
            flat = torch.cat((blk, net), dim=-1)
        return self.macro_encoder(flat)

    def predict(self, z: torch.Tensor, macros: torch.Tensor) -> torch.Tensor:
        b, t, n, _ = z.shape
        cond = self.macro_embed(macros)
        h = (self.inp(z) + self.pos_t[:, :t] + self.pos_s).reshape(b, t * n, -1)
        frame_idx = torch.arange(t, device=z.device).repeat_interleave(n)
        causal_mask = frame_idx[:, None] >= frame_idx[None, :]
        rel = self.rel_feat.to(dtype=h.dtype)
        for blk in self.blocks:
            h = blk(h, cond, causal_mask, rel, t, n)
        delta = self.out(self.out_norm(h)).reshape(b, t, n, -1)
        out = z + delta
        return _rms_norm(out) if self.on_manifold_norm else out

    def rollout(self, z_hist: torch.Tensor, macros: torch.Tensor, steps: int,
                detach_feedback: bool = False, detach_after: int = None) -> torch.Tensor:
        n = self.context
        da = self.detach_after if detach_after is None else detach_after
        if z_hist.size(1) != n or macros.size(1) < n - 1 + steps:
            raise ValueError(f'{n} context states and {n - 1 + steps} macro-actions required')
        seq, preds = z_hist, []
        for k in range(steps):
            nxt = self.predict(seq[:, -n:], macros[:, k:k + n])[:, -1:]
            preds.append(nxt)
            fb = nxt.detach() if (detach_feedback and (k + 1) >= da) else nxt
            seq = torch.cat((seq, fb), dim=1)
        return torch.cat(preds, dim=1)

    def infer_macro(self, z: torch.Tensor) -> torch.Tensor:
        m = z.mean(dim=-2)
        pairs = torch.cat((m[:, :-1], m[:, 1:] - m[:, :-1]), dim=-1)
        return self.inverse(pairs)


class SpatialHJEPA(nn.Module):
    """2-Level (`0.4 / 1.6 s`) or 3-Level (`0.4 / 1.6 / 6.4 s`) Pure-Latent Spatial H-JEPA."""

    def __init__(self, cfg: SpatialHJEPAConfig = None):
        super().__init__()
        self.cfg = cfg or SpatialHJEPAConfig()
        c = self.cfg
        l1_cfg = MultiModalJEPAConfig(
            use_cam=False,
            use_lidar=True,
            lidar_sectors=c.lidar_sectors,
            lidar_dim=c.lidar_dim,
            latent_dim=c.z_dim,
            pred_dim=c.l1_pred_dim,
            history=c.l1_history,
            depth=c.l1_depth,
            heads=c.l1_heads,
            head_dim=c.l1_head_dim,
            mlp_dim=c.l1_mlp_dim,
            rel_rank=c.rel_rank,
            ema_decay=c.ema_decay,
            use_ema=c.use_ema,
            on_manifold_norm=c.on_manifold_norm,
            cos_loss_weight=c.cos_loss_weight,
            sigreg_weight=c.sigreg_weight,
            detach_after=c.detach_after_l1,
            pushforward=c.pushforward,
            lidar_circ_conv=c.lidar_circ_conv,
            innov_weight=c.l1_innov_weight,
            vel_weight=c.l1_vel_weight,
        )
        self.l1 = MultiModalSpatialJEPA(l1_cfg)
        self.l2 = CoarseSpatialLevel(
            z_dim=c.z_dim, n_tok=c.lidar_sectors, stride=c.l2_stride, context=c.l2_context,
            lower_act_dim=3, macro_dim=c.l2_macro_dim, pred_dim=c.l2_pred_dim, depth=c.l2_depth,
            heads=c.l2_heads, head_dim=c.l2_head_dim, mlp_dim=c.l2_mlp_dim, rel_rank=c.rel_rank,
            rel_feat=self.l1.rel_feat, ema_decay=c.ema_decay, use_ema=c.use_ema,
            on_manifold_norm=c.on_manifold_norm, detach_after=c.detach_after_l2, is_raw_odom=True,
        )
        if c.use_l3:
            self.l3 = CoarseSpatialLevel(
                z_dim=c.z_dim, n_tok=c.lidar_sectors, stride=c.l3_stride, context=c.l3_context,
                lower_act_dim=c.l2_macro_dim, macro_dim=c.l3_macro_dim, pred_dim=c.l3_pred_dim,
                depth=c.l3_depth, heads=c.l3_heads, head_dim=c.l3_head_dim, mlp_dim=c.l3_mlp_dim,
                rel_rank=c.rel_rank, rel_feat=self.l1.rel_feat, ema_decay=c.ema_decay, use_ema=c.use_ema,
                on_manifold_norm=c.on_manifold_norm, detach_after=c.detach_after_l3, is_raw_odom=False,
            )
        else:
            self.l3 = None
        self.sigreg = SIGReg() if (c.sigreg_weight > 0.0 or c.action_sigreg_weight > 0.0) else None

    def encode_l1(self, x_lid: torch.Tensor, target: bool = False) -> torch.Tensor:
        return self.l1.encode(None, x_lid, target=target)

    def encode_l2(self, x_lid: torch.Tensor, target: bool = False) -> torch.Tensor:
        z1 = self.encode_l1(x_lid, target=target)
        if not target:
            z1 = _scale_grad(z1, self.cfg.l1_grad_scale)
        return self.l2.encode(z1, target=target)

    def encode_l3(self, x_lid: torch.Tensor, target: bool = False) -> torch.Tensor:
        if self.l3 is None:
            raise RuntimeError('SpatialHJEPA configured with use_l3=False')
        z2 = self.encode_l2(x_lid, target=target)
        return self.l3.encode(z2, target=target)

    def encode_macros_l3(self, l1_actions: torch.Tensor) -> torch.Tensor:
        """Map `(B, T3 * 16, 3)` L1 odometry -> L2 macros -> `(B, T3, l3_macro_dim)` L3 macros."""
        m2 = self.l2.encode_macro(l1_actions)
        return self.l3.encode_macro(m2, raw_l1_actions=l1_actions)

    def update_ema(self):
        self.l1.update_ema()
        self.l2.update_ema()
        if self.l3 is not None:
            self.l3.update_ema()


def hjepa_l2_episode_losses(model: SpatialHJEPA, x_lid_l2: torch.Tensor, l1_actions: torch.Tensor,
                            l2_steps: int) -> dict:
    """Pure-latent L2 (`1.6 s`) observational clip losses: teacher-forced + `l2_steps` rollout +
    SIGReg + inverse dynamics + action-SIGReg.

    Args:
        x_lid_l2:   `(B, context + l2_steps, 36, 44)` raw LiDAR frames spaced by `1.6 s` (`stride=4`).
        l1_actions: `(B, (context + l2_steps - 1) * stride, 3)` consecutive L1 body odometry steps.
    """
    c = model.cfg
    n = c.l2_context
    z2_ctx = model.encode_l2(x_lid_l2[:, :n], target=False)
    z2_tgt = model.encode_l2(x_lid_l2[:, 1:n + l2_steps], target=True).detach()
    z2_all_online = torch.cat((z2_ctx, model.encode_l2(x_lid_l2[:, n:n + l2_steps], target=False)), dim=1)

    macros = model.l2.encode_macro(l1_actions)                         # (B, n - 1 + l2_steps, M)
    # Teacher-forced over first n states (needs n macro-actions: macros[:, :n])
    pred_tf = model.l2.predict(z2_ctx, macros[:, :n])
    rolled = model.l2.rollout(z2_ctx, macros, l2_steps, detach_feedback=c.pushforward,
                              detach_after=c.detach_after_l2)

    loss_pred = _pair_loss(pred_tf, z2_tgt[:, :n], c.cos_loss_weight).mean()
    loss_roll = _pair_loss(rolled, z2_tgt[:, n - 1:n - 1 + l2_steps], c.cos_loss_weight).mean()
    loss_inv = F.mse_loss(model.l2.infer_macro(z2_all_online), macros.detach())

    if model.sigreg is not None:
        zf = z2_ctx.float().permute(1, 0, 2, 3).reshape(n, -1, c.z_dim)
        loss_sig = model.sigreg(zf) / float(c.lidar_sectors)
        loss_asig = model.sigreg(macros.float().transpose(0, 1))
    else:
        loss_sig = loss_asig = l1_actions.new_zeros(())

    total = (loss_pred + loss_roll + c.sigreg_weight * loss_sig
             + c.inverse_weight * loss_inv + c.action_sigreg_weight * loss_asig)
    return dict(world=total, pred=loss_pred, rollout=loss_roll, inv=loss_inv, sigreg=loss_sig, asig=loss_asig)


def hjepa_l2_cf_branch_losses(model: SpatialHJEPA, x_lid_hist_l2: torch.Tensor, x_lid_fut_l2: torch.Tensor,
                              l1_actions: torch.Tensor, cf_weight: float = 1.5) -> dict:
    """Pure-latent L2 (`1.6 s` -> `6.4 s`) counterfactual branch-contrast losses from shared L2 history.

    Args:
        x_lid_hist_l2: `(B, l2_context, 36, 44)` shared L2 history (`t = -1.6 s, 0.0 s`).
        x_lid_fut_l2:  `(B, K, S2, 36, 44)` counterfactual future L2 scans (`t = +1.6, 3.2, 4.8, 6.4 s`).
        l1_actions:    `(B, K, (l2_context - 1 + S2) * stride, 3)` L1 odometry per branch.
    """
    c = model.cfg
    b, k_br, s2 = x_lid_fut_l2.shape[:3]
    n = c.l2_context

    z2_hist = model.encode_l2(x_lid_hist_l2, target=False)             # (B, n, 36, D)
    z2_tgt = model.encode_l2(x_lid_fut_l2.reshape(b * k_br, s2, *x_lid_fut_l2.shape[3:]), target=True).detach()
    z2_tgt = z2_tgt.reshape(b, k_br, s2, c.lidar_sectors, c.z_dim)

    macros = model.l2.encode_macro(l1_actions.reshape(b * k_br, -1, 3))
    z2_rep = z2_hist[:, None].expand(b, k_br, n, c.lidar_sectors, c.z_dim).reshape(b * k_br, n, c.lidar_sectors, c.z_dim)
    rolled = model.l2.rollout(z2_rep, macros, s2, detach_feedback=c.pushforward,
                              detach_after=c.detach_after_l2).reshape(b, k_br, s2, c.lidar_sectors, c.z_dim)

    loss_roll = _pair_loss(rolled, z2_tgt, c.cos_loss_weight).mean()

    cf_l1, cf_cos, n_pairs = l1_actions.new_zeros(()), l1_actions.new_zeros(()), 0
    for i in range(k_br):
        for j in range(i + 1, k_br):
            dp = rolled[:, i] - rolled[:, j]
            dt = z2_tgt[:, i] - z2_tgt[:, j]
            cf_l1 = cf_l1 + (dp - dt).abs().mean()
            w_act = (dt.float().norm(dim=-1) > 0.05).float()
            c_ij = 1.0 - F.cosine_similarity(dp.float(), dt.float(), dim=-1, eps=1e-6)
            cf_cos = cf_cos + ((c_ij * w_act).sum() / w_act.sum().clamp_min(1.0)).to(dtype=cf_l1.dtype)
            n_pairs += 1
    loss_cf = (cf_l1 + 0.5 * cf_cos) / max(n_pairs, 1)

    if model.sigreg is not None:
        zf = z2_hist.float().permute(1, 0, 2, 3).reshape(n, -1, c.z_dim)
        loss_sig = model.sigreg(zf) / float(c.lidar_sectors)
        loss_asig = model.sigreg(macros.float().transpose(0, 1))
    else:
        loss_sig = loss_asig = l1_actions.new_zeros(())

    total = loss_roll + cf_weight * loss_cf + c.sigreg_weight * loss_sig + c.action_sigreg_weight * loss_asig
    return dict(world=total, rollout=loss_roll, cf=loss_cf, sigreg=loss_sig, asig=loss_asig)


def hjepa_l3_episode_losses(model: SpatialHJEPA, x_lid_l3: torch.Tensor, l1_actions: torch.Tensor,
                            l3_steps: int = 2) -> dict:
    """Pure-latent L3 (`6.4 s` -> `12.8 s`) observational clip losses.

    Args:
        x_lid_l3:   `(B, l3_context + l3_steps, 36, 44)` raw LiDAR spaced by `6.4 s` (`16` L1 steps).
        l1_actions: `(B, (l3_context + l3_steps - 1) * 16, 3)` consecutive L1 odometry steps.
    """
    c = model.cfg
    n = c.l3_context
    z3_ctx = model.encode_l3(x_lid_l3[:, :n], target=False)
    z3_tgt = model.encode_l3(x_lid_l3[:, 1:n + l3_steps], target=True).detach()
    z3_all = torch.cat((z3_ctx, model.encode_l3(x_lid_l3[:, n:n + l3_steps], target=False)), dim=1)

    macros = model.encode_macros_l3(l1_actions)                        # (B, n - 1 + l3_steps, M3)
    pred_tf = model.l3.predict(z3_ctx, macros[:, :n])
    rolled = model.l3.rollout(z3_ctx, macros, l3_steps, detach_feedback=c.pushforward,
                              detach_after=c.detach_after_l3)

    loss_pred = _pair_loss(pred_tf, z3_tgt[:, :n], c.cos_loss_weight).mean()
    loss_roll = _pair_loss(rolled, z3_tgt[:, n - 1:n - 1 + l3_steps], c.cos_loss_weight).mean()
    loss_inv = F.mse_loss(model.l3.infer_macro(z3_all), macros.detach())

    if model.sigreg is not None:
        zf = z3_ctx.float().permute(1, 0, 2, 3).reshape(n, -1, c.z_dim)
        loss_sig = model.sigreg(zf) / float(c.lidar_sectors)
        loss_asig = model.sigreg(macros.float().transpose(0, 1))
    else:
        loss_sig = loss_asig = l1_actions.new_zeros(())

    total = (loss_pred + loss_roll + c.sigreg_weight * loss_sig
             + c.inverse_weight * loss_inv + c.action_sigreg_weight * loss_asig)
    return dict(world=total, pred=loss_pred, rollout=loss_roll, inv=loss_inv, sigreg=loss_sig, asig=loss_asig)


def hjepa_l3_cf_branch_losses(model: SpatialHJEPA, x_lid_hist_l3: torch.Tensor, x_lid_fut_l3: torch.Tensor,
                              l1_actions: torch.Tensor, cf_weight: float = 1.5) -> dict:
    """Pure-latent L3 (`6.4 s` / `12.8 s`) counterfactual branch-contrast losses from shared L3 history."""
    c = model.cfg
    b, k_br, s3 = x_lid_fut_l3.shape[:3]
    n = c.l3_context

    z3_hist = model.encode_l3(x_lid_hist_l3, target=False)
    z3_tgt = model.encode_l3(x_lid_fut_l3.reshape(b * k_br, s3, *x_lid_fut_l3.shape[3:]), target=True).detach()
    z3_tgt = z3_tgt.reshape(b, k_br, s3, c.lidar_sectors, c.z_dim)

    macros = model.encode_macros_l3(l1_actions.reshape(b * k_br, -1, 3))
    z3_rep = z3_hist[:, None].expand(b, k_br, n, c.lidar_sectors, c.z_dim).reshape(b * k_br, n, c.lidar_sectors, c.z_dim)
    rolled = model.l3.rollout(z3_rep, macros, s3, detach_feedback=c.pushforward,
                              detach_after=c.detach_after_l3).reshape(b, k_br, s3, c.lidar_sectors, c.z_dim)

    loss_roll = _pair_loss(rolled, z3_tgt, c.cos_loss_weight).mean()

    cf_l1, cf_cos, n_pairs = l1_actions.new_zeros(()), l1_actions.new_zeros(()), 0
    for i in range(k_br):
        for j in range(i + 1, k_br):
            dp = rolled[:, i] - rolled[:, j]
            dt = z3_tgt[:, i] - z3_tgt[:, j]
            cf_l1 = cf_l1 + (dp - dt).abs().mean()
            w_act = (dt.float().norm(dim=-1) > 0.05).float()
            c_ij = 1.0 - F.cosine_similarity(dp.float(), dt.float(), dim=-1, eps=1e-6)
            cf_cos = cf_cos + ((c_ij * w_act).sum() / w_act.sum().clamp_min(1.0)).to(dtype=cf_l1.dtype)
            n_pairs += 1
    loss_cf = (cf_l1 + 0.5 * cf_cos) / max(n_pairs, 1)

    if model.sigreg is not None:
        zf = z3_hist.float().permute(1, 0, 2, 3).reshape(n, -1, c.z_dim)
        loss_sig = model.sigreg(zf) / float(c.lidar_sectors)
        loss_asig = model.sigreg(macros.float().transpose(0, 1))
    else:
        loss_sig = loss_asig = l1_actions.new_zeros(())

    total = loss_roll + cf_weight * loss_cf + c.sigreg_weight * loss_sig + c.action_sigreg_weight * loss_asig
    return dict(world=total, rollout=loss_roll, cf=loss_cf, sigreg=loss_sig, asig=loss_asig)


def hjepa_joint_step_losses(model: SpatialHJEPA,
                            r_xl_l1: torch.Tensor, r_a_l1: torch.Tensor,
                            r_xl_l2: torch.Tensor, r_a_l2: torch.Tensor,
                            cf_hist_l1: torch.Tensor, cf_fut_l1: torch.Tensor, cf_a_l1: torch.Tensor,
                            cf_hist_l2: torch.Tensor, cf_fut_l2: torch.Tensor, cf_a_l2: torch.Tensor,
                            r_xl_l3: torch.Tensor = None, r_a_l3: torch.Tensor = None,
                            cf_hist_l3: torch.Tensor = None, cf_fut_l3: torch.Tensor = None,
                            cf_a_l3: torch.Tensor = None,
                            l1_steps: int = 8, l2_steps: int = 4, l3_steps: int = 2,
                            cf_weight: float = 1.5, l2_weight: float = 1.0, l3_weight: float = 1.0) -> dict:
    """Joint end-to-end pure-latent 2- or 3-level Spatial H-JEPA step loss (observational + CF)."""
    t_l1_r = mm_episode_losses(model.l1, None, r_xl_l1, r_a_l1, l1_steps)
    t_l1_c = mm_cf_branch_losses(model.l1, cf_hist_l1, cf_fut_l1, cf_a_l1, cf_weight=cf_weight)
    t_l2_r = hjepa_l2_episode_losses(model, r_xl_l2, r_a_l2, l2_steps)
    t_l2_c = hjepa_l2_cf_branch_losses(model, cf_hist_l2, cf_fut_l2, cf_a_l2, cf_weight=cf_weight)

    l1_tot = 0.5 * t_l1_r['world'] + 0.5 * t_l1_c['world']
    l2_tot = 0.5 * t_l2_r['world'] + 0.5 * t_l2_c['world']
    total = l1_tot + l2_weight * l2_tot
    out = dict(
        world=total,
        l1=l1_tot,
        l2=l2_tot,
        l1_ro=t_l1_r['rollout'],
        l1_cf=t_l1_c['cf'],
        l1_vel=0.5 * (t_l1_r['vel'] + t_l1_c['vel']),
        l2_ro=t_l2_r['rollout'],
        l2_cf=t_l2_c['cf'],
        l2_inv=t_l2_r['inv'],
        sigreg=0.5 * (t_l1_r['sigreg'] + t_l2_r['sigreg']),
    )
    if model.l3 is not None and r_xl_l3 is not None and cf_hist_l3 is not None:
        t_l3_r = hjepa_l3_episode_losses(model, r_xl_l3, r_a_l3, l3_steps)
        t_l3_c = hjepa_l3_cf_branch_losses(model, cf_hist_l3, cf_fut_l3, cf_a_l3, cf_weight=cf_weight)
        l3_tot = 0.5 * t_l3_r['world'] + 0.5 * t_l3_c['world']
        out['world'] = total + l3_weight * l3_tot
        out['l3'] = l3_tot
        out['l3_ro'] = t_l3_r['rollout']
        out['l3_cf'] = t_l3_c['cf']
        out['l3_inv'] = t_l3_r['inv']
        out['sigreg'] = (t_l1_r['sigreg'] + t_l2_r['sigreg'] + t_l3_r['sigreg']) / 3.0
    return out

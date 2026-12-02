"""Action-Relative Spatial JEPA (`SpatialJEPA`) & Global-Latent Baseline (`GlobalJEPA`).

Pure latent-space visual world models operating strictly on frozen ViT patch tokens
`(B, T, H*W, D)` and body-frame robot actions `(B, T, A)` — ZERO range sensor, ZERO 2-D
ground-plane lifting, ZERO slots, ZERO object detectors, and ZERO `(x, y)` world-model supervision.

Core scalable JEPA mechanisms (all cleanly toggleable for controlled ablations):
1. `use_learned_encoder`: Trainable per-patch JEPA encoder `E_theta(x) -> z` (strictly local per
   patch to prevent global-pose leakage) paired with an EMA target encoder `E_ema` and `SIGReg`
   anti-collapse regularisation (`use_ema`, `sigreg_weight`).
2. `use_action_rel_bias`: Factored action-conditioned 2-D relative-position attention bias
   `B_h(dx, dy, a_t) = b_base + <phi_h(a_t), psi(dx, dy)>` enabling sharp, non-blurring,
   multi-depth spatial transport across camera rotations and translations without bilinear blur.
3. Normalized per-axis actions (`action_mean`, `action_std`) so yaw (`wz`) and translations
   (`vx, vy`) enter at matched O(1) scale.
4. `pushforward`: Detaches fed-back rollout latents after step 1 to eliminate multi-step hedging.
5. Pure latent-space counterfactual branch training (`cf_branch_losses`): supervises predicted vs.
   target-encoder (`E_ema`) latent differences across paired action branches (zero `(x, y)` labels).
6. `global_pool=True`: Reproduces the global-latent `LeWM`-style baseline (1 vector per frame)
   for clean apples-to-apples small-object erasure comparisons under the exact same probes.
"""
import copy
from dataclasses import asdict, dataclass
import math

import torch
from torch import nn
import torch.nn.functional as F

from go2nav.models.lewm import Embedder, SIGReg, modulate
from go2nav.models.norm import LayerNorm


@dataclass
class SpatialJEPAConfig:
    feature_dim: int = 384
    grid: int = 8
    grid_h: int = 0
    grid_w: int = 0
    latent_dim: int = 128          # JEPA latent dim (used when use_learned_encoder=True; else feature_dim)
    pred_dim: int = 192            # internal predictor width
    history: int = 4
    depth: int = 4
    heads: int = 6
    head_dim: int = 32
    mlp_dim: int = 384
    rel_rank: int = 16
    action_dim: int = 3
    use_learned_encoder: bool = True
    use_ema: bool = True
    ema_decay: float = 0.996
    sigreg_weight: float = 0.05
    use_action_rel_bias: bool = True
    pushforward: bool = True
    global_pool: bool = False      # True = global-latent LeWM-style baseline (1 token/frame)
    cf_loss_weight: float = 0.0    # >0 = pure latent counterfactual contrast loss on paired branches
    cf_delta_alpha: float = 8.0    # focus weight on high-contrast latent patches across branches
    loss_type: str = 'l1'          # 'l1' or 'smooth_l1'
    # v2 scalable robotics JEPA enhancements (default False/0/1 for exact backwards compatibility):
    on_manifold_norm: bool = False # unit-RMS projection on encoder & predictor outputs
    cos_loss_weight: float = 0.0   # auxiliary cosine alignment on latent sphere
    detach_after: int = 1          # backprop through first K rollout steps before pushforward detach
    use_yaw_geom: bool = False     # exact SO(2) pinhole yaw-compensated attention bias + 1-D yaw skip
    fov_deg: float = 78.323        # camera horizontal FOV (matches first_person & Go2 front cam)
    cam_az_sign: float = 1.0       # +1.0 for y-down (first_person); -1.0 for z-up (Go2)

    @property
    def h(self) -> int:
        return self.grid_h if self.grid_h > 0 else self.grid

    @property
    def w(self) -> int:
        return self.grid_w if self.grid_w > 0 else self.grid

    @property
    def tokens(self) -> int:
        return 1 if self.global_pool else self.h * self.w

    @property
    def z_dim(self) -> int:
        return self.latent_dim if self.use_learned_encoder else self.feature_dim

    def to_dict(self):
        return asdict(self)


def _rms_norm(z: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    """Project tokens onto unit-RMS manifold (`E[z^2] = 1`, matches SIGReg unit variance)."""
    return z * torch.rsqrt(z.square().mean(dim=-1, keepdim=True) + eps)


def _cam_azimuths(w: int, fov_deg: float, cam_az_sign: float = 1.0) -> torch.Tensor:
    """Exact pinhole horizontal ray azimuths `(w,)` in radians."""
    half_tan = math.tan(math.radians(fov_deg) * 0.5)
    u = (2.0 * torch.arange(w, dtype=torch.float32) + 1.0 - w) / float(w)
    return cam_az_sign * torch.atan(u * half_tan)


def _yaw_warp_1d(z: torch.Tensor, wz: torch.Tensor, cam_az: torch.Tensor,
                 fov_deg: float, cam_az_sign: float) -> torch.Tensor:
    """Exact 1-D pinhole horizontal yaw transport for skip connection `(B, T, H*W, D)` -> `(B, T, H*W, D)`.

    Maps output pixel `(t+1, col_i)` back to its exact source ray `cam_az[col_i] + wz[t]` in frame `t`.
    Zero vertical distortion, zero learned parameters, zero `(x, y)` or depth assumptions.
    """
    b, t, n, d = z.shape
    w = cam_az.shape[0]
    h = n // w
    half_tan = math.tan(math.radians(fov_deg) * 0.5)
    src_az = cam_az[None, None, :] + wz[:, :, None]                # (B, T, W)
    # Clamp angle safely inside (-pi/2, pi/2) before tan
    src_az_c = src_az.clamp(-1.45, 1.45)
    u_src = cam_az_sign * torch.tan(src_az_c) / half_tan           # (B, T, W) in [-1, 1] for in-FOV
    in_bounds = (u_src.abs() <= 1.0).to(dtype=z.dtype)[:, :, None, :, None]  # (B, T, 1, W, 1)

    # 1-D linear sampling along W via F.grid_sample on (B*T, D, H, W)
    z_img = z.reshape(b * t, h, w, d).permute(0, 3, 1, 2).contiguous()       # (B*T, D, H, W)
    ys = torch.linspace(-1.0 + 1.0 / h, 1.0 - 1.0 / h, h, device=z.device, dtype=z.dtype)
    gx = u_src.reshape(b * t, 1, w).expand(b * t, h, w).to(dtype=z.dtype)
    gy = ys[None, :, None].expand(b * t, h, w)
    grid = torch.stack((gx, gy), dim=-1)                                     # (B*T, H, W, 2)
    warped = F.grid_sample(z_img, grid, mode='bilinear', padding_mode='border', align_corners=False)
    warped = warped.permute(0, 2, 3, 1).reshape(b, t, h, w, d)
    # Inside FOV: exact yaw-shifted latent; outside FOV (newly exposed edge): zero for delta to fill
    return (warped * in_bounds).reshape(b, t, n, d)


def _rel_coords(h: int, w: int) -> torch.Tensor:
    """Pairwise normalized 2-D spatial offsets `(N, N, 6)`: `(dx, dy, dx^2, dy^2, dx*dy, dist)`."""
    ys = torch.linspace(-1.0, 1.0, h)
    xs = torch.linspace(-1.0, 1.0, w)
    yy, xx = torch.meshgrid(ys, xs, indexing='ij')
    pts = torch.stack((xx, yy), dim=-1).reshape(-1, 2)             # (N, 2)
    diff = pts[:, None, :] - pts[None, :, :]                       # (N, N, 2)
    dx, dy = diff[..., 0], diff[..., 1]
    dist = (dx * dx + dy * dy + 1e-6).sqrt()
    return torch.stack((dx, dy, dx * dx, dy * dy, dx * dy, dist), dim=-1)


class PatchEncoder(nn.Module):
    """Strictly local per-patch JEPA encoder `384 -> 256 -> latent_dim` (zero spatial leakage)."""

    def __init__(self, in_dim: int, out_dim: int, hidden: int = 256, global_pool: bool = False,
                 on_manifold_norm: bool = False):
        super().__init__()
        self.global_pool = global_pool
        self.on_manifold_norm = on_manifold_norm
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.SiLU(),
            LayerNorm(hidden),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.global_pool:
            x = x.mean(dim=-2, keepdim=True)                       # (B, T, 1, D)
        z = self.net(x)
        return _rms_norm(z) if self.on_manifold_norm else z


class ActionRelBlock(nn.Module):
    """Block-causal Transformer block with AdaLN-zero + factored action-conditioned 2-D spatial bias."""

    def __init__(self, dim: int, heads: int, dim_head: int, mlp_dim: int,
                 use_action_rel_bias: bool, rel_rank: int, n_tokens: int,
                 use_yaw_geom: bool = False):
        super().__init__()
        self.heads = heads
        self.dim_head = dim_head
        self.use_bias = use_action_rel_bias and n_tokens > 1
        self.use_yaw_geom = use_yaw_geom and n_tokens > 1
        inner = heads * dim_head

        self.norm1 = LayerNorm(dim)
        self.to_qkv = nn.Linear(dim, inner * 3, bias=False)
        self.to_out = nn.Linear(inner, dim)

        self.norm2 = LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_dim),
            nn.GELU(),
            nn.Linear(mlp_dim, dim),
        )
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim))
        nn.init.zeros_(self.ada[-1].weight)
        nn.init.zeros_(self.ada[-1].bias)

        if self.use_bias:
            self.rel_base = nn.Sequential(nn.Linear(6, rel_rank), nn.SiLU(), nn.Linear(rel_rank, heads))
            self.rel_psi = nn.Sequential(nn.Linear(6, rel_rank), nn.SiLU(), nn.Linear(rel_rank, rel_rank))
            self.act_phi_same = nn.Linear(dim, heads * rel_rank)
            self.act_phi_prev = nn.Linear(dim, heads * rel_rank)
            nn.init.zeros_(self.act_phi_same.weight)
            nn.init.zeros_(self.act_phi_same.bias)
            nn.init.zeros_(self.act_phi_prev.weight)
            nn.init.zeros_(self.act_phi_prev.bias)
        if self.use_yaw_geom:
            # Exact SO(2) yaw-compensated azimuthal correspondence bias across frames (t_q, t_k) & cols (w_i, w_j)
            self.yaw_bias_net = nn.Sequential(nn.Linear(4, rel_rank), nn.SiLU(), nn.Linear(rel_rank, heads))
            nn.init.zeros_(self.yaw_bias_net[-1].weight)
            nn.init.zeros_(self.yaw_bias_net[-1].bias)
        else:
            self.yaw_bias_net = None

    def forward(self, x: torch.Tensor, cond: torch.Tensor, causal_mask: torch.Tensor,
                rel_feat: torch.Tensor, t_frames: int, n_tok: int,
                yaw_feat: torch.Tensor = None, grid_hw=None) -> torch.Tensor:
        """`x: (B, T*N, D)`, `cond: (B, T, D)`, `causal_mask: (T*N, T*N)` bool (True = attend)."""
        b, seq, d = x.shape
        cond_rep = cond.repeat_interleave(n_tok, dim=1)            # (B, T*N, D)
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.ada(cond_rep).chunk(6, dim=-1)

        h = modulate(self.norm1(x), shift_msa, scale_msa)
        q, k, v = (t.reshape(b, seq, self.heads, self.dim_head).transpose(1, 2)
                   for t in self.to_qkv(h).chunk(3, dim=-1))

        if self.use_bias:
            # Build additive float attention bias (B, H, T*N, T*N)
            base_b = self.rel_base(rel_feat).permute(2, 0, 1)      # (H, N, N)
            psi = self.rel_psi(rel_feat)                           # (N, N, R)
            phi_s = self.act_phi_same(cond).reshape(b, t_frames, self.heads, -1)  # (B, T, H, R)
            phi_p = self.act_phi_prev(cond).reshape(b, t_frames, self.heads, -1)  # (B, T, H, R)
            b_same = torch.einsum('bthr,ijr->bhtij', phi_s, psi)   # (B, H, T, N, N)
            b_prev = torch.einsum('bthr,ijr->bhtij', phi_p, psi)   # (B, H, T, N, N)
            # Expand across key time tk: same-frame (tq == tk) gets b_same, past frames (tk < tq) get b_prev
            eye_t = torch.eye(t_frames, device=x.device, dtype=q.dtype)            # (T, T)
            b_all = (base_b[None, :, None, None, :, :]
                     + eye_t[None, None, :, :, None, None] * b_same[:, :, :, None, :, :]
                     + (1.0 - eye_t)[None, None, :, :, None, None] * b_prev[:, :, :, None, :, :])
            if self.yaw_bias_net is not None and yaw_feat is not None:
                gh, gw = grid_hw
                # yaw_feat: (B, T, T, W, W, 4) -> (B, H, T, T, W, W) -> broadcast over rows (gh, gh)
                by = self.yaw_bias_net(yaw_feat.to(dtype=q.dtype)).permute(0, 5, 1, 2, 3, 4)
                b_all = (b_all.reshape(b, self.heads, t_frames, t_frames, gh, gw, gh, gw)
                         + by[:, :, :, :, None, :, None, :]).reshape(b, self.heads, t_frames, t_frames, n_tok, n_tok)
            # Reshape (B, H, T, T, N, N) -> (B, H, T*N, T*N)
            bias = b_all.permute(0, 1, 2, 4, 3, 5).reshape(b, self.heads, seq, seq).to(dtype=q.dtype)
            bias = bias.masked_fill(~causal_mask[None, None], float('-inf'))
            attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        else:
            attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=causal_mask)

        x = x + gate_msa * self.to_out(attn_out.transpose(1, 2).reshape(b, seq, -1))
        x = x + gate_mlp * self.mlp(modulate(self.norm2(x), shift_mlp, scale_mlp))
        return x


class SpatialJEPA(nn.Module):
    """Pure Latent-Space Action-Relative Spatial JEPA (with EMA target encoder + SIGReg)."""

    def __init__(self, config: SpatialJEPAConfig):
        super().__init__()
        self.config = c = config
        self.register_buffer('action_mean', torch.zeros(c.action_dim))
        self.register_buffer('action_std', torch.ones(c.action_dim))

        if c.use_learned_encoder:
            self.encoder = PatchEncoder(c.feature_dim, c.latent_dim, hidden=256,
                                        global_pool=c.global_pool, on_manifold_norm=c.on_manifold_norm)
            self.target_encoder = copy.deepcopy(self.encoder) if c.use_ema else self.encoder
            if c.use_ema:
                for p in self.target_encoder.parameters():
                    p.requires_grad_(False)
        else:
            self.encoder = None
            self.target_encoder = None

        z_d = c.z_dim
        self.inp = nn.Sequential(nn.Linear(z_d, c.pred_dim), LayerNorm(c.pred_dim))
        self.action_encoder = Embedder(c.action_dim, 10, c.pred_dim, 4)
        self.pos_t = nn.Parameter(torch.randn(1, c.history, 1, c.pred_dim) * 0.02)
        self.pos_s = nn.Parameter(torch.randn(1, 1, c.tokens, c.pred_dim) * 0.02)
        self.blocks = nn.ModuleList([
            ActionRelBlock(c.pred_dim, c.heads, c.head_dim, c.mlp_dim,
                           c.use_action_rel_bias, c.rel_rank, c.tokens,
                           use_yaw_geom=c.use_yaw_geom)
            for _ in range(c.depth)
        ])
        self.out_norm = LayerNorm(c.pred_dim)
        self.out = nn.Linear(c.pred_dim, z_d)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

        if c.tokens > 1:
            self.register_buffer('rel_feat', _rel_coords(c.h, c.w), persistent=False)
            self.register_buffer('cam_az', _cam_azimuths(c.w, c.fov_deg, c.cam_az_sign), persistent=False)
        else:
            self.register_buffer('rel_feat', torch.zeros(1, 1, 6), persistent=False)
            self.register_buffer('cam_az', torch.zeros(1), persistent=False)

        self.sigreg = SIGReg() if (c.use_learned_encoder and c.sigreg_weight > 0.0) else None

    def set_action_stats(self, mean, std):
        self.action_mean.copy_(torch.as_tensor(mean, dtype=torch.float32, device=self.action_mean.device))
        self.action_std.copy_(torch.as_tensor(std, dtype=torch.float32, device=self.action_std.device).clamp(min=1e-4))

    def norm_actions(self, actions: torch.Tensor) -> torch.Tensor:
        return (actions - self.action_mean.to(dtype=actions.dtype)) / self.action_std.to(dtype=actions.dtype)

    def encode(self, x: torch.Tensor, target: bool = False) -> torch.Tensor:
        """Raw standardised DINOv2 patches `(B, T, N_in, 384)` -> JEPA latents `(B, T, tokens, z_dim)`."""
        if self.encoder is None:
            z = x.mean(dim=-2, keepdim=True) if self.config.global_pool else x
            return _rms_norm(z) if self.config.on_manifold_norm else z
        enc = self.target_encoder if (target and self.config.use_ema) else self.encoder
        if target and self.config.use_ema:
            with torch.no_grad():
                return enc(x)
        return enc(x)

    @torch.no_grad()
    def update_ema(self):
        if self.encoder is None or not self.config.use_ema:
            return
        tau = self.config.ema_decay
        for p_o, p_t in zip(self.encoder.parameters(), self.target_encoder.parameters()):
            p_t.data.mul_(tau).add_(p_o.data, alpha=1.0 - tau)

    def _yaw_rel_features(self, wz: torch.Tensor) -> torch.Tensor:
        """Exact SO(2) yaw-compensated azimuthal offset features `(B, T, T, W, W, 4)`.

        Query at step `t_q` predicts frame `t_q + 1` (heading `theta[t_q] + wz[t_q]`) attending to
        key at frame `t_k` (heading `theta[t_k]`), so `d_az = 0` locks onto the exact same physical
        ray across frames even under large camera turns.
        """
        b, t = wz.shape
        theta_next = torch.cumsum(wz.float(), dim=1)               # (B, T) heading of frame t_q + 1
        theta_cur = torch.cat((torch.zeros(b, 1, device=wz.device, dtype=torch.float32),
                               theta_next[:, :-1]), dim=1)         # (B, T) heading of frame t_k
        d_theta = theta_next[:, :, None] - theta_cur[:, None, :]   # (B, T_q, T_k)
        cam_diff = self.cam_az[:, None] - self.cam_az[None, :]     # (W, W)
        d_az = d_theta[:, :, :, None, None] + cam_diff[None, None, None, :, :]
        return torch.stack((torch.sin(d_az), torch.cos(d_az), d_az, d_az * d_az), dim=-1)

    def predict_latent(self, z: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """Predict next-step JEPA latents `(B, T, tokens, z_dim)` from `(z, actions)`."""
        c = self.config
        b, t, n, _ = z.shape
        cond = self.action_encoder(self.norm_actions(actions))     # (B, T, pred_dim)
        h = self.inp(z) + self.pos_t[:, :t] + self.pos_s           # (B, T, N, pred_dim)
        h = h.reshape(b, t * n, -1)
        frame_idx = torch.arange(t, device=z.device).repeat_interleave(n)
        causal_mask = frame_idx[:, None] >= frame_idx[None, :]     # (T*N, T*N) block-causal
        rel = self.rel_feat.to(dtype=h.dtype)
        yaw_feat = self._yaw_rel_features(actions[:, :, 2]) if (c.use_yaw_geom and n > 1) else None
        grid_hw = (c.h, c.w) if n > 1 else None
        for blk in self.blocks:
            h = blk(h, cond, causal_mask, rel, t, n, yaw_feat=yaw_feat, grid_hw=grid_hw)
        delta = self.out(self.out_norm(h)).reshape(b, t, n, -1)
        if c.use_yaw_geom and n > 1:
            z_skip = _yaw_warp_1d(z, actions[:, :, 2], self.cam_az, c.fov_deg, c.cam_az_sign)
        else:
            z_skip = z
        out = z_skip + delta
        return _rms_norm(out) if c.on_manifold_norm else out

    def rollout_latent(self, z_hist: torch.Tensor, actions: torch.Tensor, steps: int,
                       detach_feedback: bool = False, detach_after: int = None) -> torch.Tensor:
        """Roll out `steps` frames strictly in JEPA latent space `(B, steps, tokens, z_dim)`."""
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

    def rollout(self, x_hist: torch.Tensor, actions: torch.Tensor, steps: int) -> torch.Tensor:
        """End-to-end latent rollout from raw DINOv2 patch history `x_hist` (returns JEPA latents)."""
        return self.rollout_latent(self.encode(x_hist, target=False), actions, steps, detach_feedback=False)


def _dist_loss(pred: torch.Tensor, tgt: torch.Tensor, loss_type: str, cos_w: float = 0.0) -> torch.Tensor:
    if loss_type == 'smooth_l1':
        base = F.smooth_l1_loss(pred, tgt, reduction='none', beta=0.25)
    else:
        base = (pred - tgt).abs()
    if cos_w > 0.0:
        l_cos = (1.0 - F.cosine_similarity(pred.float(), tgt.float(), dim=-1)).unsqueeze(-1)
        return base + cos_w * l_cos.to(dtype=base.dtype)
    return base


def episode_losses(world: SpatialJEPA, x: torch.Tensor, actions: torch.Tensor, rollout_steps: int) -> dict:
    """Pure latent-space JEPA losses on episode windows `x: (B, n + rollout_steps, N_in, 384)`."""
    c = world.config
    n = c.history
    # Context encoder on history; EMA target encoder (stop-grad) on targets
    z_ctx = world.encode(x[:, :n], target=False)
    z_tgt = world.encode(x[:, 1:n + rollout_steps], target=True).detach()

    # 1. Teacher-forced 1-step latent prediction
    pred_tf = world.predict_latent(z_ctx, actions[:, :n])
    loss_pred = _dist_loss(pred_tf, z_tgt[:, :n], c.loss_type, c.cos_loss_weight).mean()

    # 2. Multi-step autoregressive latent rollout (backprop through first `detach_after` steps)
    rolled = world.rollout_latent(z_ctx, actions, rollout_steps, detach_feedback=c.pushforward,
                                  detach_after=c.detach_after)
    loss_roll = _dist_loss(rolled, z_tgt[:, n - 1:n - 1 + rollout_steps], c.loss_type, c.cos_loss_weight).mean()

    # 3. SIGReg anti-collapse across spatial + batch tokens (forces isotropic, non-collapsed latents!)
    if world.sigreg is not None:
        # Shape (T, B*N, D_z) so SIGReg preserves per-patch spatial diversity as well as temporal variance;
        # normalise by token count N so the Epps-Pulley statistic stays invariant to grid resolution.
        z_flat = z_ctx.float().permute(1, 0, 2, 3).reshape(n, -1, z_ctx.shape[-1])
        loss_sig = world.sigreg(z_flat) / float(z_ctx.shape[2])
    else:
        loss_sig = x.new_zeros(())

    total = loss_pred + loss_roll + c.sigreg_weight * loss_sig
    return dict(world=total, pred=loss_pred, rollout=loss_roll, sigreg=loss_sig)


def cf_branch_losses(world: SpatialJEPA, hist_x: torch.Tensor, hist_a: torch.Tensor,
                     br_x: torch.Tensor, br_a: torch.Tensor, steps: int) -> dict:
    """Pure latent-space counterfactual branch supervision (ZERO `(x, y)` coordinates!).

    Args:
        hist_x: `(B, n, N_in, 384)` shared DINOv2 patch history ending at `t0`
        hist_a: `(B, n - 1, A)` shared action history
        br_x: `(B, 2, steps, N_in, 384)` target DINOv2 patches along 2 counterfactual action tapes
        br_a: `(B, 2, steps, A)` counterfactual action tapes
    """
    c = world.config
    b, _, s, n_in, d_in = br_x.shape
    s = min(s, steps)
    br_x = br_x[:, :, :s]
    br_a = br_a[:, :, :s]

    hz = world.encode(hist_x, target=False)                        # (B, n, tokens, z_dim)
    bz_tgt = world.encode(br_x.reshape(2 * b, s, n_in, d_in), target=True).detach().reshape(b, 2, s, c.tokens, c.z_dim)

    hz_2 = hz[:, None].expand(b, 2, -1, -1, -1).reshape(2 * b, c.history, c.tokens, c.z_dim)
    ha_2 = hist_a[:, None].expand(b, 2, -1, -1).reshape(2 * b, c.history - 1, -1)
    act_cat = torch.cat((ha_2, br_a.reshape(2 * b, s, -1)), dim=1)
    pred = world.rollout_latent(hz_2, act_cat, s, detach_feedback=c.pushforward,
                                detach_after=c.detach_after).reshape(b, 2, s, c.tokens, c.z_dim)

    loss_br = _dist_loss(pred, bz_tgt, c.loss_type, c.cos_loss_weight).mean()

    # Between-branch latent contrast loss (focused on high-contrast patches where branches diverge!)
    diff_pred = pred[:, 0] - pred[:, 1]
    diff_tgt = bz_tgt[:, 0] - bz_tgt[:, 1]
    if c.cf_delta_alpha > 0.0 and c.tokens > 1:
        with torch.no_grad():
            mag = diff_tgt.abs().mean(dim=-1)                      # (B, S, tokens)
            norm_m = (mag / mag.mean(dim=-1, keepdim=True).clamp(min=1e-4)).clamp(0.0, 5.0)
            w_cf = 1.0 + c.cf_delta_alpha * norm_m
            w_cf = (w_cf / w_cf.mean(dim=-1, keepdim=True).clamp(min=1e-4)).unsqueeze(-1)
    else:
        w_cf = 1.0
    loss_cf = (w_cf * _dist_loss(diff_pred, diff_tgt, c.loss_type)).mean()
    return dict(branch_roll=loss_br, cf_contrast=loss_cf, branch_total=loss_br + c.cf_loss_weight * loss_cf)

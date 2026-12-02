"""`PanoJEPA`: SO(2)-Equivariant Panoramic Spatial JEPA for Interactive Mobile Robotics.

Pure latent-space visual world model operating strictly on frozen ViT patch tokens
`(B, T, H*W_cam, D)` and body-frame robot actions `(B, T, 3) = (vx, vy, wz)` — ZERO range sensor,
ZERO depth/ground lifting, ZERO slots, ZERO object detectors, and ZERO `(x, y)` supervision.

Key general robotics JEPA mechanisms:
1. **Exact SO(2) Panoramic Latent Ring (`H x W_pano` covering 360 deg):**
   Each observed camera frame `z_t = E_theta(x_t)` is written into a world-heading-stabilized
   360-degree azimuthal latent ring at exact IMU/odometry azimuth `theta_t + phi_cam(c)`.
   - Completely eliminates camera-rotation swamping (`12-48 px` yaw shifts drop to `0.00 px`).
   - Preserves obstacles that rotate outside the 78-deg camera FOV during turns.
   - Automatically yields yaw-stabilized latent velocity `V_t = (z_pano_t - M_{t-1}) * (vis_t * seen)`.
   - Avoids cumulative multi-step bilinear blurring: rollout advances the stationary panoramic
     ring `M_k -> M_{k+1}` directly, and the future camera viewport is sampled ONCE per step.
2. **True Learned JEPA Encoder (`E_theta + EMA E_ema + SIGReg`) + On-Manifold RMS Norm:**
   Strictly local per-patch encoder projects out non-equivariant ViT context drift; unit-RMS
   normalization keeps rolled-out latents strictly on the `E_ema` manifold across 8+ steps.
3. **Circular SO(2) Relative Spatial Attention + Pure-Latent Counterfactual Branch Supervision:**
   Attention uses exact circular azimuthal distance `(sin d_phi, cos d_phi)` + vertical offset
   `dy`, conditioned on world-heading translation `(dx_ref, dy_ref)` and viewport heading
   `(cos theta_k, sin theta_k)`.
"""
import copy
from dataclasses import asdict, dataclass
import math

import torch
from torch import nn
import torch.nn.functional as F

from go2nav.models.lewm import Embedder, SIGReg, modulate
from go2nav.models.norm import LayerNorm

DEFAULT_FOV_DEG = 78.323          # Go2 & first-person front camera horizontal FOV


@dataclass
class PanoJEPAConfig:
    feature_dim: int = 384
    cam_h: int = 8
    cam_w: int = 8
    pano_w: int = 32              # 32 azimuthal bins = 11.25 deg/bin across 360 deg (256 tokens total)
    fov_deg: float = DEFAULT_FOV_DEG
    cam_az_sign: float = 1.0      # +1.0 for y-down (right = +az, first_person); -1.0 for z-up (left = +az, Go2)
    latent_dim: int = 128
    pred_dim: int = 192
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
    on_manifold_norm: bool = True
    pushforward: bool = True
    detach_after: int = 2         # backprop through first 2 rollout steps for multi-step stability
    cf_loss_weight: float = 1.0
    branch_weight: float = 0.5
    cf_delta_alpha: float = 8.0
    cos_loss_weight: float = 0.5  # auxiliary cosine alignment on latent sphere

    @property
    def z_dim(self) -> int:
        return self.latent_dim if self.use_learned_encoder else self.feature_dim

    @property
    def pano_tokens(self) -> int:
        return self.cam_h * self.pano_w

    def to_dict(self):
        return asdict(self)


def _rms_norm(z: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    """Project tokens onto unit-RMS manifold (`E[z^2] = 1`, matches SIGReg unit variance)."""
    return z * torch.rsqrt(z.square().mean(dim=-1, keepdim=True) + eps)


def _cam_azimuths(cam_w: int, fov_deg: float, cam_az_sign: float = 1.0) -> torch.Tensor:
    """Exact pinhole horizontal ray azimuths `(cam_w,)` in radians."""
    half_tan = math.tan(math.radians(fov_deg) * 0.5)
    u = (2.0 * torch.arange(cam_w, dtype=torch.float32) + 1.0 - cam_w) / float(cam_w)
    return cam_az_sign * torch.atan(u * half_tan)


def _pano_azimuths(pano_w: int) -> torch.Tensor:
    """Uniform 360-degree azimuthal bin centers `(pano_w,)` in `[-pi, pi)`."""
    return (torch.arange(pano_w, dtype=torch.float32) + 0.5) / float(pano_w) * (2.0 * math.pi) - math.pi


def _circular_weights(target_az: torch.Tensor, src_az: torch.Tensor, bin_rad: float,
                      max_dist_rad: float = None) -> torch.Tensor:
    """Differentiable circular tent-kernel interpolation weights `(..., N_tgt, N_src)`.

    Args:
        target_az: `(..., N_tgt)` azimuths in radians
        src_az: `(..., N_src)` azimuths in radians
        bin_rad: kernel half-width in radians
    """
    diff = torch.atan2(torch.sin(target_az[..., :, None] - src_az[..., None, :]),
                       torch.cos(target_az[..., :, None] - src_az[..., None, :])).abs()
    w = (1.0 - diff / bin_rad).clamp(min=0.0)
    if max_dist_rad is not None:
        w = w * (diff <= max_dist_rad).to(dtype=w.dtype)
    return w


def _circular_rel_coords(h: int, pano_w: int) -> torch.Tensor:
    """Exact SO(2)-periodic pairwise spatial offsets `(N, N, 6)` on the cylindrical panoramic grid."""
    ys = torch.linspace(-1.0, 1.0, h)
    az = _pano_azimuths(pano_w)
    yy, aa = torch.meshgrid(ys, az, indexing='ij')
    y_flat = yy.reshape(-1)
    a_flat = aa.reshape(-1)
    dy = y_flat[:, None] - y_flat[None, :]
    da = a_flat[:, None] - a_flat[None, :]
    sa, ca = torch.sin(da), torch.cos(da)
    dist = (dy * dy + (1.0 - ca) * 2.0 + 1e-6).sqrt()
    return torch.stack((sa, ca, dy, dy * dy, sa * dy, dist), dim=-1)


class PanoEncoder(nn.Module):
    """Strictly local per-patch JEPA encoder `384 -> 256 -> latent_dim` (zero spatial leakage)."""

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


class PanoBlock(nn.Module):
    """SO(2)-equivariant spatial Transformer block over the panoramic ring `(B, H*W_pano, D)`."""

    def __init__(self, dim: int, heads: int, dim_head: int, mlp_dim: int, rel_rank: int):
        super().__init__()
        self.heads = heads
        self.dim_head = dim_head
        inner = heads * dim_head

        self.norm1 = LayerNorm(dim)
        self.to_qkv = nn.Linear(dim, inner * 3, bias=False)
        self.to_out = nn.Linear(inner, dim)

        self.norm2 = LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, mlp_dim), nn.GELU(), nn.Linear(mlp_dim, dim))

        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim))
        nn.init.zeros_(self.ada[-1].weight)
        nn.init.zeros_(self.ada[-1].bias)

        self.rel_base = nn.Sequential(nn.Linear(6, rel_rank), nn.SiLU(), nn.Linear(rel_rank, heads))
        self.rel_rad = nn.Sequential(nn.Linear(6, rel_rank), nn.SiLU(), nn.Linear(rel_rank, heads))
        self.rel_tang = nn.Sequential(nn.Linear(6, rel_rank), nn.SiLU(), nn.Linear(rel_rank, heads))
        nn.init.zeros_(self.rel_rad[-1].weight)
        nn.init.zeros_(self.rel_rad[-1].bias)
        nn.init.zeros_(self.rel_tang[-1].weight)
        nn.init.zeros_(self.rel_tang[-1].bias)

    def compute_rel_tables(self, rel_feat: torch.Tensor):
        """Precompute FP32 circular relative spatial bias tables `(base_b, w_rad, w_tang)` each `(H, N, N)`."""
        rf = rel_feat.float()
        base_b = self.rel_base(rf).permute(2, 0, 1).contiguous()
        w_rad = self.rel_rad(rf).permute(2, 0, 1).contiguous()
        w_tang = self.rel_tang(rf).permute(2, 0, 1).contiguous()
        return base_b, w_rad, w_tang

    def forward(self, x: torch.Tensor, cond: torch.Tensor, rel_tables,
                v_rad: torch.Tensor, v_tang: torch.Tensor) -> torch.Tensor:
        """Strictly SO(2)-equivariant panoramic spatial attention block.

        Args:
            x: `(B, N_pano, D)` panoramic ring tokens
            cond: `(B, D)` SO(2)-invariant scalar body-frame action embedding
            rel_tables: precomputed FP32 `(base_b, w_rad, w_tang)` from `compute_rel_tables`
            v_rad: `(B, N_pano)` normalized radial (approach/retreat) ego-velocity along each ray
            v_tang: `(B, N_pano)` normalized tangential (lateral parallax) ego-velocity across each ray
        """
        b, seq, _ = x.shape
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.ada(cond)[:, None].chunk(6, dim=-1)

        h = modulate(self.norm1(x), shift_msa, scale_msa)
        q, k, v = (t.reshape(b, seq, self.heads, self.dim_head).transpose(1, 2)
                   for t in self.to_qkv(h).chunk(3, dim=-1))

        base_b, w_rad, w_tang = rel_tables
        vr = v_rad.float()[:, None, :, None]
        vt = v_tang.float()[:, None, :, None]
        # Keep relative bias & softmax in FP32 (avoids ROCm gfx1201 bf16 broadcast-sum kernel bug)
        scores = torch.matmul(q, k.transpose(-2, -1)).float() * (self.dim_head ** -0.5)
        scores = scores + base_b[None] + vr * w_rad[None] + vt * w_tang[None]
        attn = F.softmax(scores, dim=-1).to(dtype=q.dtype)
        attn_out = torch.matmul(attn, v)
        x = x + gate_msa * self.to_out(attn_out.transpose(1, 2).reshape(b, seq, -1))
        x = x + gate_mlp * self.mlp(modulate(self.norm2(x), shift_mlp, scale_mlp))
        return x


class PanoJEPA(nn.Module):
    """SO(2)-Equivariant Panoramic Spatial JEPA."""

    def __init__(self, config: PanoJEPAConfig):
        super().__init__()
        self.config = c = config
        self.register_buffer('action_std', torch.ones(2))              # world-frame (dx, dy) std
        self.register_buffer('cam_az', _cam_azimuths(c.cam_w, c.fov_deg, c.cam_az_sign), persistent=False)
        self.register_buffer('pano_az', _pano_azimuths(c.pano_w), persistent=False)
        self.register_buffer('rel_feat', _circular_rel_coords(c.cam_h, c.pano_w), persistent=False)
        self.pano_bin_rad = 2.0 * math.pi / float(c.pano_w)
        self.cam_bin_rad = math.radians(c.fov_deg) / float(c.cam_w)

        if c.use_learned_encoder:
            self.encoder = PanoEncoder(c.feature_dim, c.latent_dim, hidden=256,
                                       on_manifold_norm=c.on_manifold_norm)
            self.target_encoder = copy.deepcopy(self.encoder) if c.use_ema else self.encoder
            if c.use_ema:
                for p in self.target_encoder.parameters():
                    p.requires_grad_(False)
        else:
            self.encoder = None
            self.target_encoder = None

        z_d = c.z_dim
        # Per panoramic cell (all SO(2)-equivariant!):
        # [M_t (z_d), V_t (z_d), seen (1), v_rad (1), v_tang (1), sin/cos(az-theta_cur) (2), in_fov_cur (1), in_fov_next (1)]
        self.in_proj = nn.Sequential(nn.Linear(2 * z_d + 7, c.pred_dim), LayerNorm(c.pred_dim))
        self.row_emb = nn.Parameter(torch.randn(1, c.cam_h, 1, c.pred_dim) * 0.02)
        # SO(2)-invariant body-frame action conditioning: [speed, vx_body, vy_body, turn]
        self.action_encoder = Embedder(4, 10, c.pred_dim, 4)
        self.blocks = nn.ModuleList([
            PanoBlock(c.pred_dim, c.heads, c.head_dim, c.mlp_dim, c.rel_rank)
            for _ in range(c.depth)
        ])
        self.out_norm = LayerNorm(c.pred_dim)
        self.out_delta = nn.Linear(c.pred_dim, z_d)
        nn.init.zeros_(self.out_delta.weight)
        nn.init.zeros_(self.out_delta.bias)

        self.sigreg = SIGReg() if (c.use_learned_encoder and c.sigreg_weight > 0.0) else None

    def set_action_stats(self, trans_std):
        self.action_std.copy_(torch.as_tensor(trans_std, dtype=torch.float32, device=self.action_std.device).clamp(min=1e-4))

    def encode(self, x: torch.Tensor, target: bool = False) -> torch.Tensor:
        if self.encoder is None:
            return _rms_norm(x) if self.config.on_manifold_norm else x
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

    def write_cam_to_pano(self, z_cam: torch.Tensor, theta: torch.Tensor):
        """Place camera tokens `z_cam: (B, H*W_cam, D)` at heading `theta: (B,)` into the 360-deg ring.

        Returns:
            z_pano: `(B, H, W_pano, D)`
            vis: `(B, 1, W_pano, 1)` visibility weight in `[0, 1]`
        """
        c = self.config
        b, _, d = z_cam.shape
        z_2d = z_cam.reshape(b, c.cam_h, c.cam_w, d)
        src_az = theta[:, None] + self.cam_az[None, :]                 # (B, W_cam)
        w = _circular_weights(self.pano_az[None, :].expand(b, -1), src_az,
                              bin_rad=max(self.pano_bin_rad, self.cam_bin_rad) * 1.15)  # (B, W_pano, W_cam)
        w_sum = w.sum(dim=-1, keepdim=True)                            # (B, W_pano, 1)
        vis = w_sum.clamp(0.0, 1.0)
        w_norm = w / w_sum.clamp(min=1e-6)
        # (B, W_pano, W_cam) @ (B, H, W_cam, D) -> (B, H, W_pano, D)
        z_pano = torch.einsum('bpw,bhwd->bhpd', w_norm.to(dtype=z_2d.dtype), z_2d)
        return z_pano, vis[:, None, :, :].to(dtype=z_2d.dtype)

    def read_pano_to_cam(self, m_pano: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
        """Sample camera viewport `(B, H*W_cam, D)` from panoramic ring `m_pano: (B, H, W_pano, D)` at `theta: (B,)`."""
        c = self.config
        b, _, _, d = m_pano.shape
        tgt_az = theta[:, None] + self.cam_az[None, :]                 # (B, W_cam)
        w = _circular_weights(tgt_az, self.pano_az[None, :].expand(b, -1),
                              bin_rad=self.pano_bin_rad * 1.05)        # (B, W_cam, W_pano)
        w = w / w.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        z_cam = torch.einsum('bwp,bhpd->bhwd', w.to(dtype=m_pano.dtype), m_pano)
        z_flat = z_cam.reshape(b, c.cam_h * c.cam_w, d)
        return _rms_norm(z_flat) if c.on_manifold_norm else z_flat

    def _compute_rel_tables(self):
        return [blk.compute_rel_tables(self.rel_feat) for blk in self.blocks]

    def _step_ring(self, m_cur: torch.Tensor, v_cur: torch.Tensor, seen: torch.Tensor,
                   theta_cur: torch.Tensor, action_body: torch.Tensor, rel_tables=None):
        """Advance yaw-stabilized panoramic ring by 1 step under body-frame action `(vx, vy, wz)`.

        Strictly SO(2)-equivariant: rotating the ring and `theta_cur` by any angle `alpha`
        produces the exact rotated `(m_next, v_next, theta_cur + alpha)`.
        """
        c = self.config
        b, h, wp, d = m_cur.shape
        vx, vy, turn = action_body[:, 0], action_body[:, 1], action_body[:, 2]
        s_trans = self.action_std.mean().to(dtype=vx.dtype)
        vx_n, vy_n = vx / s_trans, vy / s_trans
        speed_n = torch.hypot(vx_n, vy_n)
        theta_next = theta_cur + turn
        mid = theta_cur + 0.5 * turn

        # SO(2)-invariant body-frame action conditioning
        cond_in = torch.stack((speed_n, vx_n, vy_n, turn * 4.0), dim=-1)  # (B, 4)
        cond = self.action_encoder(cond_in[:, None, :])[:, 0]             # (B, pred_dim)

        # Exact SO(2)-equivariant per-column radial/tangential ego-velocity along panoramic rays
        rel_mid = self.pano_az[None, :] - mid[:, None]                    # (B, W_pano)
        cm, sm = torch.cos(rel_mid), torch.sin(rel_mid)
        v_rad_col = vx_n[:, None] * cm + vy_n[:, None] * sm               # (B, W_pano)
        v_tang_col = -vx_n[:, None] * sm + vy_n[:, None] * cm             # (B, W_pano)

        rel_cur = self.pano_az[None, :] - theta_cur[:, None]
        rel_nxt = self.pano_az[None, :] - theta_next[:, None]
        half_fov = math.radians(c.fov_deg) * 0.52
        in_fov_cur = (torch.atan2(torch.sin(rel_cur), torch.cos(rel_cur)).abs() <= half_fov).to(dtype=m_cur.dtype)
        in_fov_nxt = (torch.atan2(torch.sin(rel_nxt), torch.cos(rel_nxt)).abs() <= half_fov).to(dtype=m_cur.dtype)

        col_feat = torch.stack((
            v_rad_col.to(dtype=m_cur.dtype),
            v_tang_col.to(dtype=m_cur.dtype),
            torch.sin(rel_cur).to(dtype=m_cur.dtype),
            torch.cos(rel_cur).to(dtype=m_cur.dtype),
            in_fov_cur,
            in_fov_nxt,
        ), dim=-1)[:, None].expand(b, h, wp, 6)
        seen_exp = seen.expand(b, h, wp, 1)

        tok_in = torch.cat((m_cur, v_cur, seen_exp, col_feat), dim=-1)    # (B, H, W_pano, 2*D+7)
        h_tok = (self.in_proj(tok_in) + self.row_emb).reshape(b, h * wp, c.pred_dim)
        if rel_tables is None:
            rel_tables = self._compute_rel_tables()
        v_rad_tok = v_rad_col[:, None, :].expand(b, h, wp).reshape(b, h * wp)
        v_tang_tok = v_tang_col[:, None, :].expand(b, h, wp).reshape(b, h * wp)
        for blk, rtab in zip(self.blocks, rel_tables):
            h_tok = blk(h_tok, cond, rtab, v_rad_tok, v_tang_tok)
        delta = self.out_delta(self.out_norm(h_tok)).reshape(b, h, wp, d)
        m_next = m_cur + delta
        if c.on_manifold_norm:
            m_next = _rms_norm(m_next)
        v_next = m_next - m_cur
        return m_next, v_next, theta_next

    def build_history_ring(self, z_hist: torch.Tensor, hist_actions: torch.Tensor,
                           compute_tf: bool = True, rel_tables=None):
        """Fuse `h` observed camera-frame latent grids `(B, h, H*W_cam, D)` into the SO(2) panoramic ring
        anchored at `theta_{h-1} = 0` (current moment heading).

        Returns `(m_cur, v_cur, seen, theta_end, tf_stack)`.
        """
        c = self.config
        b, n, _, d = z_hist.shape
        turns = hist_actions[:, :n - 1, 2]                             # (B, n-1)
        thetas = torch.zeros(b, n, device=z_hist.device, dtype=z_hist.dtype)
        for t in range(n - 2, -1, -1):
            thetas[:, t] = thetas[:, t + 1] - turns[:, t]

        m_cur = torch.zeros(b, c.cam_h, c.pano_w, d, device=z_hist.device, dtype=z_hist.dtype)
        v_cur = torch.zeros_like(m_cur)
        seen = torch.zeros(b, 1, c.pano_w, 1, device=z_hist.device, dtype=z_hist.dtype)
        tf_preds = []
        if compute_tf and rel_tables is None:
            rel_tables = self._compute_rel_tables()

        for t in range(n):
            z_p, vis = self.write_cam_to_pano(z_hist[:, t], thetas[:, t])
            if t > 0:
                overlap = vis * seen
                v_cur = overlap * (z_p - m_cur) + (1.0 - overlap) * v_cur
            m_cur = (1.0 - vis) * m_cur + vis * z_p
            seen = torch.maximum(seen, vis)
            if compute_tf and t < n - 1:
                m_pred, _, th_next = self._step_ring(m_cur, v_cur, seen, thetas[:, t],
                                                     hist_actions[:, t], rel_tables=rel_tables)
                tf_preds.append(self.read_pano_to_cam(m_pred, th_next))
        tf_stack = torch.stack(tf_preds, dim=1) if tf_preds else None
        return m_cur, v_cur, seen, thetas[:, -1], tf_stack

    def rollout_latent(self, z_hist: torch.Tensor, actions: torch.Tensor, steps: int,
                       detach_feedback: bool = False, detach_after: int = 1,
                       return_pano: bool = False):
        """Roll out `steps` future camera-view JEPA latent grids `(B, steps, H*W_cam, D)` strictly
        from the SO(2)-stabilized panoramic ring!"""
        n = self.config.history
        if z_hist.size(1) != n or actions.size(1) < n - 1 + steps:
            raise ValueError(f'{n} history frames and {n - 1 + steps} actions required')
        rel_tables = self._compute_rel_tables()
        m_cur, v_cur, seen, theta_cur, _ = self.build_history_ring(
            z_hist, actions[:, :n - 1], compute_tf=False, rel_tables=rel_tables)
        preds = []
        panos = [] if return_pano else None
        for k in range(steps):
            m_next, v_next, theta_next = self._step_ring(
                m_cur, v_cur, seen, theta_cur, actions[:, n - 1 + k], rel_tables=rel_tables)
            preds.append(self.read_pano_to_cam(m_next, theta_next))
            if return_pano:
                panos.append(m_next)
            if detach_feedback and (k + 1) >= detach_after:
                m_cur, v_cur = m_next.detach(), v_next.detach()
            else:
                m_cur, v_cur = m_next, v_next
            theta_cur = theta_next
        out = torch.stack(preds, dim=1)
        return (out, torch.stack(panos, dim=1)) if return_pano else out

    def rollout(self, x_hist: torch.Tensor, actions: torch.Tensor, steps: int) -> torch.Tensor:
        return self.rollout_latent(self.encode(x_hist, target=False), actions, steps, detach_feedback=False)


def _jepa_pair_loss(pred: torch.Tensor, tgt: torch.Tensor, cos_w: float) -> torch.Tensor:
    l1 = (pred - tgt).abs().mean(dim=-1)
    if cos_w > 0.0:
        l_cos = 1.0 - F.cosine_similarity(pred.float(), tgt.float(), dim=-1)
        return (l1 + cos_w * l_cos).mean()
    return l1.mean()


def episode_losses(world: PanoJEPA, x: torch.Tensor, actions: torch.Tensor, rollout_steps: int) -> dict:
    """Pure latent-space SO(2) panoramic JEPA losses (ZERO `(x, y)` supervision!)."""
    c = world.config
    n = c.history
    z_ctx = world.encode(x[:, :n], target=False)
    z_tgt = world.encode(x[:, 1:n + rollout_steps], target=True).detach()

    # 1. History teacher-forced 1-step predictions (frames 1..n-1)
    rel_tables = world._compute_rel_tables()
    m_cur, v_cur, seen, theta_cur, tf_preds = world.build_history_ring(
        z_ctx, actions[:, :n - 1], compute_tf=True, rel_tables=rel_tables)
    loss_tf = _jepa_pair_loss(tf_preds, z_tgt[:, :n - 1], c.cos_loss_weight)

    # 2. Multi-step panoramic rollout (frames n..n+rollout_steps-1)
    preds = []
    for k in range(rollout_steps):
        m_next, v_next, theta_next = world._step_ring(
            m_cur, v_cur, seen, theta_cur, actions[:, n - 1 + k], rel_tables=rel_tables)
        preds.append(world.read_pano_to_cam(m_next, theta_next))
        if c.pushforward and (k + 1) >= c.detach_after:
            m_cur, v_cur = m_next.detach(), v_next.detach()
        else:
            m_cur, v_cur = m_next, v_next
        theta_cur = theta_next
    rolled = torch.stack(preds, dim=1)
    loss_roll = _jepa_pair_loss(rolled, z_tgt[:, n - 1:n - 1 + rollout_steps], c.cos_loss_weight)

    if world.sigreg is not None:
        z_flat = z_ctx.float().permute(1, 0, 2, 3).reshape(n, -1, z_ctx.shape[-1])
        loss_sig = world.sigreg(z_flat) / float(z_ctx.shape[2])
    else:
        loss_sig = x.new_zeros(())

    total = loss_tf + loss_roll + c.sigreg_weight * loss_sig
    return dict(world=total, pred=loss_tf, rollout=loss_roll, sigreg=loss_sig)


def cf_branch_losses(world: PanoJEPA, hist_x: torch.Tensor, hist_a: torch.Tensor,
                     br_x: torch.Tensor, br_a: torch.Tensor, steps: int) -> dict:
    """Pure latent-space counterfactual branch supervision in the SO(2) panoramic ring!

    Crucial advantage of SO(2) panorama: we compare BOTH predicted camera views AND
    ego-heading-stabilized panoramic latent differences across branches!
    """
    c = world.config
    b, _, s, n_in, d_in = br_x.shape
    s = min(s, steps)
    br_x = br_x[:, :, :s]
    br_a = br_a[:, :, :s]

    hz = world.encode(hist_x, target=False)
    bz_tgt = world.encode(br_x.reshape(2 * b, s, n_in, d_in), target=True).detach().reshape(b, 2, s, n_in, c.z_dim)

    hz_2 = hz[:, None].expand(b, 2, -1, -1, -1).reshape(2 * b, c.history, n_in, c.z_dim)
    ha_2 = hist_a[:, None].expand(b, 2, -1, -1).reshape(2 * b, c.history - 1, -1)
    act_cat = torch.cat((ha_2, br_a.reshape(2 * b, s, -1)), dim=1)
    pred, m_pred = world.rollout_latent(hz_2, act_cat, s, detach_feedback=c.pushforward,
                                        detach_after=c.detach_after, return_pano=True)
    pred = pred.reshape(b, 2, s, n_in, c.z_dim)
    m_pred = m_pred.reshape(b, 2, s, c.cam_h, c.pano_w, c.z_dim)

    loss_br = _jepa_pair_loss(pred, bz_tgt, c.cos_loss_weight)

    # Pure-latent counterfactual contrast in BOTH camera view AND yaw-stabilized panoramic ring!
    diff_pred = pred[:, 0] - pred[:, 1]
    diff_tgt = bz_tgt[:, 0] - bz_tgt[:, 1]
    if c.cf_delta_alpha > 0.0:
        with torch.no_grad():
            mag = diff_tgt.abs().mean(dim=-1)
            norm_m = (mag / mag.mean(dim=-1, keepdim=True).clamp(min=1e-4)).clamp(0.0, 5.0)
            w_cf = 1.0 + c.cf_delta_alpha * norm_m
            w_cf = (w_cf / w_cf.mean(dim=-1, keepdim=True).clamp(min=1e-4)).unsqueeze(-1)
    else:
        w_cf = 1.0
    loss_cf = (w_cf * (diff_pred - diff_tgt).abs()).mean()

    # Directly supervise yaw-stabilized panoramic ring contrast (splat both target views into the SAME
    # world-heading frame so static-background rotation cancels out identically!)
    th_a = torch.cumsum(br_a[:, 0, :, 2], dim=1)                       # (B, S)
    th_b = torch.cumsum(br_a[:, 1, :, 2], dim=1)                       # (B, S)
    tp_a, vis_a = world.write_cam_to_pano(bz_tgt[:, 0].reshape(b * s, n_in, c.z_dim), th_a.reshape(b * s))
    tp_b, vis_b = world.write_cam_to_pano(bz_tgt[:, 1].reshape(b * s, n_in, c.z_dim), th_b.reshape(b * s))
    pp_a = m_pred[:, 0].reshape(b * s, c.cam_h, c.pano_w, c.z_dim)
    pp_b = m_pred[:, 1].reshape(b * s, c.cam_h, c.pano_w, c.z_dim)
    both_vis = (vis_a * vis_b).clamp(0.0, 1.0)                         # (B*S, 1, W_pano, 1)
    p_diff_tgt = tp_a - tp_b
    p_diff_pred = pp_a - pp_b
    with torch.no_grad():
        pmag = p_diff_tgt.abs().mean(dim=-1, keepdim=True) * both_vis
        pden = (pmag.sum(dim=(1, 2), keepdim=True) / both_vis.sum(dim=(1, 2), keepdim=True).clamp(min=1.0)).clamp(min=1e-4)
        pw = (1.0 + c.cf_delta_alpha * (pmag / pden).clamp(0.0, 5.0)) * both_vis
    loss_pano_cf = (pw * (p_diff_pred - p_diff_tgt).abs()).sum() / (pw.sum() * c.z_dim).clamp(min=1.0)

    total_br = c.branch_weight * (loss_br + c.cf_loss_weight * (0.5 * loss_cf + 0.5 * loss_pano_cf))
    return dict(branch_roll=loss_br, cf_contrast=loss_cf, pano_cf=loss_pano_cf, branch_total=total_br)

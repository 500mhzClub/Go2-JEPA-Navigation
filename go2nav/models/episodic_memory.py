"""Episodic Latent-Memory Value Transformer (`ELM-V`) for Zero-Map, Zero-Grid Spatial H-JEPA Navigation.

Replaces BOTH prior floorplans (`Fields`) AND hand-coded frontier heuristics with a pure-latent
neural episodic memory trained to predict the exact belief-state optimistic geodesic cost-to-go
`V*(q, g | O_{0:t})` directly from a sequence of frozen Spatial H-JEPA latents and odometry poses:

    M_t = { (z_1(tau_i), pose(tau_i)) }_{i=1..N},   N <= N_max

Key geometric properties:
- **Zero occupancy grid, zero raycasting, zero frontier heuristics at inference.**
- **SO(2)-equivariant ego-frame alignment:** each memory keyframe's 36 circularly-ordered frozen
  H-JEPA tokens `z_1(tau_i) in R^{36 x 128}` are smoothly circular-shifted by `(yaw_i - yaw_ref)`
  into the current ego compass heading before directional circular-conv compression.
- **SE(2) geometry-biased multi-hop message passing:** memory tokens `{m_1..m_N}` and the goal
  token `G` exchange multi-hop reachability information via Pre-Norm self-attention with learned
  pairwise relative-position bias `B(dx_ij, dy_ij, ||dp_ij||, cos, sin)`.
- **Exact Euclidean lower-bound parameterization:**
      V_hat(q, g | M_t) = ||q - g||_2 + softplus(Delta_hat(q, g | M_t))
  plus auxiliary multi-task logits (`seen_wall`, `seen_free`) that anchor spatial geometry decoding
  out of frozen H-JEPA latents during training (zero grid at inference).
"""
from dataclasses import asdict, dataclass
import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class EpisodicMemoryConfig:
    n_sectors: int = 36
    z_dim: int = 128
    d_model: int = 192
    n_heads: int = 6
    n_enc_layers: int = 6
    n_dec_layers: int = 2
    mlp_ratio: float = 2.5
    dropout: float = 0.05
    max_mem: int = 96
    dist_scale_m: float = 6.0
    use_ray_index: bool = False
    ray_dim: int = 32
    edge_head_dim: int = 12
    ring_mount_m: float = 0.30
    use_time_age: bool = False
    use_dynamic_heads: bool = False


def rotate_ring_tokens(z: torch.Tensor, delta_yaw: torch.Tensor) -> torch.Tensor:
    """Smoothly circular-shift `36`-sector ring tokens `(..., S, D)` by `delta_yaw` radians.

    If token `s` sits at body azimuth `theta_s` in frame `i`, and frame `i` is rotated by
    `delta_yaw = yaw_i - yaw_ref` relative to the reference frame, then azimuth `phi` in the
    reference frame corresponds to body azimuth `phi - delta_yaw` in frame `i`.
    """
    n_sec = z.shape[-2]
    step = 2.0 * math.pi / float(n_sec)
    # Index in frame i corresponding to each reference-frame sector s: idx = (s - delta_yaw/step) mod S
    base = torch.arange(n_sec, device=z.device, dtype=z.dtype)
    shift = (delta_yaw.to(z.dtype) / step).unsqueeze(-1)               # (..., 1)
    idx = (base - shift) % float(n_sec)                                # (..., S)
    i0 = torch.floor(idx).long() % n_sec
    i1 = (i0 + 1) % n_sec
    w1 = (idx - torch.floor(idx)).unsqueeze(-1)                        # (..., S, 1)
    w0 = 1.0 - w1
    d = z.shape[-1]
    z0 = torch.gather(z, -2, i0.unsqueeze(-1).expand(*i0.shape, d))
    z1 = torch.gather(z, -2, i1.unsqueeze(-1).expand(*i1.shape, d))
    return w0 * z0 + w1 * z1


class RingLatentCompressor(nn.Module):
    """Compress ego-aligned `36 x 128` frozen H-JEPA ring tokens into a direction-preserving `d_model` vector.

    Implemented via exact `k=3` circular `torch.roll` + `Linear` (pure GEMM, zero MIOpen dynamic-shape overhead).
    """

    def __init__(self, z_dim: int = 128, d_model: int = 192, n_bins: int = 12):
        super().__init__()
        self.n_bins = int(n_bins)
        self.in_proj = nn.Linear(z_dim, 96)
        self.circ1 = nn.Linear(96 * 3, 96)
        self.norm1 = nn.LayerNorm(96)
        self.circ2 = nn.Linear(96 * 3, 64)
        self.norm2 = nn.LayerNorm(64)
        self.out = nn.Sequential(
            nn.Linear(64 * self.n_bins, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )

    def forward(self, z_aligned: torch.Tensor) -> torch.Tensor:
        """`z_aligned`: `(..., S, z_dim)` -> `(..., d_model)`."""
        lead = z_aligned.shape[:-2]
        n_sec, z_dim = z_aligned.shape[-2], z_aligned.shape[-1]
        x = self.in_proj(z_aligned.reshape(-1, n_sec, z_dim))          # (N, S, 96)
        x = F.gelu(self.norm1(self.circ1(torch.cat((x.roll(1, 1), x, x.roll(-1, 1)), dim=-1))))
        x = F.gelu(self.norm2(self.circ2(torch.cat((x.roll(1, 1), x, x.roll(-1, 1)), dim=-1))))
        # Exact 12-bin (30-deg) directional pooling preserves full 360-deg corridor layout!
        if n_sec % self.n_bins == 0:
            x = x.view(x.shape[0], self.n_bins, n_sec // self.n_bins, 64).mean(dim=2).flatten(1)
        else:
            x = F.adaptive_avg_pool1d(x.transpose(1, 2), self.n_bins).flatten(1)
        return self.out(x).reshape(*lead, -1)


class RingRayProjector(nn.Module):
    """Project each keyframe's `36 x 128` frozen H-JEPA ring tokens into compact `36 x ray_dim` directional tokens."""

    def __init__(self, z_dim: int = 128, ray_dim: int = 32):
        super().__init__()
        self.in_proj = nn.Linear(z_dim, 64)
        self.circ1 = nn.Linear(64 * 3, 64)
        self.norm1 = nn.LayerNorm(64)
        self.circ2 = nn.Linear(64 * 3, ray_dim)
        self.norm2 = nn.LayerNorm(ray_dim)

    def forward(self, mem_z: torch.Tensor) -> torch.Tensor:
        """`mem_z`: `(B, N, S, z_dim)` -> `(B, N, S, ray_dim)` in each keyframe's native body frame."""
        bsz, n_mem, n_sec, z_dim = mem_z.shape
        x = self.in_proj(mem_z.reshape(-1, n_sec, z_dim))
        x = F.gelu(self.norm1(self.circ1(torch.cat((x.roll(1, 1), x, x.roll(-1, 1)), dim=-1))))
        x = F.gelu(self.norm2(self.circ2(torch.cat((x.roll(1, 1), x, x.roll(-1, 1)), dim=-1))))
        return x.view(bsz, n_mem, n_sec, -1)


def sample_ray_tokens(
    ray_feat: torch.Tensor,
    src_xy: torch.Tensor,
    src_yaw: torch.Tensor,
    dst_xy: torch.Tensor,
    ring_mount_m: float = 0.30,
    dist_scale: float = 6.0,
) -> torch.Tensor:
    """Bilinearly sample each keyframe `k`'s directional H-JEPA token along the exact polar ray to every `dst_xy[q]`.

    Args:
        ray_feat: `(B, N, S, R)` directional H-JEPA tokens in each keyframe's body frame (`s=0 -> -pi`, `s=S/2 -> 0`).
        src_xy: `(B, N, 2)` keyframe positions.
        src_yaw: `(B, N)` keyframe headings.
        dst_xy: `(B, Q, 2)` target positions (memory nodes or candidate queries).

    Returns:
        `(B, Q, N, R + 5)` exact SO(2)-invariant polar ray features `[z_ray, r/scale, log1p(r), cos(a), sin(a), 1/(r+0.15)]`.
    """
    bsz, n_mem, n_sec, r_dim = ray_feat.shape
    q_len = dst_xy.shape[1]
    mount = src_xy + ring_mount_m * torch.stack((torch.cos(src_yaw), torch.sin(src_yaw)), dim=-1)  # (B, N, 2)
    off = dst_xy.unsqueeze(2) - mount.unsqueeze(1)                     # (B, Q, N, 2)
    dx, dy = off[..., 0], off[..., 1]
    r = torch.sqrt(dx * dx + dy * dy + 1e-6)
    world_az = torch.atan2(dy, dx)
    rel_az = torch.remainder(world_az - src_yaw.unsqueeze(1) + math.pi, 2.0 * math.pi) - math.pi  # [-pi, pi)

    step = 2.0 * math.pi / float(n_sec)
    idx = torch.remainder((rel_az + math.pi) / step, float(n_sec))     # (B, Q, N) in [0, S)
    i0 = torch.floor(idx).long() % n_sec
    i1 = (i0 + 1) % n_sec
    w1 = (idx - torch.floor(idx)).to(ray_feat.dtype).unsqueeze(-1)     # (B, Q, N, 1)
    w0 = 1.0 - w1

    # Gather along sector dim S=2 for every (b, q, n): permute ray_feat to (B, N, S, R) -> index with (B, N, Q)
    rf = ray_feat                                                      # (B, N, S, R)
    i0_bnq = i0.transpose(1, 2).unsqueeze(-1).expand(bsz, n_mem, q_len, r_dim)
    i1_bnq = i1.transpose(1, 2).unsqueeze(-1).expand(bsz, n_mem, q_len, r_dim)
    z0 = torch.gather(rf, 2, i0_bnq).transpose(1, 2)                   # (B, Q, N, R)
    z1 = torch.gather(rf, 2, i1_bnq).transpose(1, 2)                   # (B, Q, N, R)
    z_ray = w0 * z0 + w1 * z1

    geom = torch.stack((
        r / dist_scale,
        torch.log1p(r),
        torch.cos(rel_az),
        torch.sin(rel_az),
        1.0 / (r + 0.15),
    ), dim=-1).to(ray_feat.dtype)
    return torch.cat((z_ray, geom), dim=-1)


def _pairwise_geom_features(p_q: torch.Tensor, p_k: torch.Tensor, dist_scale: float) -> torch.Tensor:
    """Pairwise relative 2D geometry `(B, Q, K, 6)` between positions `p_q (B, Q, 2)` and `p_k (B, K, 2)`."""
    diff = p_q.unsqueeze(2) - p_k.unsqueeze(1)                         # (B, Q, K, 2)
    dx, dy = diff[..., 0], diff[..., 1]
    dist = torch.sqrt(dx * dx + dy * dy + 1e-6)
    inv_d = 1.0 / (dist + 0.05)
    return torch.stack((
        dx / dist_scale,
        dy / dist_scale,
        dist / dist_scale,
        torch.log1p(dist),
        dx * inv_d,
        dy * inv_d,
    ), dim=-1)


class GeomBiasedAttention(nn.Module):
    """Multi-head attention with learned SE(2) pairwise relative-geometry bias and optional polar ray-edge messages."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0, edge_head_dim: int = 0):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.edge_head_dim = int(edge_head_dim)
        self.scale = self.head_dim ** -0.5
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.o_proj = nn.Linear(d_model, d_model)
        self.bias_mlp = nn.Sequential(
            nn.Linear(6, 32),
            nn.GELU(),
            nn.Linear(32, n_heads),
        )
        self.edge_o = nn.Linear(n_heads * self.edge_head_dim, d_model) if self.edge_head_dim > 0 else None
        self.drop = nn.Dropout(dropout)

    def forward(self, x_q: torch.Tensor, x_kv: torch.Tensor, geom_qk: torch.Tensor,
                kv_mask: Optional[torch.Tensor] = None,
                ray_bias: Optional[torch.Tensor] = None,
                ray_msg: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            x_q: `(B, Q, D)`
            x_kv: `(B, K, D)`
            geom_qk: `(B, Q, K, 6)` pairwise relative geometry
            kv_mask: optional `(B, K)` bool (`True` = valid token, `False` = pad)
            ray_bias: optional `(B, Q, K, H)` polar ray-indexed attention logit bias
            ray_msg: optional `(B, Q, K, H, E_d)` polar ray-indexed edge value messages
        """
        bsz, q_len, d_model = x_q.shape
        k_len = x_kv.shape[1]
        q = self.q_proj(x_q).view(bsz, q_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x_kv).view(bsz, k_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x_kv).view(bsz, k_len, self.n_heads, self.head_dim).transpose(1, 2)

        logits = torch.matmul(q, k.transpose(-2, -1)) * self.scale     # (B, H, Q, K)
        bias = self.bias_mlp(geom_qk).permute(0, 3, 1, 2)              # (B, H, Q, K)
        logits = logits + bias
        if ray_bias is not None:
            logits = logits + ray_bias.permute(0, 3, 1, 2)
        if kv_mask is not None:
            logits = logits.masked_fill(~kv_mask[:, None, None, :], -1e4)
        attn = self.drop(F.softmax(logits, dim=-1))
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(bsz, q_len, d_model)
        out = self.o_proj(out)
        if self.edge_o is not None and ray_msg is not None:
            e_agg = torch.einsum('bhqk,bqkhe->bqhe', attn, ray_msg).reshape(bsz, q_len, -1)
            out = out + self.edge_o(e_agg)
        return out


class GeomEncoderLayer(nn.Module):
    def __init__(self, d_model: int, n_heads: int, mlp_ratio: float = 2.5, dropout: float = 0.05, edge_head_dim: int = 0):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = GeomBiasedAttention(d_model, n_heads, dropout=dropout, edge_head_dim=edge_head_dim)
        self.norm2 = nn.LayerNorm(d_model)
        hid = int(round(d_model * mlp_ratio))
        self.mlp = nn.Sequential(
            nn.Linear(d_model, hid),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hid, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, geom: torch.Tensor, mask: torch.Tensor,
                ray_bias: Optional[torch.Tensor] = None, ray_msg: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), self.norm1(x), geom, kv_mask=mask, ray_bias=ray_bias, ray_msg=ray_msg)
        x = x + self.mlp(self.norm2(x))
        return x


class GeomDecoderLayer(nn.Module):
    def __init__(self, d_model: int, n_heads: int, mlp_ratio: float = 2.5, dropout: float = 0.05, edge_head_dim: int = 0):
        super().__init__()
        self.norm_q = nn.LayerNorm(d_model)
        self.norm_kv = nn.LayerNorm(d_model)
        self.xattn = GeomBiasedAttention(d_model, n_heads, dropout=dropout, edge_head_dim=edge_head_dim)
        self.norm2 = nn.LayerNorm(d_model)
        hid = int(round(d_model * mlp_ratio))
        self.mlp = nn.Sequential(
            nn.Linear(d_model, hid),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hid, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, q: torch.Tensor, kv: torch.Tensor, geom_qk: torch.Tensor, kv_mask: torch.Tensor,
                ray_bias: Optional[torch.Tensor] = None, ray_msg: Optional[torch.Tensor] = None) -> torch.Tensor:
        q = q + self.xattn(self.norm_q(q), self.norm_kv(kv), geom_qk, kv_mask=kv_mask, ray_bias=ray_bias, ray_msg=ray_msg)
        q = q + self.mlp(self.norm2(q))
        return q


class EpisodicLatentMemoryValue(nn.Module):
    """Pure-latent Episodic Memory Transformer predicting belief-state cost-to-go `V(q, g | M_t)`."""

    def __init__(self, cfg: Optional[EpisodicMemoryConfig] = None):
        super().__init__()
        self.cfg = cfg or EpisodicMemoryConfig()
        d = self.cfg.d_model

        self.ring_comp = RingLatentCompressor(self.cfg.z_dim, d_model=d, n_bins=12)
        # Memory token spatial-temporal positional encoding: (rel_x, rel_y, dist_to_cur, dx_goal, dy_goal, dist_goal, recency[, log_age])
        mem_pos_in = 8 if self.cfg.use_time_age else 7
        self.mem_pos_mlp = nn.Sequential(
            nn.Linear(mem_pos_in, d),
            nn.GELU(),
            nn.Linear(d, d),
        )
        # Goal token embedding: (goal_x, goal_y, dist_goal)
        self.goal_mlp = nn.Sequential(
            nn.Linear(3, d),
            nn.GELU(),
            nn.Linear(d, d),
        )
        # Query token embedding: (q_x, q_y, dist_cur, q_x - g_x, q_y - g_y, dist_goal)
        self.query_mlp = nn.Sequential(
            nn.Linear(6, d),
            nn.GELU(),
            nn.Linear(d, d),
        )
        self.type_mem = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.type_goal = nn.Parameter(torch.randn(1, 1, d) * 0.02)

        ehd = int(self.cfg.edge_head_dim) if self.cfg.use_ray_index else 0
        if self.cfg.use_ray_index:
            self.ray_proj = RingRayProjector(self.cfg.z_dim, ray_dim=self.cfg.ray_dim)
            r_in = self.cfg.ray_dim + 5
            r_out = self.cfg.n_heads + self.cfg.n_heads * ehd
            self.ray_enc_mlp = nn.Sequential(nn.Linear(r_in, 96), nn.GELU(), nn.Linear(96, r_out))
            self.ray_dec_mlp = nn.Sequential(nn.Linear(r_in, 96), nn.GELU(), nn.Linear(96, r_out))
        else:
            self.ray_proj = None

        self.enc_layers = nn.ModuleList([
            GeomEncoderLayer(d, self.cfg.n_heads, self.cfg.mlp_ratio, self.cfg.dropout, edge_head_dim=ehd)
            for _ in range(self.cfg.n_enc_layers)
        ])
        self.enc_norm = nn.LayerNorm(d)

        self.dec_layers = nn.ModuleList([
            GeomDecoderLayer(d, self.cfg.n_heads, self.cfg.mlp_ratio, self.cfg.dropout, edge_head_dim=ehd)
            for _ in range(self.cfg.n_dec_layers)
        ])
        self.dec_norm = nn.LayerNorm(d)

        # Output heads on decoded query representation
        self.detour_head = nn.Sequential(nn.Linear(d, d // 2), nn.GELU(), nn.Linear(d // 2, 1))
        self.wall_head = nn.Sequential(nn.Linear(d, d // 2), nn.GELU(), nn.Linear(d // 2, 1))
        self.free_head = nn.Sequential(nn.Linear(d, d // 2), nn.GELU(), nn.Linear(d // 2, 1))

        # Optional v3 counterfactual dynamic-blockage heads conditioned on predicted future H-JEPA latent `query_z2`
        if self.cfg.use_dynamic_heads:
            self.fut_ring_comp = RingLatentCompressor(self.cfg.z_dim, d_model=d, n_bins=12)
            self.query_yaw_mlp = nn.Sequential(nn.Linear(2, d), nn.GELU(), nn.Linear(d, d))
            self.dyn_excess_head = nn.Sequential(nn.Linear(d, d // 2), nn.GELU(), nn.Linear(d // 2, 1))
            self.sealed_head = nn.Sequential(nn.Linear(d, d // 2), nn.GELU(), nn.Linear(d // 2, 1))
        else:
            self.fut_ring_comp = None
            self.query_yaw_mlp = None
            self.dyn_excess_head = None
            self.sealed_head = None

    def _split_ray_edge(self, raw: torch.Tensor, pad_goal_col: bool = True):
        """Split `(B, Q, N, H + H*E_d)` into `bias (B, Q, K, H)` and `msg (B, Q, K, H, E_d)` (zero-padding Goal col)."""
        bsz, q_len, n_mem, _ = raw.shape
        h, ehd = self.cfg.n_heads, self.cfg.edge_head_dim
        bias = raw[..., :h]
        msg = raw[..., h:].view(bsz, q_len, n_mem, h, ehd)
        if pad_goal_col:
            bias = F.pad(bias, (0, 0, 0, 1))                           # Goal key has zero ray edge
            msg = F.pad(msg, (0, 0, 0, 0, 0, 1))
        return bias, msg

    def encode_memory(
        self,
        mem_z: torch.Tensor,
        mem_xy: torch.Tensor,
        mem_yaw: torch.Tensor,
        mem_mask: torch.Tensor,
        goal_xy: torch.Tensor,
        mem_recency: Optional[torch.Tensor] = None,
        mem_age_s: Optional[torch.Tensor] = None,
    ):
        """Encode episodic latent memory + goal into contextualized memory tokens `(B, N+1, D)`.

        All coordinates (`mem_xy`, `goal_xy`) and angles (`mem_yaw`) MUST be in the current ego frame
        (current robot at `(0, 0)`, heading `0`).
        """
        bsz, n_mem = mem_xy.shape[:2]
        scale = float(self.cfg.dist_scale_m)

        # 1. Align every keyframe's 36 circular H-JEPA tokens to the current ego compass heading (yaw=0)
        z_aligned = rotate_ring_tokens(mem_z, mem_yaw)                 # (B, N, 36, z_dim)
        m_lat = self.ring_comp(z_aligned)                              # (B, N, D)

        # 2. Spatial + goal-relative + recency (+ optional continuous age) positional features for each memory keyframe
        d_cur = torch.linalg.norm(mem_xy, dim=-1, keepdim=True)
        g_off = mem_xy - goal_xy.unsqueeze(1)
        d_goal = torch.linalg.norm(g_off, dim=-1, keepdim=True)
        if mem_recency is None:
            mem_recency = torch.linspace(0.0, 1.0, n_mem, device=mem_xy.device, dtype=mem_xy.dtype)[None, :, None].expand(bsz, -1, 1)
        else:
            mem_recency = mem_recency.unsqueeze(-1).to(mem_xy.dtype)
        if self.cfg.use_time_age:
            if mem_age_s is None:
                age_f = torch.zeros_like(mem_recency)
            else:
                age_f = torch.log1p(torch.clamp(mem_age_s.unsqueeze(-1).to(mem_xy.dtype), min=0.0)) / 4.0
            m_feat = torch.cat((mem_xy / scale, d_cur / scale, g_off / scale, d_goal / scale, mem_recency, age_f), dim=-1)
        else:
            m_feat = torch.cat((mem_xy / scale, d_cur / scale, g_off / scale, d_goal / scale, mem_recency), dim=-1)
        m_tok = m_lat + self.mem_pos_mlp(m_feat) + self.type_mem

        # 3. Goal token at `goal_xy`
        g_dist = torch.linalg.norm(goal_xy, dim=-1, keepdim=True)
        g_feat = torch.cat((goal_xy / scale, g_dist / scale), dim=-1)
        g_tok = self.goal_mlp(g_feat).unsqueeze(1) + self.type_goal    # (B, 1, D)

        # 4. Joint SE(2)-geometry-biased (+ optional polar ray-indexed!) multi-hop self-attention across `[M_1..M_N, G]`
        tokens = torch.cat((m_tok, g_tok), dim=1)                      # (B, N+1, D)
        pos_all = torch.cat((mem_xy, goal_xy.unsqueeze(1)), dim=1)     # (B, N+1, 2)
        mask_all = torch.cat((mem_mask, torch.ones((bsz, 1), dtype=torch.bool, device=mem_mask.device)), dim=1)
        geom_mm = _pairwise_geom_features(pos_all, pos_all, scale)

        ray_feat = None
        ray_bias_mm, ray_msg_mm = None, None
        if self.cfg.use_ray_index:
            ray_feat = self.ray_proj(mem_z)                            # (B, N, 36, R)
            rf_mm = sample_ray_tokens(ray_feat, mem_xy, mem_yaw, pos_all,
                                      ring_mount_m=self.cfg.ring_mount_m, dist_scale=scale)
            ray_bias_mm, ray_msg_mm = self._split_ray_edge(self.ray_enc_mlp(rf_mm), pad_goal_col=True)

        for layer in self.enc_layers:
            tokens = layer(tokens, geom_mm, mask_all, ray_bias=ray_bias_mm, ray_msg=ray_msg_mm)
        tokens = self.enc_norm(tokens)
        return dict(tokens=tokens, pos_all=pos_all, mask_all=mask_all,
                    ray_feat=ray_feat, mem_xy=mem_xy, mem_yaw=mem_yaw)

    def decode_queries(
        self,
        mem_state,
        query_xy: torch.Tensor,
        goal_xy: torch.Tensor,
        query_yaw: Optional[torch.Tensor] = None,
        query_z2: Optional[torch.Tensor] = None,
    ) -> dict:
        """Query contextualized episodic memory at candidate positions `query_xy (B, Q, 2)`.

        When `self.cfg.use_dynamic_heads` is enabled and counterfactual future H-JEPA latents
        `query_z2 (B, Q, 36, z_dim)` + `query_yaw (B, Q)` are provided, also predicts
        counterfactual dynamic detour excess (`dyn_excess_m`) and corridor sealing (`sealed_logit`).
        """
        mem_ctx = mem_state['tokens']
        mem_pos_all = mem_state['pos_all']
        mem_mask_all = mem_state['mask_all']
        scale = float(self.cfg.dist_scale_m)
        d_cur = torch.linalg.norm(query_xy, dim=-1, keepdim=True)
        q_to_g = query_xy - goal_xy.unsqueeze(1)
        d_goal = torch.linalg.norm(q_to_g, dim=-1, keepdim=True)
        q_feat = torch.cat((query_xy / scale, d_cur / scale, q_to_g / scale, d_goal / scale), dim=-1)
        q_tok = self.query_mlp(q_feat)                                 # (B, Q, D)

        has_cf = bool(self.cfg.use_dynamic_heads and query_z2 is not None)
        if has_cf:
            q_y = torch.zeros(query_xy.shape[:2], device=query_xy.device, dtype=query_xy.dtype) if query_yaw is None else query_yaw.to(query_xy.dtype)
            z2_aligned = rotate_ring_tokens(query_z2, q_y)             # (B, Q, 36, z_dim) -> ego compass frame
            q_tok = q_tok + self.fut_ring_comp(z2_aligned) + self.query_yaw_mlp(
                torch.stack((torch.cos(q_y), torch.sin(q_y)), dim=-1)
            )

        geom_qm = _pairwise_geom_features(query_xy, mem_pos_all, scale)
        ray_bias_qm, ray_msg_qm = None, None
        if self.cfg.use_ray_index and mem_state['ray_feat'] is not None:
            rf_qm = sample_ray_tokens(mem_state['ray_feat'], mem_state['mem_xy'], mem_state['mem_yaw'], query_xy,
                                      ring_mount_m=self.cfg.ring_mount_m, dist_scale=scale)
            ray_bias_qm, ray_msg_qm = self._split_ray_edge(self.ray_dec_mlp(rf_qm), pad_goal_col=True)

        for layer in self.dec_layers:
            q_tok = layer(q_tok, mem_ctx, geom_qm, mem_mask_all, ray_bias=ray_bias_qm, ray_msg=ray_msg_qm)
        q_tok = self.dec_norm(q_tok)

        euclid = d_goal.squeeze(-1)                                    # (B, Q)
        detour = F.softplus(self.detour_head(q_tok).squeeze(-1))       # (B, Q) >= 0
        value_m = euclid + detour
        wall_logit = self.wall_head(q_tok).squeeze(-1)
        free_logit = self.free_head(q_tok).squeeze(-1)
        out = dict(value_m=value_m, detour_m=detour, wall_logit=wall_logit, free_logit=free_logit)
        if has_cf:
            out['dyn_excess_m'] = F.softplus(self.dyn_excess_head(q_tok).squeeze(-1))
            out['sealed_logit'] = self.sealed_head(q_tok).squeeze(-1)
        return out

    def forward(
        self,
        mem_z: torch.Tensor,
        mem_xy: torch.Tensor,
        mem_yaw: torch.Tensor,
        mem_mask: torch.Tensor,
        goal_xy: torch.Tensor,
        query_xy: torch.Tensor,
        mem_recency: Optional[torch.Tensor] = None,
        mem_age_s: Optional[torch.Tensor] = None,
        query_yaw: Optional[torch.Tensor] = None,
        query_z2: Optional[torch.Tensor] = None,
    ) -> dict:
        mem_state = self.encode_memory(mem_z, mem_xy, mem_yaw, mem_mask, goal_xy, mem_recency, mem_age_s=mem_age_s)
        return self.decode_queries(mem_state, query_xy, goal_xy, query_yaw=query_yaw, query_z2=query_z2)

    def config_dict(self) -> dict:
        return asdict(self.cfg)

"""Self-Supervised Spacetime Dynamic Occupancy Belief Field (`SpacetimeDynamicField`).

Operates strictly on recent frozen Spatial H-JEPA LiDAR sector latents + onboard odometry poses:
- **ZERO prior floorplan** (never receives `world.geometry` or `Fields`),
- **ZERO `(x, y)` walker labels even during training** (supervised 100% self-supervised from
  future raw 360° LiDAR temporal ray consistency on training episodes),
- **ZERO hand-crafted LiDAR clustering, object trackers, or standoff heuristics**.

Architecture:
1. Embeds `H` recent frozen H-JEPA frames (`t - 2.8 .. 0.0 s`, `H x 36 = 288` ray tokens) with
   their exact ego-at-`t` metric ray origin, ray unit direction, and timestamp age.
2. Runs a 4-layer Pre-LN Spacetime Self-Attention Transformer (explicit float32-softmax MHA for
   numerical stability) across all `H x 36` tokens so the network tracks moving obstacles and
   corridor structure in stationary metric `(x, y)` coordinates.
3. Cross-attends arbitrary spacetime queries `(q_x, q_y, dt)` (`dt in [0.0, 6.4 s]`) over the
   contextualized spacetime tokens with exact Euclidean ray-to-query geometric attention bias
   `(along_ray, perp_to_ray, dist, dt + age)` to predict:
   - `occ_logit(q, dt)`: probability a dynamic obstacle breaches clearance at `(q, t + dt)`,
   - `soft_logit(q, dt)`: probability a dynamic obstacle enters the soft clearance zone,
   - `clear_m(q, dt)`: continuous predicted distance `[0, 3.0 m]` to nearest dynamic obstacle surface.
"""
from dataclasses import asdict, dataclass
import math

import torch
from torch import nn
import torch.nn.functional as F

from go2nav.models.mm_spatial_jepa import lidar_sector_azimuths


@dataclass
class SpacetimeFieldConfig:
    z_dim: int = 128
    n_sectors: int = 36
    n_hist: int = 8                    # 8 frames at 0.4 s spacing = -2.8 .. 0.0 s
    d_model: int = 192
    n_heads: int = 6
    n_enc_layers: int = 4
    n_dec_layers: int = 2
    ff_mult: int = 3
    dropout: float = 0.05
    max_dt_s: float = 6.4
    max_clear_m: float = 3.0

    def to_dict(self):
        return asdict(self)


class _ManualMHA(nn.Module):
    """Explicit float32-softmax multi-head attention (immune to ROCm bf16 key_padding_mask NaN)."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.05):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.scale = self.head_dim ** -0.5
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.o_proj = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, q_in: torch.Tensor, kv_in: torch.Tensor,
                kv_pad_mask: torch.Tensor = None, attn_bias: torch.Tensor = None) -> torch.Tensor:
        b, nq, d = q_in.shape
        nk = kv_in.shape[1]
        h, dh = self.n_heads, self.head_dim
        q = self.q_proj(q_in).view(b, nq, h, dh).transpose(1, 2)       # (B, H, Q, Dh)
        k = self.k_proj(kv_in).view(b, nk, h, dh).transpose(1, 2)      # (B, H, K, Dh)
        v = self.v_proj(kv_in).view(b, nk, h, dh).transpose(1, 2)      # (B, H, K, Dh)
        logits = torch.matmul(q.float(), k.float().transpose(-2, -1)) * self.scale  # (B, H, Q, K) fp32
        if attn_bias is not None:
            logits = logits + attn_bias.float()
        if kv_pad_mask is not None:
            logits = logits.masked_fill(kv_pad_mask[:, None, None, :], -1e9)
        w = self.drop(F.softmax(logits, dim=-1)).to(dtype=v.dtype)
        out = torch.matmul(w, v).transpose(1, 2).reshape(b, nq, d)
        return self.o_proj(out)


class _PreLNBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, ff_mult: int = 3, dropout: float = 0.05):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = _ManualMHA(d_model, n_heads, dropout=dropout)
        self.ln2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_model * ff_mult),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * ff_mult, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, key_padding_mask: torch.Tensor = None) -> torch.Tensor:
        h = self.ln1(x)
        x = x + self.attn(h, h, kv_pad_mask=key_padding_mask)
        return x + self.ff(self.ln2(x))


class _CrossBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, ff_mult: int = 3, dropout: float = 0.05):
        super().__init__()
        self.ln_q = nn.LayerNorm(d_model)
        self.ln_kv = nn.LayerNorm(d_model)
        self.attn = _ManualMHA(d_model, n_heads, dropout=dropout)
        self.bias_mlp = nn.Sequential(
            nn.Linear(5, 32),
            nn.GELU(),
            nn.Linear(32, n_heads),
        )
        self.ln_ff = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_model * ff_mult),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * ff_mult, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, q: torch.Tensor, kv: torch.Tensor, pair_geom: torch.Tensor,
                kv_pad_mask: torch.Tensor = None) -> torch.Tensor:
        # pair_geom: (B, Q, K, 5) -> bias: (B, H, Q, K)
        bias = self.bias_mlp(pair_geom).permute(0, 3, 1, 2)
        q = q + self.attn(self.ln_q(q), self.ln_kv(kv), kv_pad_mask=kv_pad_mask, attn_bias=bias)
        return q + self.ff(self.ln_ff(q))


class SpacetimeDynamicField(nn.Module):
    """Metric spacetime dynamic-obstacle belief field over recent frozen H-JEPA LiDAR latents."""

    def __init__(self, cfg: SpacetimeFieldConfig = None):
        super().__init__()
        self.cfg = cfg or SpacetimeFieldConfig()
        c = self.cfg
        d = c.d_model

        az = torch.from_numpy(lidar_sector_azimuths(c.n_sectors)).float()
        self.register_buffer('sector_az', az, persistent=False)

        self.z_proj = nn.Sequential(
            nn.LayerNorm(c.z_dim),
            nn.Linear(c.z_dim, d),
            nn.GELU(),
            nn.Linear(d, d),
        )
        self.ray_geom = nn.Sequential(
            nn.Linear(8, d),
            nn.GELU(),
            nn.Linear(d, d),
        )
        self.enc_layers = nn.ModuleList([
            _PreLNBlock(d, c.n_heads, c.ff_mult, c.dropout) for _ in range(c.n_enc_layers)
        ])
        self.enc_ln = nn.LayerNorm(d)

        self.q_embed = nn.Sequential(
            nn.Linear(24, d),
            nn.GELU(),
            nn.Linear(d, d),
        )
        self.dec_layers = nn.ModuleList([
            _CrossBlock(d, c.n_heads, c.ff_mult, c.dropout) for _ in range(c.n_dec_layers)
        ])
        self.dec_ln = nn.LayerNorm(d)

        self.head = nn.Sequential(
            nn.Linear(d, d),
            nn.GELU(),
            nn.Linear(d, 3),   # [occ_logit, soft_logit, clear_norm]
        )

    def encode_history(self, hist_z: torch.Tensor, hist_xy: torch.Tensor, hist_yaw: torch.Tensor,
                       hist_age_s: torch.Tensor, hist_mask: torch.Tensor = None):
        """Encode `H` recent frozen H-JEPA frames `(B, H, 36, D)` -> contextualized spacetime memory."""
        b, h_len, n_sec, _ = hist_z.shape
        device, dtype = hist_z.device, hist_z.dtype

        ray_w = hist_yaw.unsqueeze(-1) + self.sector_az[None, None, :].to(device=device, dtype=dtype)
        ux = torch.cos(ray_w)                                          # (B, H, S)
        uy = torch.sin(ray_w)                                          # (B, H, S)
        ox_raw = hist_xy[..., 0:1].expand(b, h_len, n_sec)
        oy_raw = hist_xy[..., 1:2].expand(b, h_len, n_sec)
        cy = torch.cos(hist_yaw).unsqueeze(-1).expand(b, h_len, n_sec)
        sy = torch.sin(hist_yaw).unsqueeze(-1).expand(b, h_len, n_sec)
        age = hist_age_s.clamp_min(0.0).unsqueeze(-1).expand(b, h_len, n_sec)
        g_feat = torch.stack((
            ox_raw / 4.0, oy_raw / 4.0, ux, uy, cy, sy, age / 3.0, torch.log1p(age),
        ), dim=-1)

        tok = (self.z_proj(hist_z) + self.ray_geom(g_feat)).reshape(b, h_len * n_sec, -1)
        if hist_mask is not None:
            tok_mask = hist_mask.unsqueeze(-1).expand(b, h_len, n_sec).reshape(b, h_len * n_sec)
            pad_mask = ~tok_mask
        else:
            pad_mask = None

        for blk in self.enc_layers:
            tok = blk(tok, key_padding_mask=pad_mask)
        tok = self.enc_ln(tok)
        # Store compact ray geometry (ox, oy, ux, uy, age) for exact ray-to-query geometric attention bias
        ray_meta = torch.stack((ox_raw, oy_raw, ux, uy, age), dim=-1).reshape(b, h_len * n_sec, 5)
        return tok, pad_mask, ray_meta

    def decode_spacetime(self, mem_state, query_xy: torch.Tensor, query_dt: torch.Tensor) -> dict:
        """Decode spacetime queries `query_xy (B, Q, 2)` and `query_dt (B, Q)` against encoded history."""
        mem_tok, pad_mask, ray_meta = mem_state
        qx = query_xy[..., 0]
        qy = query_xy[..., 1]
        r = torch.sqrt(qx * qx + qy * qy + 1e-6)
        th = torch.atan2(qy, qx)
        dt_n = query_dt / float(self.cfg.max_dt_s)

        feats = [qx / 4.0, qy / 4.0, r / 4.0, torch.cos(th), torch.sin(th), dt_n]
        for freq in (0.5, 1.0, 2.0):
            s = math.pi * freq
            feats.extend([
                torch.sin(s * qx / 2.0), torch.cos(s * qx / 2.0),
                torch.sin(s * qy / 2.0), torch.cos(s * qy / 2.0),
                torch.sin(s * dt_n), torch.cos(s * dt_n),
            ])
        qf = torch.stack(feats, dim=-1).to(dtype=mem_tok.dtype)
        q = self.q_embed(qf)

        # Pure Euclidean ray-to-query geometry (B, Q, K, 5): along-ray proj, perp dist, signed perp, dist, total dt
        dx = qx.unsqueeze(-1) - ray_meta[:, None, :, 0]                # (B, Q, K)
        dy = qy.unsqueeze(-1) - ray_meta[:, None, :, 1]
        ux = ray_meta[:, None, :, 2]
        uy = ray_meta[:, None, :, 3]
        proj = dx * ux + dy * uy                                       # signed projection along ray
        perp = dx * (-uy) + dy * ux                                    # signed perpendicular offset
        dist = torch.sqrt(dx * dx + dy * dy + 1e-6)
        dt_tot = query_dt.unsqueeze(-1) + ray_meta[:, None, :, 4]
        pair_geom = torch.stack((
            proj / 4.0,
            perp.abs() / 4.0,
            perp / 4.0,
            dist / 4.0,
            dt_tot / 9.0,
        ), dim=-1).to(dtype=mem_tok.dtype)

        for blk in self.dec_layers:
            q = blk(q, mem_tok, pair_geom, kv_pad_mask=pad_mask)
        out = self.head(self.dec_ln(q))
        return dict(
            occ_logit=out[..., 0],
            soft_logit=out[..., 1],
            clear_m=torch.sigmoid(out[..., 2]) * float(self.cfg.max_clear_m),
        )

    def forward(self, hist_z: torch.Tensor, hist_xy: torch.Tensor, hist_yaw: torch.Tensor,
                hist_age_s: torch.Tensor, query_xy: torch.Tensor, query_dt: torch.Tensor,
                hist_mask: torch.Tensor = None) -> dict:
        mem = self.encode_history(hist_z, hist_xy, hist_yaw, hist_age_s, hist_mask=hist_mask)
        return self.decode_spacetime(mem, query_xy, query_dt)

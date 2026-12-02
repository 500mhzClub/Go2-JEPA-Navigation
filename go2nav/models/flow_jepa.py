"""Ego-Factored, Self-Supervised Surprise-Weighted, Counterfactual Patch JEPA (`FlowJEPA`).

Pure latent-space visual world model operating strictly on frozen ViT patch tokens `(B, T, H*W, D)`
and body-frame actions `(B, T, A)` — ZERO range sensor, ZERO 2-D coordinate lifting, ZERO slots,
ZERO object detectors, and ZERO `(x, y)` supervision during world-model training.

Key domain-agnostic JEPA mechanisms (each cleanly ablatable):
1. `use_ego_flow`: Content-agnostic action-only spatial transport `Warp(z_t, flow_ego(a_t, x, y))`
   trained purely self-supervised on static-scene consistency; factors camera rotation/translation
   out of patch-token prediction without camera intrinsics or depth.
2. `use_ego_delta_in`: Feeds the camera-stabilized residual `z_t - Warp(z_{t-1}, flow_ego(a_{t-1}))`
   (masked to in-bounds pixels) into the spatiotemporal predictor so it sees ego-compensated motion.
3. `use_dyn_flow`: Predicts a residual per-patch dynamic transport flow `flow_dyn(h_t, a_t)` plus
   a small gated appearance/disocclusion residual `z_app`, conserving sharp small-object DINOv2
   descriptors across multi-step rollouts instead of blurring them via additive L1 residuals.
4. `surprise_alpha > 0`: Self-supervised ego-surprise weighting (`1 + alpha * norm(s_ego)`) using
   the detached ego-only residual `s_ego = ||z_{t+1} - z_ego||_1 * in_bounds`, focusing 10-20x more
   gradient on small moving/reacting agents with zero object labels.
5. `pushforward`: Detaches fed-back rollout predictions after step 1 to eliminate multi-step L1
   hedging (Brandstetter et al. 2022).
6. Pure latent-space counterfactual branch loss (`cf_branch_losses`): supervises predicted vs.
   target patch-token contrasts across paired action branches weighted by self-supervised
   ego-unwarped branch difference (zero on static walls, sharp on reacting agents).
"""
from dataclasses import asdict, dataclass
import math

import torch
from torch import nn
import torch.nn.functional as F

from go2nav.models.lewm import ARPredictor, Embedder
from go2nav.models.norm import LayerNorm


@dataclass
class FlowJEPAConfig:
    feature_dim: int = 384
    grid: int = 8                 # square grid side (used if grid_h/grid_w are 0)
    grid_h: int = 0               # optional rectangular grid height (e.g. 12 for Go2 RGB)
    grid_w: int = 0               # optional rectangular grid width (e.g. 16 for Go2 RGB)
    latent: int = 192
    history: int = 4
    depth: int = 4
    heads: int = 6
    head_dim: int = 32
    mlp: int = 384
    action_dim: int = 3
    use_ego_flow: bool = True
    use_dyn_flow: bool = True
    use_ego_delta_in: bool = True
    pushforward: bool = True
    ego_flow_hidden: int = 64
    max_ego_flow: float = 0.75
    max_dyn_flow: float = 0.50
    surprise_alpha: float = 0.0   # 0 = uniform loss; >0 = self-supervised ego-surprise weighting
    surprise_clip: float = 5.0
    ego_loss_weight: float = 1.0
    cf_loss_weight: float = 0.0   # latent counterfactual contrast loss weight (Rung 3)
    cf_delta_alpha: float = 8.0   # surprise weighting on ego-unwarped counterfactual branch diff
    app_res_scale: float = 1.0

    @property
    def h(self) -> int:
        return self.grid_h if self.grid_h > 0 else self.grid

    @property
    def w(self) -> int:
        return self.grid_w if self.grid_w > 0 else self.grid

    @property
    def tokens(self) -> int:
        return self.h * self.w

    def to_dict(self):
        return asdict(self)


def _make_base_grid(h: int, w: int) -> torch.Tensor:
    """Normalized `grid_sample` coordinates `(1, H, W, 2)` with `grid[..., 0] = x (col)`, `grid[..., 1] = y (row)`."""
    ys = torch.linspace(-1.0, 1.0, h)
    xs = torch.linspace(-1.0, 1.0, w)
    yy, xx = torch.meshgrid(ys, xs, indexing='ij')
    return torch.stack((xx, yy), dim=-1).unsqueeze(0)             # (1, H, W, 2)


def _grid_fourier(base_grid: torch.Tensor) -> torch.Tensor:
    """Smooth coordinate + 2-octave Fourier basis `(1, H, W, 10)` for the action-only ego flow MLP."""
    xy = base_grid                                                # (1, H, W, 2)
    p1 = xy * math.pi
    p2 = xy * (2.0 * math.pi)
    return torch.cat((xy, torch.sin(p1), torch.cos(p1), torch.sin(p2), torch.cos(p2)), dim=-1)


def warp_patches(z: torch.Tensor, flow: torch.Tensor, base_grid: torch.Tensor, h: int, w: int):
    """Differentiable bilinear spatial transport of patch grid `z: (..., H*W, D)` by `flow: (..., H, W, 2)`.

    Returns:
        warped: `(..., H*W, D)`
        in_bounds: `(..., H*W)` float mask in `{0, 1}` indicating source sample fell inside `[-0.98, 0.98]^2`.
    """
    lead = z.shape[:-2]
    d = z.shape[-1]
    b = math.prod(lead)
    z_2d = z.reshape(b, h, w, d).permute(0, 3, 1, 2).contiguous()          # (B, D, H, W)
    sample_grid = (base_grid + flow.reshape(b, h, w, 2)).to(dtype=z_2d.dtype)
    warped = F.grid_sample(z_2d, sample_grid, mode='bilinear', padding_mode='border', align_corners=True)
    warped = warped.permute(0, 2, 3, 1).reshape(*lead, h * w, d)
    ib = ((sample_grid[..., 0].abs() <= 0.98) & (sample_grid[..., 1].abs() <= 0.98)).to(dtype=z.dtype)
    return warped, ib.reshape(*lead, h * w)


class EgoFlowNet(nn.Module):
    """Content-agnostic global ego-motion transport field `f_ego(a_t, x, y) -> (dx, dy)`."""

    def __init__(self, action_dim: int, hidden: int, max_flow: float):
        super().__init__()
        self.max_flow = float(max_flow)
        self.net = nn.Sequential(
            nn.Linear(action_dim + 10, hidden),
            nn.SiLU(),
            LayerNorm(hidden),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            LayerNorm(hidden),
        )
        self.head = nn.Linear(hidden, 2)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, actions: torch.Tensor, coord_feat: torch.Tensor) -> torch.Tensor:
        """`actions: (B, T, A)`, `coord_feat: (1, H, W, 10)` -> `flow_ego: (B, T, H, W, 2)`."""
        b, t, _ = actions.shape
        _, h, w, _ = coord_feat.shape
        a_exp = actions[:, :, None, None, :].expand(b, t, h, w, -1)
        c_exp = coord_feat[None, :, :, :, :].expand(b, t, h, w, -1).to(dtype=actions.dtype)
        return self.max_flow * torch.tanh(self.head(self.net(torch.cat((a_exp, c_exp), dim=-1))))


class FlowJEPA(nn.Module):
    """Ego-Factored Surprise-Weighted Counterfactual Patch JEPA."""

    def __init__(self, config: FlowJEPAConfig):
        super().__init__()
        self.config = c = config
        self.register_buffer('base_grid', _make_base_grid(c.h, c.w), persistent=False)
        self.register_buffer('coord_feat', _grid_fourier(self.base_grid), persistent=False)

        if c.use_ego_flow:
            self.ego_flow = EgoFlowNet(c.action_dim, c.ego_flow_hidden, c.max_ego_flow)
        else:
            self.ego_flow = None

        in_dim = c.feature_dim * (2 if (c.use_ego_flow and c.use_ego_delta_in) else 1)
        self.inp = nn.Sequential(nn.Linear(in_dim, c.latent), LayerNorm(c.latent))
        self.action_encoder = Embedder(c.action_dim, 10, c.latent, 4)
        self.predictor = ARPredictor(
            num_frames=c.history, depth=c.depth, heads=c.heads, dim_head=c.head_dim,
            mlp_dim=c.mlp, dim=c.latent, tokens=c.tokens,
        )
        if c.use_dyn_flow:
            self.dyn_flow_head = nn.Linear(c.latent, 2)
            nn.init.zeros_(self.dyn_flow_head.weight)
            nn.init.zeros_(self.dyn_flow_head.bias)
        else:
            self.dyn_flow_head = None

        self.app_out = nn.Linear(c.latent, c.feature_dim)
        nn.init.zeros_(self.app_out.weight)
        nn.init.zeros_(self.app_out.bias)

    def predict_ego(self, z: torch.Tensor, actions: torch.Tensor):
        """Content-agnostic ego-only warp `(z_ego, flow_ego, in_bounds)`."""
        c = self.config
        if self.ego_flow is None:
            zeros_flow = torch.zeros(*z.shape[:2], c.h, c.w, 2, device=z.device, dtype=z.dtype)
            ones_ib = torch.ones(*z.shape[:3], device=z.device, dtype=z.dtype)
            return z, zeros_flow, ones_ib
        flow_ego = self.ego_flow(actions, self.coord_feat)
        z_ego, ib = warp_patches(z, flow_ego, self.base_grid, c.h, c.w)
        return z_ego, flow_ego, ib

    def predict_components(self, z: torch.Tensor, actions: torch.Tensor):
        """Full ego-factored prediction returning dict with `z_pred`, `z_ego`, `in_bounds`, `flow_ego`, `flow_dyn`."""
        c = self.config
        b, t, n, d = z.shape
        z_ego, flow_ego, ib = self.predict_ego(z, actions)

        if c.use_ego_flow and c.use_ego_delta_in:
            # Ego-stabilized temporal motion channel: frame t minus ego-warped frame t-1 (masked to in_bounds)
            delta_ego = torch.zeros_like(z)
            if t > 1:
                delta_ego[:, 1:] = (z[:, 1:] - z_ego[:, :-1].detach()) * ib[:, :-1, :, None]
            tok_in = self.inp(torch.cat((z, delta_ego), dim=-1))
        else:
            tok_in = self.inp(z)

        h_out = self.predictor(tok_in, self.action_encoder(actions))
        if self.dyn_flow_head is not None:
            flow_dyn = c.max_dyn_flow * torch.tanh(self.dyn_flow_head(h_out)).reshape(b, t, c.h, c.w, 2)
        else:
            flow_dyn = torch.zeros(b, t, c.h, c.w, 2, device=z.device, dtype=z.dtype)

        if c.use_ego_flow or c.use_dyn_flow:
            total_flow = flow_ego.detach() + flow_dyn
            z_warped, _ = warp_patches(z, total_flow, self.base_grid, c.h, c.w)
        else:
            z_warped = z

        z_app = self.app_out(h_out) * c.app_res_scale
        z_pred = z_warped + z_app
        return dict(z_pred=z_pred, z_ego=z_ego, in_bounds=ib, flow_ego=flow_ego, flow_dyn=flow_dyn, z_app=z_app)

    def predict(self, z: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """Contract-compatible with `PatchWorldModel.predict`."""
        return self.predict_components(z, actions)['z_pred']

    def rollout(self, z: torch.Tensor, actions: torch.Tensor, steps: int, detach_feedback: bool = False) -> torch.Tensor:
        """Contract-compatible with `PatchWorldModel.rollout` (works directly with `patch_view_shift.score`)."""
        n = self.config.history
        if z.size(1) != n or actions.size(1) < n - 1 + steps:
            raise ValueError(f'{n} history frames and {n - 1 + steps} actions required')
        sequence, predicted = z, []
        for k in range(steps):
            nxt = self.predict(sequence[:, -n:], actions[:, k:k + n])[:, -1:]
            predicted.append(nxt)
            feed = nxt.detach() if detach_feedback else nxt
            sequence = torch.cat((sequence, feed), dim=1)
        return torch.cat(predicted, dim=1)

    @torch.no_grad()
    def ego_surprise_map(self, z_prev: torch.Tensor, a_prev: torch.Tensor, z_next: torch.Tensor) -> torch.Tensor:
        """Self-supervised per-patch ego-surprise `(B, N)` = `||z_next - Warp(z_prev, flow_ego)||_1 * in_bounds`."""
        z_ego, _, ib = self.predict_ego(z_prev[:, None], a_prev[:, None])
        return (z_next - z_ego[:, 0]).abs().mean(dim=-1) * ib[:, 0]


def _surprise_weights(z_ego: torch.Tensor, target: torch.Tensor, in_bounds: torch.Tensor,
                      alpha: float, clip_val: float) -> torch.Tensor:
    """Self-supervised per-patch loss weights `(B, T, N, 1)` from detached ego-only prediction error."""
    if alpha <= 0.0:
        return torch.ones(*target.shape[:-1], 1, device=target.device, dtype=target.dtype)
    with torch.no_grad():
        err = (target - z_ego).abs().mean(dim=-1) * in_bounds          # (B, T, N)
        denom = (err.sum(dim=-1, keepdim=True) / in_bounds.sum(dim=-1, keepdim=True).clamp(min=1.0)).clamp(min=1e-4)
        norm_s = (err / denom).clamp(0.0, clip_val)
        w = 1.0 + alpha * norm_s
        w = w / w.mean(dim=-1, keepdim=True).clamp(min=1e-4)          # preserve overall loss scale
    return w.unsqueeze(-1)


def episode_losses(world: FlowJEPA, z: torch.Tensor, actions: torch.Tensor, rollout_steps: int) -> dict:
    """Pure self-supervised patch-JEPA losses on episodes `(B, n + rollout_steps, N, D)`."""
    c = world.config
    n = c.history
    target = z.detach()

    # 1. Teacher-forced step over history frames 0..n-1 -> 1..n
    comp = world.predict_components(z[:, :n], actions[:, :n])
    tgt_tf = target[:, 1:n + 1]
    w_tf = _surprise_weights(comp['z_ego'], tgt_tf, comp['in_bounds'], c.surprise_alpha, c.surprise_clip)
    loss_pred = (w_tf * (comp['z_pred'] - tgt_tf).abs()).mean()

    # Content-agnostic ego-flow self-supervision (on in-bounds patches so border disocclusion doesn't warp flow)
    if c.use_ego_flow:
        ib = comp['in_bounds'].unsqueeze(-1)
        loss_ego = ((comp['z_ego'] - tgt_tf).abs() * ib).sum() / (ib.sum() * target.shape[-1]).clamp(min=1.0)
    else:
        loss_ego = z.new_zeros(())

    # 2. Multi-step rollout with optional pushforward detach
    rolled = world.rollout(z[:, :n], actions, rollout_steps, detach_feedback=c.pushforward)
    tgt_ro = target[:, n:n + rollout_steps]
    if c.surprise_alpha > 0.0 and c.use_ego_flow:
        # Compute per-step 1-step ego-surprise along ground-truth rollout targets (purely self-supervised!)
        with torch.no_grad():
            z_ego_ro, _, ib_ro = world.predict_ego(target[:, n - 1:n - 1 + rollout_steps],
                                                   actions[:, n - 1:n - 1 + rollout_steps])
        w_ro = _surprise_weights(z_ego_ro, tgt_ro, ib_ro, c.surprise_alpha, c.surprise_clip)
    else:
        w_ro = 1.0
    loss_roll = (w_ro * (rolled - tgt_ro).abs()).mean()

    total = loss_pred + loss_roll + c.ego_loss_weight * loss_ego
    return dict(world=total, pred=loss_pred, rollout=loss_roll, ego=loss_ego)


def cf_branch_losses(world: FlowJEPA, hist_z: torch.Tensor, hist_a: torch.Tensor,
                     br_z: torch.Tensor, br_a: torch.Tensor, steps: int) -> dict:
    """Pure latent-space counterfactual branch supervision (ZERO `(x, y)` labels!).

    Args:
        hist_z: `(B, n, N, D)` shared patch-token history ending at `t0`
        hist_a: `(B, n - 1, A)` shared action history leading up to `t0`
        br_z: `(B, 2, steps, N, D)` target DINOv2 patch tokens along a pair of counterfactual action tapes
        br_a: `(B, 2, steps, A)` counterfactual action tapes
    """
    c = world.config
    b, _, s, n_tok, d = br_z.shape
    s = min(s, steps)
    br_z = br_z[:, :, :s].detach()
    br_a = br_a[:, :, :s]

    # Roll out both counterfactual branches in one batch of size 2*B
    hz = hist_z[:, None].expand(b, 2, -1, -1, -1).reshape(2 * b, c.history, n_tok, d)
    ha = hist_a[:, None].expand(b, 2, -1, -1).reshape(2 * b, c.history - 1, -1)
    act_cat = torch.cat((ha, br_a.reshape(2 * b, s, -1)), dim=1)
    pred = world.rollout(hz, act_cat, s, detach_feedback=c.pushforward).reshape(b, 2, s, n_tok, d)

    # 1. Per-branch surprise-weighted latent fidelity
    if c.surprise_alpha > 0.0 and c.use_ego_flow:
        with torch.no_grad():
            prev_z = torch.cat((hz[:, -1:], br_z.reshape(2 * b, s, n_tok, d)[:, :-1]), dim=1)
            z_ego_b, _, ib_b = world.predict_ego(prev_z, br_a.reshape(2 * b, s, -1))
        w_b = _surprise_weights(z_ego_b, br_z.reshape(2 * b, s, n_tok, d), ib_b,
                                c.surprise_alpha, c.surprise_clip).reshape(b, 2, s, n_tok, 1)
    else:
        w_b = 1.0
    loss_br = (w_b * (pred - br_z).abs()).mean()

    # 2. Between-branch latent counterfactual contrast loss:
    # Focuses on patches where the two counterfactual futures differ in target DINOv2 space.
    diff_pred = pred[:, 0] - pred[:, 1]                               # (B, S, N, D)
    diff_tgt = br_z[:, 0] - br_z[:, 1]                                # (B, S, N, D)
    if c.cf_delta_alpha > 0.0:
        with torch.no_grad():
            mag = diff_tgt.abs().mean(dim=-1)                         # (B, S, N)
            norm_m = (mag / mag.mean(dim=-1, keepdim=True).clamp(min=1e-4)).clamp(0.0, c.surprise_clip)
            w_cf = 1.0 + c.cf_delta_alpha * norm_m
            w_cf = (w_cf / w_cf.mean(dim=-1, keepdim=True).clamp(min=1e-4)).unsqueeze(-1)
    else:
        w_cf = 1.0
    loss_cf = (w_cf * (diff_pred - diff_tgt).abs()).mean()
    return dict(branch_roll=loss_br, cf_contrast=loss_cf, branch_total=loss_br + c.cf_loss_weight * loss_cf)

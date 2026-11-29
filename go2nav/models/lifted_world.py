"""P116 (Option A, docs/dynamic/PLAN.md): lifted ego-stabilised ground-frame object world model.

Factorises known camera geometry and robot odometry from learned object dynamics:
- Observations `(column, log(mass + 1))` are lifted into the **moment-local ground frame** (origin at the robot's
  current pose `(0, 0)`, facing `+x`) using known focal length and local odometry—zero global GPS, directly matching
  onboard RGB-D + visual odometry on the Go2.
- **Passive dynamics** (`OwnHistoryPredictor`, action-blind): attends over each slot's own lifted history and
  same-frame slots, predicting residual passive position steps and (optionally) slot vector updates. Because it receives
  no robot action or future robot pose, it cannot hallucinate spurious action responses at a distance.
- **Interaction head** (`interaction`): predicts each slot's reaction to where the robot is and moves (`robot_pos`,
  `robot_next`), conditioned on relative geometry, own recent steps, and the slot's transformer latent (12-frame
  history), with a smooth shifted-force cutoff that vanishes identically beyond `cutoff_far` (24 px).
- Supports `use_vectors=False` as a clean ablation testing whether the 128-D slot vectors carry dynamics information
  beyond lifted `(x, y)` trajectories.
"""
from dataclasses import asdict, dataclass

import torch
from torch import nn

from go2nav.models.slot_world import OwnHistoryPredictor


@dataclass(frozen=True)
class LiftedWorldConfig:
    slot_dim: int = 128
    use_vectors: bool = True
    slots: int = 6
    history: int = 12
    latent: int = 128
    depth: int = 4
    heads: int = 4
    head_dim: int = 16
    mlp: int = 256
    scale_px: float = 64.
    step_px: float = 3.
    reach_px: float = 16.
    cutoff_near: float = 13.
    cutoff_far: float = 18.
    interaction_hidden: int = 128
    rollout_detach: bool = True
    passive_weight: float = .25                                     # anchors dp_own to passive motion so dp_own & dp_react cannot co-adapt
    interaction_geom_only: bool = False                             # P118: appearance-invariant geometry-only latent for interaction head
    geom_latent: int = 64
    geom_depth: int = 2
    geom_mlp: int = 128

    def to_dict(self):
        return asdict(self)


def to_local(points, origin, heading):
    """World/odometry points (..., 2) to the moment-local ground frame at `origin` (..., 2) facing `heading` (...)."""
    d = points-origin
    c, s = torch.cos(heading), torch.sin(heading)
    return torch.stack((c*d[..., 0]+s*d[..., 1], -s*d[..., 0]+c*d[..., 1]), -1)


def from_local(local, origin, heading):
    """Inverse of `to_local`: moment-local points (..., 2) back to world/odometry coordinates."""
    c, s = torch.cos(heading), torch.sin(heading)
    return origin+torch.stack((c*local[..., 0]-s*local[..., 1], s*local[..., 0]+c*local[..., 1]), -1)


def recent_steps(positions, valid=None):
    """Each frame's last two position steps (B, T, K, 4) and validity flags (B, T, K, 2).
    When `valid` (B, T, K) is given, steps spanning an invalid observation are zeroed and marked unavailable."""
    d1 = torch.zeros_like(positions)
    d1[:, 1:] = positions[:, 1:]-positions[:, :-1]
    d2 = torch.zeros_like(positions)
    d2[:, 2:] = positions[:, 1:-1]-positions[:, :-2]
    has = torch.zeros(positions.shape[:-1]+(2,), device=positions.device, dtype=positions.dtype)
    has[:, 1:, :, 0], has[:, 2:, :, 1] = 1., 1.
    if valid is not None:
        v = valid.to(dtype=positions.dtype)
        v1 = torch.zeros_like(v)
        v1[:, 1:] = v[:, 1:]*v[:, :-1]
        v2 = torch.zeros_like(v)
        v2[:, 2:] = v[:, 1:-1]*v[:, :-2]
        d1, d2 = d1*v1[..., None], d2*v2[..., None]
        has = torch.stack((has[..., 0]*v1, has[..., 1]*v2), -1)
    return torch.cat((d1, d2), -1), has


class LiftedWorldModel(nn.Module):
    def __init__(self, config=LiftedWorldConfig()):
        super().__init__()
        self.config = c = config
        in_dim = (c.slot_dim if c.use_vectors else 0)+2+4+2
        out_dim = (c.slot_dim if c.use_vectors else 0)+2
        self.state_in = nn.Linear(in_dim, c.latent)
        self.predictor = OwnHistoryPredictor(
            num_frames=c.history, depth=c.depth, heads=c.heads, dim_head=c.head_dim, mlp_dim=c.mlp, dim=c.latent,
            tokens=c.slots)
        nn.init.zeros_(self.predictor.space_embedding)
        self.predictor.space_embedding.requires_grad_(False)
        self.state_out = nn.Linear(c.latent, out_dim)
        nn.init.zeros_(self.state_out.weight)                       # residual: holds still at birth
        nn.init.zeros_(self.state_out.bias)

        # Optional appearance-invariant geometry-only temporal encoder for interaction head (P118)
        self.use_geom_branch = bool(c.interaction_geom_only and c.use_vectors)
        if self.use_geom_branch:
            self.geom_in = nn.Linear(8, c.geom_latent)
            self.geom_predictor = OwnHistoryPredictor(
                num_frames=c.history, depth=c.geom_depth, heads=c.heads, dim_head=c.head_dim, mlp_dim=c.geom_mlp,
                dim=c.geom_latent, tokens=c.slots)
            nn.init.zeros_(self.geom_predictor.space_embedding)
            self.geom_predictor.space_embedding.requires_grad_(False)
            inter_latent = c.geom_latent
        else:
            inter_latent = c.latent

        # Interaction head: rel_now(2) + rel_next(2) + dist_next(1) + robot_step(2) + own_steps(4) + has(2) + latent
        inter_in = 13+inter_latent
        h = c.interaction_hidden
        self.interaction = nn.Sequential(nn.Linear(inter_in, h), nn.GELU(), nn.Linear(h, h), nn.GELU(), nn.Linear(h, 2))
        nn.init.zeros_(self.interaction[-1].weight)                 # zero reaction at birth
        nn.init.zeros_(self.interaction[-1].bias)
        self.interaction_mode = 'normal'                            # 'normal', 'off', or 'mean' (P89c ablation)
        self.response_group = 1

    def _interaction_step(self, positions, steps, has, latent, robot_pos, robot_next):
        """Per-slot reaction step (B, T, K, 2) px; identically 0 beyond `cutoff_far` from `robot_next`."""
        c = self.config
        rel_now = (positions-robot_pos[:, :, None])/c.reach_px
        raw_next = positions-robot_next[:, :, None]
        dist = raw_next.norm(dim=-1, keepdim=True)
        rel_next = raw_next/c.reach_px
        r_step = ((robot_next-robot_pos)/c.step_px)[:, :, None].expand_as(rel_now)
        own = steps/c.step_px
        w = ((c.cutoff_far-dist)/(c.cutoff_far-c.cutoff_near)).clamp(0., 1.)
        far_dist = torch.full_like(dist, c.cutoff_far/c.reach_px)
        near_feat = torch.cat((rel_now*w, rel_next*w, (dist*w+c.cutoff_far*(1-w))/c.reach_px, r_step*w, own, has, latent), -1)
        far_feat = torch.cat((torch.zeros_like(rel_now), torch.zeros_like(rel_next), far_dist, torch.zeros_like(r_step),
                              own, has, latent), -1)
        react = (self.interaction(near_feat)-self.interaction(far_feat))*(dist < c.cutoff_far).float()
        if self.interaction_mode == 'off':
            return react*0.
        if self.interaction_mode == 'mean':
            g = self.response_group
            assert react.shape[0] % g == 0, (react.shape, g)
            react = react.unflatten(0, (-1, g)).mean(1, keepdim=True).expand(-1, g, *react.shape[1:]).flatten(0, 1)
        return react

    def predict(self, vectors, positions, robot_pos, robot_next, return_own=False, valid=None):
        """One-step teacher-forced predictions at every frame of a window (B, T, K, ...).
        `positions`, `robot_pos`, `robot_next` are in moment-local units (px or metres)."""
        c = self.config
        if valid is not None:
            v_f = valid.to(dtype=positions.dtype)[..., None]
            positions = positions*v_f
        steps, has = recent_steps(positions, valid=valid)
        geom_feat = torch.cat((positions/c.scale_px, steps/c.step_px, has), -1)
        parts = ([vectors] if c.use_vectors else [])+[geom_feat]
        tokens = self.state_in(torch.cat(parts, -1))
        zero_cond = torch.zeros(tokens.shape[0], tokens.shape[1], c.latent, device=tokens.device, dtype=tokens.dtype)
        latent = self.predictor(tokens, zero_cond)
        out = self.state_out(latent)
        dp_own = out[..., -2:]
        if self.use_geom_branch:
            gtok = self.geom_in(geom_feat)
            gzero = torch.zeros(gtok.shape[0], gtok.shape[1], c.geom_latent, device=gtok.device, dtype=gtok.dtype)
            inter_lat = self.geom_predictor(gtok, gzero)
        else:
            inter_lat = latent
        dp_react = self._interaction_step(positions, steps, has, inter_lat, robot_pos, robot_next)
        if valid is not None:
            dp_own, dp_react = dp_own*v_f, dp_react*v_f
        own_pos = positions+dp_own
        next_pos = own_pos+dp_react
        if c.use_vectors:
            next_vec = vectors+out[..., :-2]
        else:
            next_vec = vectors
        if return_own:
            return next_vec, next_pos, own_pos
        return next_vec, next_pos

    def rollout(self, hist_vectors, hist_positions, robot_poses, steps, detach=False, hist_valid=None):
        """Autoregressive rollout for `steps` frames from history (B, N, K, ...) and local robot trajectory
        `robot_poses` (B, N + steps, 2)."""
        n = self.config.history
        assert hist_positions.shape[1] == n and robot_poses.shape[1] >= n+steps
        seq_v, seq_p = hist_vectors, hist_positions
        seq_val = hist_valid
        last_val = hist_valid[:, -1:] if hist_valid is not None else None
        out_v, out_p = [], []
        for k in range(steps):
            val_win = seq_val[:, -n:] if seq_val is not None else None
            nv, np_ = self.predict(seq_v[:, -n:], seq_p[:, -n:], robot_poses[:, k:k+n], robot_poses[:, k+1:k+n+1],
                                   valid=val_win)
            nv, np_ = nv[:, -1:], np_[:, -1:]
            out_v.append(nv), out_p.append(np_)
            seq_v = torch.cat((seq_v, nv.detach() if detach else nv), 1)
            seq_p = torch.cat((seq_p, np_.detach() if detach else np_), 1)
            if seq_val is not None:
                seq_val = torch.cat((seq_val, last_val), 1)
        return torch.cat(out_v, 1), torch.cat(out_p, 1)


def lifted_world_losses(model, vectors, positions, weights, robot_poses, rollout_steps, valid=None):
    """Episode L1 loss in the moment-local ground frame: teacher-forced (`pred`) + pushforward-detached (`rollout`),
    position scaled by 1-step motion spread (`step_scale`), weighted by `weights` (objectness * valid)."""
    n = model.config.history
    tv, tp, w = vectors.detach(), positions.detach(), weights.detach()
    moved = tp[:, 1:]-tp[:, :-1]
    keep = (w[:, 1:] > 0) & (w[:, :-1] > 0)
    if valid is not None:
        keep = keep & (valid[:, 1:] > 0) & (valid[:, :-1] > 0)
    spread_p = moved[keep].var()+1e-8 if keep.any() else tp.var()+1e-8
    spread_v = tv.var()+1e-8 if model.config.use_vectors else None

    def error(pv, pp, bv, bp, m):
        e = (pp-bp).abs().mean(-1)/spread_p.sqrt()
        if model.config.use_vectors:
            e = e+(pv-bv).abs().mean(-1)/spread_v.sqrt()
        return (e*m).sum()/(m.sum()+1e-8)

    val_hist = valid[:, :n] if valid is not None else None
    pred_v, pred_p, own_p = model.predict(vectors[:, :n], positions[:, :n], robot_poses[:, :n], robot_poses[:, 1:n+1],
                                          return_own=True, valid=val_hist)
    w_tf = w[:, 1:n+1]*(val_hist > 0).to(w.dtype) if val_hist is not None else w[:, 1:n+1]
    terms = dict(pred=error(pred_v, pred_p, tv[:, 1:n+1], tp[:, 1:n+1], w_tf))
    if model.config.passive_weight:                                 # keep dp_own anchored to passive motion alone
        own_err = (own_p-tp[:, 1:n+1]).abs().mean(-1)/spread_p.sqrt()
        terms['passive'] = (own_err*w_tf).sum()/(w_tf.sum()+1e-8)
    if rollout_steps:
        rv, rp = model.rollout(vectors[:, :n], positions[:, :n], robot_poses, rollout_steps,
                               detach=model.config.rollout_detach, hist_valid=val_hist)
        w_ro = w[:, n:n+rollout_steps]*(val_hist[:, -1:] > 0).to(w.dtype) if val_hist is not None else w[:, n:n+rollout_steps]
        terms['rollout'] = error(rv, rp, tv[:, n:n+rollout_steps], tp[:, n:n+rollout_steps], w_ro)
    else:
        terms['rollout'] = terms['pred']*0.
    terms['world'] = terms['pred']+terms['rollout']+(model.config.passive_weight*terms['passive']
                                                     if model.config.passive_weight else 0.)
    return terms


def lifted_branch_losses(model, hist_v, hist_p, branch_v, branch_p, branch_w, robot_poses, rollout_steps,
                         hist_valid=None, use_branch_vectors=True):
    """Sim-time counterfactual paired loss over all T tapes at once about their mean (P95 style) in the moment-local
    ground frame.
    `hist_v` (B, N, K, D), `hist_p` (B, N, K, 2), `branch_v` (B, T, S, K, D) or None, `branch_p` (B, T, S, K, 2),
    `branch_w` (B, T, S, K), `robot_poses` (B, T, N + S, 2)."""
    b, t = branch_p.shape[:2]
    hv = hist_v.repeat_interleave(t, 0)
    hp = hist_p.repeat_interleave(t, 0)
    hval = hist_valid.repeat_interleave(t, 0) if hist_valid is not None else None
    rp_all = robot_poses[:, :, :model.config.history+rollout_steps].flatten(0, 1)
    rv, rp = model.rollout(hv, hp, rp_all, rollout_steps, detach=model.config.rollout_detach, hist_valid=hval)
    rv, rp = rv.unflatten(0, (b, t)), rp.unflatten(0, (b, t))
    bp = branch_p[:, :, :rollout_steps].detach()
    qp, rp_obs = rp-rp.mean(1, keepdim=True), bp-bp.mean(1, keepdim=True)
    w = branch_w[:, :, :rollout_steps].min(1).values.detach()[:, None].expand(-1, t, -1, -1)
    keep = w > 0
    if not keep.any():
        return qp.sum()*0.
    sp = rp_obs[keep].var()+1e-8
    err = (qp-rp_obs).abs().mean(-1)/sp.sqrt()
    if model.config.use_vectors and use_branch_vectors and branch_v is not None:
        bv = branch_v[:, :, :rollout_steps].detach()
        qv, rv_obs = rv-rv.mean(1, keepdim=True), bv-bv.mean(1, keepdim=True)
        sv = rv_obs[keep].var()+1e-8
        err = err+(qv-rv_obs).abs().mean(-1)/sv.sqrt()
    return (err*w).sum()/(w.sum()+1e-8)

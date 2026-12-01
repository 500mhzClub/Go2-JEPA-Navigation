"""IB-JEPA: Interaction-Belief Joint Embedding Predictive Architecture for interactive navigation.

True object-centric JEPA building directly on the empirical lessons of Paper 1:
1. **Context Encoder + EMA Target Encoder + SIGReg:** encodes each carried slot's observation
   (optional 128-D visual vector + ego-stabilised local geometry) into a D-dim JEPA latent `z`,
   with an exponential-moving-average (EMA) target encoder providing stop-grad latent targets
   and SIGReg preventing dimensional collapse.
2. **Robot-Aware Interaction-Belief Encoder (`use_belief=True`):** attends over the joint past
   `(slot_pos, slot_vel, past_robot_pos, past_rel_vec, past_dist, past_robot_vel, closing_speed)`
   in an appearance-invariant geometry branch (selective visual conditioning) to infer a compact
   per-slot latent belief token `b_{k, t}` capturing hidden agent responsiveness — trained with
   ZERO behaviour labels.
3. **Consistent-Intent Multi-Modal Counterfactual Predictor (`num_modes=M`):** predicts both
   action-blind passive latent dynamics and `M` belief-conditioned counterfactual interaction
   modes `(dz_react_m, dp_react_m, log_sigma_m)` with belief-conditioned mode weights
   `pi_m(b_{k, t})`, enabling trajectory-level Mixture-of-Laplacians NLL training and
   risk-aware / online-Bayesian-belief planning without conditional-average unsafe optimism.
"""
from copy import deepcopy
from dataclasses import asdict, dataclass
import math

import torch
from torch import nn
import torch.nn.functional as F

from go2nav.models.lewm import SIGReg
from go2nav.models.lifted_world import from_local, recent_steps, to_local
from go2nav.models.norm import LayerNorm
from go2nav.models.slot_world import OwnHistoryPredictor


@dataclass(frozen=True)
class IBJEPAConfig:
    slot_dim: int = 128
    use_vectors: bool = True
    slots: int = 6
    history: int = 8
    latent: int = 128
    depth: int = 4
    heads: int = 4
    head_dim: int = 16
    mlp: int = 256
    # Metric normalisation (Go2 metres)
    scale_px: float = 4.0
    step_px: float = 0.15
    reach_px: float = 1.2
    cutoff_near: float = 1.6
    cutoff_far: float = 2.2
    # Architecture switches for clean Paper 2 ablations
    use_jepa_ema: bool = True               # True EMA target-encoder JEPA loss + SIGReg
    ema_decay: float = 0.996
    sigreg_weight: float = 0.01
    jepa_weight: float = 0.50
    use_belief: bool = True                 # Robot-aware past interaction-history belief encoder
    interaction_geom_only: bool = True      # Selective visual conditioning (Paper 1 lesson)
    geom_latent: int = 64
    geom_depth: int = 2
    geom_mlp: int = 128
    belief_dim: int = 32
    interaction_hidden: int = 128
    # Multi-modal intent & calibrated uncertainty
    num_modes: int = 3                      # M=1 deterministic point; M>1 consistent-intent mixture
    null_mode: bool = False                 # Mode 0 = exogenous zero-reaction anchor (dp_react_0 == 0, dz_react_0 == 0)
    min_sigma_m: float = 0.025
    max_sigma_m: float = 0.50
    nll_weight: float = 0.35
    branch_mix_weight: float = 0.50         # weight on joint 4-tape multi-modal NLL vs expected contrast
    mode_entropy_weight: float = 0.02       # prevents dead modes while keeping per-sample sharpness
    # Dynamics stability
    rollout_detach: bool = True
    passive_weight: float = 0.25
    # Load-bearing latent-space rollout (true JEPA autoregressive stepping in z-space) & belief-history ablation
    latent_rollout: bool = False
    belief_last_only: bool = False

    def to_dict(self):
        return asdict(self)


def robot_history_features(positions, robot_pos, steps, has, c: IBJEPAConfig, valid=None):
    """Build appearance-invariant joint robot-walker interaction features `(B, T, K, 15)` over history.

    Captures:
    - slot pos/scale (2), own steps/step (4), has (2)
    - past relative vector (pos_k - robot_pos_t)/reach (2), past dist/reach (1)
    - past robot velocity step/step (2)
    - closing speed along unit relative vector (1): positive when walker & robot separate, negative when closing
    - smooth past-interaction proximity gate in [0, 1] (1): flags whether walker interacted with robot at frame t
    """
    rp_exp = robot_pos[:, :, None, :]                                   # (B, T, 1, 2)
    rel = positions - rp_exp                                            # (B, T, K, 2)
    dist = (rel.square().sum(dim=-1, keepdim=True) + 1e-6).sqrt()       # smooth norm (zero-safe grad)
    unit_rel = rel / dist
    r_vel = torch.zeros_like(robot_pos)
    r_vel[:, 1:] = robot_pos[:, 1:] - robot_pos[:, :-1]
    r_vel_exp = r_vel[:, :, None, :].expand_as(rel)                     # (B, T, K, 2)
    w_vel = steps[..., :2]                                              # (B, T, K, 2)
    closing = ((w_vel - r_vel_exp) * unit_rel).sum(dim=-1, keepdim=True) / c.step_px
    prox = ((c.cutoff_far - dist) / (c.cutoff_far - c.cutoff_near)).clamp(0.0, 1.0)
    feat = torch.cat((
        positions / c.scale_px,
        steps / c.step_px,
        has,
        (rel / c.reach_px).clamp(-4.0, 4.0),
        (dist / c.reach_px).clamp(0.0, 4.0),
        (r_vel_exp / c.step_px).clamp(-4.0, 4.0),
        closing.clamp(-4.0, 4.0),
        prox,
    ), dim=-1)
    if c.belief_last_only and feat.shape[1] > 1:
        # Confound ablation: mask out past robot-interaction channels so only current-step state is visible
        feat = feat.clone()
        feat[:, :-1, :, 8:] = 0.0
    if valid is not None:
        feat = feat * valid.to(dtype=feat.dtype)[..., None]
    return feat


class SlotContextEncoder(nn.Module):
    """Online / EMA target encoder mapping per-slot observations into D-dim JEPA latent space.
    Ends with a linear projection (no final LayerNorm) so SIGReg can shape the distribution to N(0, I)."""

    def __init__(self, in_dim: int, latent: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, latent),
            LayerNorm(latent),
            nn.GELU(),
            nn.Linear(latent, latent),
        )

    def forward(self, x):
        return self.net(x)


class IBJEPA(nn.Module):
    def __init__(self, config: IBJEPAConfig = IBJEPAConfig()):
        super().__init__()
        self.config = c = config
        obs_dim = (c.slot_dim if c.use_vectors else 0) + 8              # [vec] + pos(2) + steps(4) + has(2)

        # 1. JEPA Context Encoder & EMA Target Encoder
        self.context_encoder = SlotContextEncoder(obs_dim, c.latent)
        self.target_encoder = deepcopy(self.context_encoder)
        for p in self.target_encoder.parameters():
            p.requires_grad_(False)
        self.sigreg = SIGReg() if c.use_jepa_ema else None

        # 2. Action-Blind Passive Latent Predictor
        self.passive_predictor = OwnHistoryPredictor(
            num_frames=c.history, depth=c.depth, heads=c.heads,
            dim_head=c.head_dim, mlp_dim=c.mlp, dim=c.latent, tokens=c.slots,
        )
        nn.init.zeros_(self.passive_predictor.space_embedding)
        self.passive_predictor.space_embedding.requires_grad_(False)
        self.passive_latent_head = nn.Linear(c.latent, c.latent)
        nn.init.zeros_(self.passive_latent_head.weight)
        nn.init.zeros_(self.passive_latent_head.bias)

        # Lightweight readout from predicted JEPA latent -> passive metric delta (+ optional vector delta)
        readout_dim = 2 + (c.slot_dim if c.use_vectors else 0)
        self.passive_readout = nn.Linear(c.latent, readout_dim)
        nn.init.zeros_(self.passive_readout.weight)
        nn.init.zeros_(self.passive_readout.bias)

        # 3. Appearance-Invariant Geometry & Robot-Aware Interaction-Belief Encoder
        geom_in_dim = 15 if c.use_belief else 8
        self.geom_in = nn.Linear(geom_in_dim, c.geom_latent)
        self.geom_predictor = OwnHistoryPredictor(
            num_frames=c.history, depth=c.geom_depth, heads=c.heads,
            dim_head=c.head_dim, mlp_dim=c.geom_mlp, dim=c.geom_latent, tokens=c.slots,
        )
        nn.init.zeros_(self.geom_predictor.space_embedding)
        self.geom_predictor.space_embedding.requires_grad_(False)
        if c.use_belief:
            self.belief_proj = nn.Sequential(
                nn.Linear(c.geom_latent, c.belief_dim),
                LayerNorm(c.belief_dim),
                nn.GELU(),
                nn.Linear(c.belief_dim, c.belief_dim),
                LayerNorm(c.belief_dim),
            )
            inter_ctx_dim = c.geom_latent + c.belief_dim
        else:
            self.belief_proj = None
            inter_ctx_dim = c.geom_latent if c.interaction_geom_only else c.latent

        # 4. Multi-Modal Belief-Conditioned Interaction Head (M modes)
        m = max(1, int(c.num_modes))
        self.num_modes = m
        self.mode_logits = nn.Linear(c.belief_dim if c.use_belief else inter_ctx_dim, m) if m > 1 else None
        if self.mode_logits is not None:
            nn.init.normal_(self.mode_logits.weight, std=0.02)
            nn.init.zeros_(self.mode_logits.bias)

        # Interaction input: rel_now(2) + rel_next(2) + dist_next(1) + r_step(2) + own_steps(4) + has(2) + ctx
        inter_in = 13 + inter_ctx_dim
        h = c.interaction_hidden
        self.inter_trunk = nn.Sequential(
            nn.Linear(inter_in, h), nn.GELU(),
            nn.Linear(h, h), nn.GELU(),
        )
        # Per-mode metric reaction delta (M * 2), JEPA latent reaction delta (M * latent), and log-scale (M)
        # Small Gaussian init breaks M-mode permutation symmetry while starting near zero reaction!
        self.inter_pos_head = nn.Linear(h, m * 2)
        nn.init.normal_(self.inter_pos_head.weight, std=1e-3 if m > 1 else 0.0)
        nn.init.zeros_(self.inter_pos_head.bias)
        self.inter_lat_head = nn.Linear(h, m * c.latent)
        nn.init.normal_(self.inter_lat_head.weight, std=1e-3 if m > 1 else 0.0)
        nn.init.zeros_(self.inter_lat_head.bias)
        # Per-mode uncertainty head (takes passive latent + interaction trunk) -> scale sigma_m in [min_sigma, max_sigma]
        self.scale_head = nn.Sequential(
            nn.Linear(c.latent + h, 64), nn.GELU(),
            nn.Linear(64, m),
        )
        nn.init.normal_(self.scale_head[-1].weight, std=1e-2)
        if m > 1:
            self.scale_head[-1].bias.data.copy_(torch.linspace(-1.8, -1.2, m))
        else:
            nn.init.constant_(self.scale_head[-1].bias, -1.5)

        self.interaction_mode = 'normal'                                 # 'normal', 'off', 'mean'
        self.response_group = 1

    @torch.no_grad()
    def update_ema(self):
        if not self.config.use_jepa_ema:
            return
        d = self.config.ema_decay
        for p_o, p_t in zip(self.context_encoder.parameters(), self.target_encoder.parameters()):
            p_t.data.mul_(d).add_(p_o.data, alpha=1.0 - d)

    def encode_obs(self, vectors, positions, valid=None, target=False):
        c = self.config
        if valid is not None:
            v_f = valid.to(dtype=positions.dtype)[..., None]
            positions = positions * v_f
        steps, has = recent_steps(positions, valid=valid)
        geom_raw = torch.cat((positions / c.scale_px, steps / c.step_px, has), dim=-1)
        parts = ([vectors] if c.use_vectors else []) + [geom_raw]
        x = torch.cat(parts, dim=-1)
        enc = self.target_encoder if target else self.context_encoder
        z = enc(x)
        if valid is not None:
            z = z * v_f
        return z, steps, has, geom_raw

    def encode_belief(self, positions, robot_pos, steps, has, geom_raw, valid=None):
        """Returns `(geom_lat, belief_token, mode_probs)` at every frame in window `(B, T, K, ...)`."""
        c = self.config
        if c.use_belief:
            gf = robot_history_features(positions, robot_pos, steps, has, c, valid=valid)
        else:
            gf = geom_raw
        gtok = self.geom_in(gf)
        gzero = torch.zeros(gtok.shape[0], gtok.shape[1], c.geom_latent, device=gtok.device, dtype=gtok.dtype)
        glat = self.geom_predictor(gtok, gzero)
        if c.use_belief:
            belief = self.belief_proj(glat)
            inter_ctx = torch.cat((glat, belief), dim=-1)
            logits_in = belief
        else:
            belief = glat
            inter_ctx = glat
            logits_in = glat
        if self.mode_logits is not None:
            mode_logits = self.mode_logits(logits_in)                   # (B, T, K, M)
            mode_probs = F.softmax(mode_logits, dim=-1)
        else:
            mode_logits = torch.zeros(*glat.shape[:-1], 1, device=glat.device, dtype=glat.dtype)
            mode_probs = torch.ones_like(mode_logits)
        return glat, belief, inter_ctx, mode_probs, mode_logits

    def _interaction_modes(self, positions, steps, has, inter_ctx, pass_lat, robot_pos, robot_next):
        """Per-mode reaction deltas `(dp_m: (B,T,K,M,2), dz_m: (B,T,K,M,D), sigma_m: (B,T,K,M))`.
        Shifted radial cutoff forces `dp_m == 0` and `dz_m == 0` identically beyond `cutoff_far`."""
        c = self.config
        m = self.num_modes
        rel_now = (positions - robot_pos[:, :, None]) / c.reach_px
        raw_next = positions - robot_next[:, :, None]
        dist = (raw_next.square().sum(dim=-1, keepdim=True) + 1e-6).sqrt()
        rel_next = raw_next / c.reach_px
        r_step = ((robot_next - robot_pos) / c.step_px)[:, :, None].expand_as(rel_now)
        own = steps / c.step_px
        w = ((c.cutoff_far - dist) / (c.cutoff_far - c.cutoff_near)).clamp(0.0, 1.0)
        far_dist = torch.full_like(dist, c.cutoff_far / c.reach_px)

        near_feat = torch.cat((rel_now * w, rel_next * w, (dist * w + c.cutoff_far * (1.0 - w)) / c.reach_px,
                               r_step * w, own, has, inter_ctx), dim=-1)
        far_feat = torch.cat((torch.zeros_like(rel_now), torch.zeros_like(rel_next), far_dist,
                              torch.zeros_like(r_step), own, has, inter_ctx), dim=-1)

        h_near = self.inter_trunk(near_feat)
        h_far = self.inter_trunk(far_feat)
        gate = (dist < c.cutoff_far).to(dtype=h_near.dtype)

        dp_m = (self.inter_pos_head(h_near) - self.inter_pos_head(h_far)).unflatten(-1, (m, 2)) * gate[..., None]
        dz_m = (self.inter_lat_head(h_near) - self.inter_lat_head(h_far)).unflatten(-1, (m, c.latent)) * gate[..., None]
        if c.null_mode and m > 1:
            # Mode 0 is the exact exogenous / non-reactive hypothesis (walker ignores candidate robot action)
            mode_mask = torch.ones(m, device=dp_m.device, dtype=dp_m.dtype)
            mode_mask[0] = 0.0
            dp_m = dp_m * mode_mask[:, None]
            dz_m = dz_m * mode_mask[:, None]

        raw_s = self.scale_head(torch.cat((pass_lat, h_near), dim=-1))  # (B, T, K, M)
        sigma_m = c.min_sigma_m + (c.max_sigma_m - c.min_sigma_m) * torch.sigmoid(raw_s)

        if self.interaction_mode == 'off':
            dp_m = dp_m * 0.0
            dz_m = dz_m * 0.0
        elif self.interaction_mode == 'mean':
            g = self.response_group
            dp_m = dp_m.unflatten(0, (-1, g)).mean(1, keepdim=True).expand(-1, g, *dp_m.shape[1:]).flatten(0, 1)
            dz_m = dz_m.unflatten(0, (-1, g)).mean(1, keepdim=True).expand(-1, g, *dz_m.shape[1:]).flatten(0, 1)
        return dp_m, dz_m, sigma_m

    def predict_step(self, vectors, positions, robot_pos, robot_next, valid=None, fixed_mode_probs=None,
                     last_only=False, z_override=None):
        """One teacher-forced step over window `(B, T, K, ...)`. Set `last_only=True` during autoregressive rollout
        to evaluate the interaction & multi-modal heads ONLY on the final frame `T-1` (8x lower activation VRAM!).
        When `z_override` is provided (`latent_rollout=True`), bypasses `context_encoder` and steps directly in
        JEPA latent space."""
        c = self.config
        if z_override is None:
            z_in, steps, has, geom_raw = self.encode_obs(vectors, positions, valid=valid, target=False)
        else:
            p_m = positions * valid.to(dtype=positions.dtype)[..., None] if valid is not None else positions
            steps, has = recent_steps(p_m, valid=valid)
            geom_raw = torch.cat((p_m / c.scale_px, steps / c.step_px, has), dim=-1)
            z_in = z_override * valid.to(dtype=z_override.dtype)[..., None] if valid is not None else z_override
        zero_cond = torch.zeros(z_in.shape[0], z_in.shape[1], c.latent, device=z_in.device, dtype=z_in.dtype)
        pass_lat = self.passive_predictor(z_in, zero_cond)
        glat, belief, inter_ctx, mode_probs, mode_logits = self.encode_belief(
            positions, robot_pos, steps, has, geom_raw, valid=valid
        )
        if not c.interaction_geom_only and not c.use_belief:
            inter_ctx = pass_lat

        if last_only:
            z_s, pos_s, vec_s = z_in[:, -1:], positions[:, -1:], vectors[:, -1:]
            st_s, has_s, pl_s = steps[:, -1:], has[:, -1:], pass_lat[:, -1:]
            ic_s, bel_s = inter_ctx[:, -1:], belief[:, -1:]
            mp_s, ml_s = mode_probs[:, -1:], mode_logits[:, -1:]
            rp_s, rn_s = robot_pos[:, -1:], robot_next[:, -1:]
            val_s = valid[:, -1:] if valid is not None else None
        else:
            z_s, pos_s, vec_s = z_in, positions, vectors
            st_s, has_s, pl_s = steps, has, pass_lat
            ic_s, bel_s = inter_ctx, belief
            mp_s, ml_s = mode_probs, mode_logits
            rp_s, rn_s = robot_pos, robot_next
            val_s = valid

        if fixed_mode_probs is not None:
            mp_s = fixed_mode_probs

        dz_own = self.passive_latent_head(pl_s)
        out_own = self.passive_readout(pl_s)
        dp_own = out_own[..., :2]
        dv_own = out_own[..., 2:] if c.use_vectors else None

        dp_m, dz_m, sigma_m = self._interaction_modes(pos_s, st_s, has_s, ic_s, pl_s, rp_s, rn_s)
        if val_s is not None:
            v_f = val_s.to(dtype=pos_s.dtype)[..., None]
            dp_own = dp_own * v_f
            dz_own = dz_own * v_f
            dp_m = dp_m * v_f[..., None]
            dz_m = dz_m * v_f[..., None]
            if dv_own is not None:
                dv_own = dv_own * v_f

        own_pos = pos_s + dp_own
        mode_pos = own_pos[..., None, :] + dp_m                         # (B, Ts, K, M, 2)
        mode_lat = (z_s + dz_own)[..., None, :] + dz_m                  # (B, Ts, K, M, D)
        exp_pos = (mode_pos * mp_s[..., None]).sum(dim=-2)              # (B, Ts, K, 2)
        exp_lat = (mode_lat * mp_s[..., None]).sum(dim=-2)              # (B, Ts, K, D)
        next_vec = (vec_s + dv_own) if c.use_vectors else vec_s

        return dict(
            z_in=z_in,
            belief=bel_s,
            mode_probs=mp_s,
            mode_logits=ml_s,
            own_pos=own_pos,
            mode_pos=mode_pos,
            mode_lat=mode_lat,
            next_pos=exp_pos,
            next_lat=exp_lat,
            next_vec=next_vec,
            sigma_m=sigma_m,
        )

    def rollout_modes(self, hist_vectors, hist_positions, robot_poses, steps, detach=False, hist_valid=None):
        """Consistent-intent multi-modal autoregressive rollout for `steps` frames.

        Crucially, mode probabilities `pi_m(b_{k, t0})` are inferred ONCE from the real observed
        history at `t0`, and each intent mode `m in {0..M-1}` is rolled out coherently across all
        `steps` future frames (batch-parallelised over `B * M` for speed!).

        Returns dict:
        - `mode_probs`: (B, K, M)
        - `belief`: (B, K, belief_dim)
        - `mode_pos`: (B, steps, K, M, 2)
        - `mode_lat`: (B, steps, K, M, D)
        - `mode_sigma`: (B, steps, K, M)
        - `exp_pos`: (B, steps, K, 2)  probability-weighted expected trajectory
        - `exp_lat`: (B, steps, K, D)
        - `next_vec`: (B, steps, K, slot_dim)
        """
        c = self.config
        n = c.history
        b, _, k_s, _ = hist_positions.shape
        m = self.num_modes

        # Step 0 on real history at t0 to get fixed intent belief & mode probabilities
        st0 = self.predict_step(
            hist_vectors, hist_positions,
            robot_poses[:, :n], robot_poses[:, 1:n + 1], valid=hist_valid, last_only=True,
        )
        belief_t0 = st0['belief'][:, -1]                                # (B, K, belief_dim)
        probs_t0 = st0['mode_probs'][:, -1]                             # (B, K, M)
        logits_t0 = st0['mode_logits'][:, -1]                           # (B, K, M)

        if m == 1:
            # Fast M=1 path
            seq_v, seq_p = hist_vectors, hist_positions
            seq_z = st0['z_in'] if c.latent_rollout else None
            seq_val = hist_valid
            last_val = hist_valid[:, -1:] if hist_valid is not None else None
            out_p, out_l, out_s, out_v = [], [], [], []
            for s_i in range(steps):
                if s_i == 0:
                    st = st0
                else:
                    st = self.predict_step(
                        seq_v[:, -n:], seq_p[:, -n:],
                        robot_poses[:, s_i:s_i + n], robot_poses[:, s_i + 1:s_i + n + 1],
                        valid=seq_val[:, -n:] if seq_val is not None else None, last_only=True,
                        z_override=seq_z[:, -n:] if c.latent_rollout else None,
                    )
                mp = st['mode_pos'][:, -1:]                             # (B, 1, K, 1, 2)
                ml = st['mode_lat'][:, -1:]
                ms = st['sigma_m'][:, -1:]
                nv = st['next_vec'][:, -1:]
                np_ = mp[..., 0, :]
                nl_ = ml[..., 0, :]
                out_p.append(mp); out_l.append(ml); out_s.append(ms); out_v.append(nv)
                seq_v = torch.cat((seq_v, nv.detach() if detach else nv), 1)
                seq_p = torch.cat((seq_p, np_.detach() if detach else np_), 1)
                if c.latent_rollout:
                    seq_z = torch.cat((seq_z, nl_.detach() if detach else nl_), 1)
                if seq_val is not None:
                    seq_val = torch.cat((seq_val, last_val), 1)
            mode_pos = torch.cat(out_p, 1)
            mode_lat = torch.cat(out_l, 1)
            mode_sigma = torch.cat(out_s, 1)
            next_vec = torch.cat(out_v, 1)
            return dict(
                belief=belief_t0, mode_probs=probs_t0, mode_logits=logits_t0,
                mode_pos=mode_pos, mode_lat=mode_lat, mode_sigma=mode_sigma,
                exp_pos=mode_pos[..., 0, :], exp_lat=mode_lat[..., 0, :], next_vec=next_vec,
            )

        # Multi-modal coherent rollout: expand batch to (B * M) so each intent mode rolls forward cleanly!
        # Step 0 already computed all M modes: mode_pos_0 is (B, 1, K, M, 2) -> reorder to (B, M, 1, K, 2)
        p0_m = st0['mode_pos'][:, -1:].permute(0, 3, 1, 2, 4).flatten(0, 1)    # (B*M, 1, K, 2)
        l0_m = st0['mode_lat'][:, -1:].permute(0, 3, 1, 2, 4).flatten(0, 1)    # (B*M, 1, K, D)
        s0_m = st0['sigma_m'][:, -1:].permute(0, 3, 1, 2).flatten(0, 1)        # (B*M, 1, K)
        v0_m = st0['next_vec'][:, -1:].repeat_interleave(m, 0)                  # (B*M, 1, K, Dv)

        seq_v = torch.cat((hist_vectors.repeat_interleave(m, 0), v0_m.detach() if detach else v0_m), 1)
        seq_p = torch.cat((hist_positions.repeat_interleave(m, 0), p0_m.detach() if detach else p0_m), 1)
        seq_z = (torch.cat((st0['z_in'].repeat_interleave(m, 0), l0_m.detach() if detach else l0_m), 1)
                 if c.latent_rollout else None)
        rp_m = robot_poses.repeat_interleave(m, 0)
        if hist_valid is not None:
            seq_val = torch.cat((hist_valid.repeat_interleave(m, 0), hist_valid[:, -1:].repeat_interleave(m, 0)), 1)
            last_val_m = hist_valid[:, -1:].repeat_interleave(m, 0)
        else:
            seq_val, last_val_m = None, None

        mode_idx = torch.arange(m, device=hist_positions.device).repeat(b)      # (B*M,)
        b_idx = torch.arange(b * m, device=hist_positions.device)

        out_p = [p0_m]
        out_l = [l0_m]
        out_s = [s0_m]
        out_v = [st0['next_vec'][:, -1:]]

        # Save interaction_mode handling: when response_group > 1 (mean ablation across tapes), keep group*M aligned
        orig_rg = self.response_group
        if self.interaction_mode == 'mean':
            self.response_group = orig_rg * m
        try:
            for s_i in range(1, steps):
                st = self.predict_step(
                    seq_v[:, -n:], seq_p[:, -n:],
                    rp_m[:, s_i:s_i + n], rp_m[:, s_i + 1:s_i + n + 1],
                    valid=seq_val[:, -n:] if seq_val is not None else None, last_only=True,
                    z_override=seq_z[:, -n:] if c.latent_rollout else None,
                )
                # Gather mode `m_id` for each item in the (B*M) batch
                mp_all = st['mode_pos'][:, -1]                          # (B*M, K, M, 2)
                ml_all = st['mode_lat'][:, -1]                          # (B*M, K, M, D)
                ms_all = st['sigma_m'][:, -1]                           # (B*M, K, M)
                mp_s = mp_all[b_idx, :, mode_idx][:, None]              # (B*M, 1, K, 2)
                ml_s = ml_all[b_idx, :, mode_idx][:, None]              # (B*M, 1, K, D)
                ms_s = ms_all[b_idx, :, mode_idx][:, None]              # (B*M, 1, K)
                nv_s = st['next_vec'][:, -1:]                           # (B*M, 1, K, Dv)
                out_p.append(mp_s); out_l.append(ml_s); out_s.append(ms_s)
                out_v.append(nv_s.unflatten(0, (b, m)).mean(1))
                seq_v = torch.cat((seq_v, nv_s.detach() if detach else nv_s), 1)
                seq_p = torch.cat((seq_p, mp_s.detach() if detach else mp_s), 1)
                if c.latent_rollout:
                    seq_z = torch.cat((seq_z, ml_s.detach() if detach else ml_s), 1)
                if seq_val is not None:
                    seq_val = torch.cat((seq_val, last_val_m), 1)
        finally:
            self.response_group = orig_rg

        # Reshape back to (B, steps, K, M, ...)
        mode_pos = torch.cat(out_p, 1).unflatten(0, (b, m)).permute(0, 2, 3, 1, 4)     # (B, S, K, M, 2)
        mode_lat = torch.cat(out_l, 1).unflatten(0, (b, m)).permute(0, 2, 3, 1, 4)     # (B, S, K, M, D)
        mode_sigma = torch.cat(out_s, 1).unflatten(0, (b, m)).permute(0, 2, 3, 1)      # (B, S, K, M)
        next_vec = torch.cat(out_v, 1)                                                  # (B, S, K, Dv)

        exp_pos = (mode_pos * probs_t0[:, None, :, :, None]).sum(dim=-2)                # (B, S, K, 2)
        exp_lat = (mode_lat * probs_t0[:, None, :, :, None]).sum(dim=-2)                # (B, S, K, D)
        return dict(
            belief=belief_t0, mode_probs=probs_t0, mode_logits=logits_t0,
            mode_pos=mode_pos, mode_lat=mode_lat, mode_sigma=mode_sigma,
            exp_pos=exp_pos, exp_lat=exp_lat, next_vec=next_vec,
        )


def _laplace_mixture_nll(mode_pos, mode_sigma, mode_probs, target_pos, weights):
    """Trajectory-level Mixture-of-Laplacians NLL over consistent intent modes `(B, S, K, M, 2)`.
    Always computed in float32 for numerical stability under bf16 autocast."""
    mp = mode_pos.float()
    tp = target_pos.float()
    sig = mode_sigma.float().clamp(min=0.02)
    probs = mode_probs.float().clamp(min=1e-5)
    w = weights.float()
    err = (mp - tp[..., None, :]).abs().sum(dim=-1).clamp(max=10.0)     # (B, S, K, M)
    step_ll = -(err / sig + 2.0 * torch.log(2.0 * sig))                 # (B, S, K, M)
    active = (w > 0).float()                                            # (B, S, K)
    n_act = active.sum(dim=1).clamp(min=1.0)                            # (B, K)
    # Average step log-likelihood across active steps BEFORE logsumexp so scale stays O(1) across horizons!
    traj_ll = (step_ll * active[..., None]).sum(dim=1) / n_act[..., None]   # (B, K, M)
    log_pi = torch.log(probs)                                           # (B, K, M)
    mix_ll = torch.logsumexp(log_pi + traj_ll, dim=-1)                  # (B, K)
    slot_w = w.mean(dim=1)                                              # (B, K)
    nll = -(mix_ll * slot_w).sum() / (slot_w.sum() + 1e-8)
    mean_pi = (probs * slot_w[..., None]).sum(dim=(0, 1)) / (slot_w.sum() + 1e-8)
    ent = -(mean_pi * torch.log(mean_pi.clamp(min=1e-6))).sum()
    max_ent = math.log(max(1, probs.shape[-1]))
    ent_pen = max_ent - ent
    return nll, ent_pen


def ib_jepa_episode_losses(model: IBJEPA, vectors, positions, weights, robot_poses, rollout_steps, valid=None):
    """Combined JEPA + metric + mixture-NLL losses on observational episode windows."""
    c = model.config
    n = c.history
    tv, tp, w = vectors.detach(), positions.detach(), weights.detach()
    moved = tp[:, 1:] - tp[:, :-1]
    keep = (w[:, 1:] > 0) & (w[:, :-1] > 0)
    if valid is not None:
        keep = keep & (valid[:, 1:] > 0) & (valid[:, :-1] > 0)
    spread_p = moved[keep].var() + 1e-8 if keep.any() else tp.var() + 1e-8
    spread_v = tv.var() + 1e-8 if c.use_vectors else None

    # Compute stop-grad EMA target embeddings for ALL frames in the window once!
    if c.use_jepa_ema:
        with torch.no_grad():
            z_tgt_all, _, _, _ = model.encode_obs(tv, tp, valid=valid, target=True)
    else:
        z_tgt_all = None

    def pos_vec_err(pv, pp, bv, bp, m):
        e = (pp.float() - bp.float()).abs().mean(-1) / spread_p.float().sqrt()
        if c.use_vectors:
            e = e + (pv.float() - bv.float()).abs().mean(-1) / spread_v.float().sqrt()
        mf = m.float()
        return (e * mf).sum() / (mf.sum() + 1e-8)

    val_hist = valid[:, :n] if valid is not None else None
    st_tf = model.predict_step(vectors[:, :n], positions[:, :n], robot_poses[:, :n], robot_poses[:, 1:n + 1],
                               valid=val_hist)
    w_tf = w[:, 1:n + 1] * (val_hist > 0).to(w.dtype) if val_hist is not None else w[:, 1:n + 1]
    terms = dict(pred=pos_vec_err(st_tf['next_vec'], st_tf['next_pos'], tv[:, 1:n + 1], tp[:, 1:n + 1], w_tf))

    if c.passive_weight:
        own_err = (st_tf['own_pos'] - tp[:, 1:n + 1]).abs().mean(-1) / spread_p.sqrt()
        terms['passive'] = (own_err * w_tf).sum() / (w_tf.sum() + 1e-8)
    else:
        terms['passive'] = terms['pred'] * 0.0

    # JEPA stop-grad EMA latent loss + SIGReg on teacher-forced embeddings
    if c.use_jepa_ema:
        z_tf_err = F.smooth_l1_loss(st_tf['next_lat'], z_tgt_all[:, 1:n + 1], reduction='none').mean(-1)
        jepa_tf = (z_tf_err * w_tf).sum() / (w_tf.sum() + 1e-8)
        # SIGReg over valid online slot embeddings
        z_flat = st_tf['z_in'].reshape(-1, c.latent)
        if val_hist is not None:
            vm = val_hist.reshape(-1) > 0
            z_sig = z_flat[vm] if vm.sum() > 8 else z_flat
        else:
            z_sig = z_flat
        # Subsample up to 256 tokens and pass as (1, B, D) float32 matching SIGReg's exact contract
        if len(z_sig) > 256:
            z_sig = z_sig[torch.randperm(len(z_sig), device=z_sig.device)[:256]]
        terms['sigreg'] = model.sigreg(z_sig.float().unsqueeze(0))
    else:
        jepa_tf = terms['pred'] * 0.0
        terms['sigreg'] = terms['pred'] * 0.0

    # Autoregressive multi-modal rollout
    if rollout_steps:
        ro = model.rollout_modes(vectors[:, :n], positions[:, :n], robot_poses, rollout_steps,
                                 detach=c.rollout_detach, hist_valid=val_hist)
        w_ro = w[:, n:n + rollout_steps] * (val_hist[:, -1:] > 0).to(w.dtype) if val_hist is not None else w[:, n:n + rollout_steps]
        terms['rollout'] = pos_vec_err(ro['next_vec'], ro['exp_pos'], tv[:, n:n + rollout_steps], tp[:, n:n + rollout_steps], w_ro)
        if c.use_jepa_ema:
            z_ro_err = F.smooth_l1_loss(ro['exp_lat'], z_tgt_all[:, n:n + rollout_steps], reduction='none').mean(-1)
            jepa_ro = (z_ro_err * w_ro).sum() / (w_ro.sum() + 1e-8)
        else:
            jepa_ro = terms['pred'] * 0.0
        terms['jepa'] = jepa_tf + jepa_ro
        if c.nll_weight > 0:
            nll, ent_pen = _laplace_mixture_nll(ro['mode_pos'], ro['mode_sigma'], ro['mode_probs'],
                                                tp[:, n:n + rollout_steps], w_ro)
            terms['nll'] = nll
            terms['mode_ent'] = ent_pen
        else:
            terms['nll'] = terms['pred'] * 0.0
            terms['mode_ent'] = terms['pred'] * 0.0
    else:
        terms['rollout'] = terms['pred'] * 0.0
        terms['jepa'] = jepa_tf
        terms['nll'] = terms['pred'] * 0.0
        terms['mode_ent'] = terms['pred'] * 0.0

    terms['world'] = (
        terms['pred'] + terms['rollout']
        + c.passive_weight * terms['passive']
        + (c.jepa_weight * terms['jepa'] + c.sigreg_weight * terms['sigreg'] if c.use_jepa_ema else 0.0)
        + c.nll_weight * terms['nll'] + c.mode_entropy_weight * terms['mode_ent']
    )
    return terms


def ib_jepa_branch_losses(model: IBJEPA, hist_v, hist_p, branch_p, branch_w, robot_poses, rollout_steps,
                          hist_valid=None):
    """Matched counterfactual 4-tape branch loss (both expected contrast AND multi-modal mixture contrast!)."""
    c = model.config
    b, t = branch_p.shape[:2]
    hv = hist_v.repeat_interleave(t, 0)
    hp = hist_p.repeat_interleave(t, 0)
    hval = hist_valid.repeat_interleave(t, 0) if hist_valid is not None else None
    rp_all = robot_poses[:, :, :c.history + rollout_steps].flatten(0, 1)

    ro = model.rollout_modes(hv, hp, rp_all, rollout_steps, detach=c.rollout_detach, hist_valid=hval)
    # 1. Expected counterfactual contrast about 4-tape mean (matches Paper 1 P95 loss cleanly)
    pp = ro['exp_pos'].unflatten(0, (b, t))                             # (B, T, S, K, 2)
    tp = branch_p[:, :, :rollout_steps].detach()
    w = branch_w[:, :, :rollout_steps].detach()
    spread_p = (tp[:, :, 1:] - tp[:, :, :-1]).var() + 1e-8 if rollout_steps > 1 else tp.var() + 1e-8
    ep_exp = ((pp - pp.mean(1, keepdim=True)) - (tp - tp.mean(1, keepdim=True))).abs().mean(-1) / spread_p.sqrt()
    loss_exp = (ep_exp * w).sum() / (w.sum() + 1e-8)

    # 2. Trajectory-level Multi-Modal Counterfactual NLL across all 4 tapes jointly (float32 for bf16 safety)!
    if c.num_modes > 1 and c.nll_weight > 0:
        mp = ro['mode_pos'].unflatten(0, (b, t)).float()                # (B, T, S, K, M, 2)
        ms = ro['mode_sigma'].unflatten(0, (b, t)).float().clamp(min=0.02)
        probs = ro['mode_probs'].unflatten(0, (b, t))[:, 0].float().clamp(min=1e-5)
        wf = w.float()
        mp_c = mp - mp.mean(1, keepdim=True)
        tp_c = tp.float() - tp.float().mean(1, keepdim=True)
        err_c = (mp_c - tp_c[..., None, :]).abs().sum(dim=-1).clamp(max=10.0)
        step_ll = -(err_c / ms + 2.0 * torch.log(2.0 * ms))
        act = (wf > 0).float()
        n_act = act.sum(dim=(1, 2)).clamp(min=1.0)
        joint_ll = (step_ll * act[..., None]).sum(dim=(1, 2)) / n_act[..., None]
        log_pi = torch.log(probs)
        mix_ll = torch.logsumexp(log_pi + joint_ll, dim=-1)
        slot_w = wf.mean(dim=(1, 2))
        loss_mix = -(mix_ll * slot_w).sum() / (slot_w.sum() + 1e-8)
        return loss_exp.float() + c.branch_mix_weight * c.nll_weight * loss_mix
    return loss_exp.float()

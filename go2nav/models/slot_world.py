"""P40 (docs/dynamic/PLAN.md P40): the JEPA world model on learned slots, trained jointly with them.

Q3's object-token JEPA (`models.object_tokens`, P27b: it met all eight recipe-bench bars on detector tokens), with its
tokens made from P38h's learned slots in place of a colour detector's crops:

- **A token per slot and frame** (`tokens`): the slot's vector and an embedding of its position (Q3's Fourier
  features, plus whether the slot holds anything), through an MLP, then a projector to the latent (128). The
  projectors use LayerNorm, not LeWM's BatchNorm: empty slots would set BatchNorm's statistics (P28's trap).
- **The predictor** is Q3's (`models.lewm.ARPredictor`): 4 blocks, width 128, block-causal over 3 history frames,
  every token conditioned on its frame's action by AdaLN-zero, and residual (it starts as a copy of the last frame).
  Its per-token-index embedding was switched off in P40-P40b (slots are a set); P40c (`slot_identity`) restores
  it, since within an episode a slot's index is its identity and the predictor must pair a slot with itself across
  frames: without it the red agent was paired by its look, the identical obstacles could not be.
- **The objective** (`world_losses`) is Q3's (LeWM's): teacher-forced and rolled-out squared error, plus SIGReg on the
  tokens. Each slot's error is weighted by the mass it holds, so empty slots do not count. The gradient reaches the
  slots, so perception and world model are trained together; the slots' own rebuilding stays as the anchor.
- **A position head** (`head`) reads each token's position, trained on detached tokens (a probe: it changes nothing
  upstream), so forecasts can be scored and planned with in pixels.
- **A position term** (P40b, `position_weight`): a decoder (`place`) trained with the world model must read the slots'
  own positions from the real tokens and their own future positions from the predicted ones (teacher-forced and
  rolled out), the same decoder for both. The token loss alone did not ask for position: P40's predictor learned the
  agent's motion but added nothing for the obstacles'. The targets are the slots' own positions, without gradient and
  weighted by mass: self-supervised, no labels.
"""
from dataclasses import asdict, dataclass
import math

import torch
from torch import nn

from go2nav.models.lewm import ARPredictor, Embedder
from go2nav.models.norm import LayerNorm


@dataclass(frozen=True)
class SlotWorldConfig:
    slot_dim: int = 64
    slots: int = 8
    size: int = 64
    frequencies: int = 8
    width: int = 256
    latent: int = 128
    hidden: int = 2048            # the projectors' hidden width (Q3's)
    history: int = 3
    depth: int = 4
    heads: int = 4
    head_dim: int = 16
    mlp: int = 256
    action_dim: int = 2
    held_px: float = 1.           # a slot holds something from one pixel's mass (the image's own unit)
    slot_identity: bool = False   # P40c: keep Q3's learned per-slot-index embedding: within an episode a slot's index is
                                  # its identity (the tracker carries it), so the predictor can pair it across frames
    raw_slots: bool = False       # predict the raw slot states (vector, position), SlotFormer's way: one linear layer in
                                  # and out, no projector and no SIGReg (`raw_world_losses`)
    loss: str = 'squared'         # P41: 'l1' (V-JEPA's): squared error made damped forecasts best even on obstacle slots
    own_history: bool = False     # P41b: OCVP's split in one attention: a slot sees its own history and, within a frame,
                                  # every slot; never another slot's past. Pairing is built in, so no slot index is needed
    relative: bool = False        # P42: each token also reads its slot's last two steps in px (translation equivariance),
                                  # and the position step comes out in px: a 1.2 px step was 0.019 in the inputs' units
    self_flag: bool = False       # P63: each token also reads whether its slot is on the robot's own known position
                                  # (proprioception), so the action's effect can go to that slot and not the others
    robot_relative: bool = False  # P61: each token also reads its slot's position relative to the robot (`extra` to
                                  # `predict_state`), for predicting in the ground frame where the robot itself moves
    ego_steps: bool = False       # P59: with `relative`, each step is the view's step plus the robot's own action at it:
                                  # the slot's step relative to the ground (the view moves by minus the robot's step)
    action_per_token: bool = False  # P99c (raw slots): each token's input to the predictor also carries its frame's
                                    # action (the one leading to the next frame), beside its position, so the action's
                                    # effect can depend on the slot's place in view (first person: the view's shift)
    inverse_weight: float = 0.      # P99e (raw slots): inverse dynamics on the forecast. A set head recovers each frame's
                                    # action from the slots' positions and their teacher-forced predicted steps alone
                                    # (no actions, no vectors), its error added to the world loss at this weight, so the
                                    # predictor is paid for a forecast that shows the action (LeWM's idm100, moved from
                                    # the frozen encoder to the predictor)
    inverse_hidden: int = 128
    scene_tokens: int = 0           # P102 (raw slots): the scene stream's tokens a frame (P100a's 8 x 8 grid of DINOv2
                                    # patch features) beside the slots in one predictor, each with its own linear layer
                                    # in and out (zero-initialised: it starts holding still) and its own L1 term, so each
                                    # slot can read the view's shift at its place from the whole frame
    scene_dim: int = 384
    command_head: bool = False      # P105 (raw slots, relative): each slot's step gains its response to the frame's
                                    # command, h(x, a) - h(x, 0), from the slot's place in view, its last two steps and
                                    # the command: the direct fit's inputs (P98c1, 3.09 px on the tapes' first step),
                                    # in first person the response head's form (no robot slot: the robot is the camera)
    command_hidden: int = 128
    command_scale: tuple = (3., 3., 0.3491)   # each command part over its range (forward, sideways px; turn rad)
    trajectory_head: bool = False   # P106 (raw slots, relative): every rollout's positions come open loop from a head:
                                    # each slot's displacement from the history's last frame at each horizon, from its
                                    # state there (vector, place, last two steps) and the plan's commands up to that
                                    # horizon, by a recurrence over the plan; it never reads a predicted step, so the
                                    # view's shift between plans cannot compound (P105's diagnosis). The predictor
                                    # still rolls out the vectors and trains its one-step positions
    trajectory_hidden: int = 128
    trajectory_detach: bool = False  # P107: each horizon's loss trains only its own increment (the running sum and the
                                     # recurrent state carry no gradient between horizons; the slot's encoding joins
                                     # every horizon's input): P103b's pushforward inside the head
    heading_frame: bool = False     # P108 (raw slots, first person): inside every prediction each slot's column is its
                                    # bearing plus the robot's turn since the window's last frame (the commands' third
                                    # part, rad, positive right), so the predictor works in a heading-fixed frame and
                                    # its prediction returns to the view with the predicted step's turn. A turn rotates
                                    # a level camera's view exactly: x = c + F tan(bearing). The lens and the odometry's
                                    # yaw are given, an exception to the fully-learned rule (your approval, 28 Nov)
    camera_focal: float = 32/math.tan(math.radians(78.323)/2)   # px for 64 columns: the Go2 front camera's 78.3 deg
    heading_gate: bool = False      # P109 (with heading_frame): each slot's compensation scaled by a learned g in [0, 1]
                                    # from its vector at the window's last frame: 1 fixed in the world (an obstacle), 0
                                    # fixed in the view (the floor, the sky); 0.88 at birth
    size_channel: bool = False      # P114a: the vector's last channel is the slot's log apparent size, log(mass + 1); it
                                    # gets its own term (over its own spread) in the world loss, as the position does,
                                    # so the planner can read range from the forecast size
    rollout_detach: bool = False    # P103b: in training's rollout, each fed-back prediction carries no gradient (the
                                    # pushforward trick, Brandstetter et al. 2022): every step still learns from the
                                    # model's own inputs, but a late, uncertain step cannot teach the early ones to hedge
    interaction: bool = False     # P71: an explicit response head. Each non-robot slot's position step gains
                                  # h(geometry, action) - h(geometry, 0), from its position and velocity relative to the
                                  # robot's slot (by `self_flag`), its own last two steps and the robot's action: the action
                                  # reaches obstacles through where they are relative to the robot (DWM, SACSoN); none at rest
    interaction_hidden: int = 128
    interaction_modes: int = 0    # P77 (coded 24 Nov): M > 0 gives the head M responses, one per hypothesised kind, and M
                                  # probabilities from the slot's geometry and own steps. Trained winner-takes-all per slot
                                  # (`mixture_world_losses`), so L1 cannot settle on the median "no response"; forecasts
                                  # take the probability-weighted response (`world.mode` None), or one mode (an int)
    action_blind: bool = False    # P79: with `interaction`, the predictor's AdaLN conditioning gets no action (a zero action
                                  # at every frame), and the head acts on the robot's own slot too: the action reaches the
                                  # world only through the head. P78: the predictor's own action path gave responses that
                                  # are right at 1-2 steps and wrong beyond, the longer it trained (P76 -0.35 at 12 steps)
    presence: bool = False        # P87: with `interaction`, `action_blind` and `relative`, an obstacle's response is
                                  # phi(its position relative to the robot's predicted next position over the reach, that
                                  # distance, its own last two steps), not h(a) - h(0): obstacles react to where the robot
                                  # is (the toy's flee and push; Tang et al. 2022), not to the action. The robot's own slot
                                  # keeps P79's head; its next position is the predictor's step plus that head's, detached
    presence_radius: float = 0.   # P88: with `presence`, phi only within this many px of the robot's next position, and
                                  # shifted to zero at that edge: phi(rel) - phi(the same direction at the edge), 0 beyond
                                  # (a graph network simulator's connectivity radius; molecular dynamics' shifted-force
                                  # cutoff). P87a's phi, everywhere, became an own-motion corrector: an offset that cancels
                                  # here, and no response at a distance by construction
    horizon_response: bool = False  # P94: with `interaction`, `action_blind` and `relative`, the obstacles' response is not
                                  # stepped forward. They roll out under the predictor alone (the robot's slot keeps P79's
                                  # head), and each gets D_k = sum_{j<=k} y_j(plan) - y_j(no robot) at horizon k, added to
                                  # its rolled-out position and never fed back (`horizon_response_of`). A point loss on it
                                  # learns the expected outcome at each horizon (the end-averaged, kind-blind ceiling); a
                                  # stepped point forecast feeds back a blend of the outcomes (docs/REVIEW_2026-11-25.md)
    horizon_hidden: int = 96
    horizon_history: bool = False  # P94d: with `horizon_response`, each horizon step also reads the obstacle's last two
                                  # observed steps at the moment and its last step relative to the robot's (a clue to
                                  # its kind, which P79's head read), the latter faded like the robot's other inputs
    interaction_memory: bool = False  # P73: the head also reads each slot's latent from the predictor, which has attended
                                  # over the whole history (with `history` 12, what the slot did when it last met the robot)
    step_scale: bool = False      # P72: position errors over the spread of one step's motion (about 1.2 px), not of
                                  # absolute positions (17.6 px): at that scale a 1 px error cost 0.057, blind to responses
    position_fourier: bool = False  # P49: each token also reads Fourier features of its absolute position (Q3's), so where
                                  # it is (a wall 2 px away) is readable: 2 px is 0.03 in the position's own units

    def to_dict(self):
        return asdict(self)


class Projector(nn.Module):
    """Linear, LayerNorm, GELU, Linear: LeWM's projector with LayerNorm in place of BatchNorm."""

    def __init__(self, input_dim, hidden_dim, output_dim):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(input_dim, hidden_dim), LayerNorm(hidden_dim), nn.GELU(),
                                 nn.Linear(hidden_dim, output_dim))

    def forward(self, x):
        return self.net(x)


class OwnHistoryPredictor(ARPredictor):
    """Q3's predictor with OCVP's temporal and relational attention in one mask (Villar-Corrales et al. 2023): a token
    attends to its own slot's tokens up to its frame, and to every slot's token in its own frame."""

    def _mask(self, t, s, device):
        cache = getattr(self, '_mask_cache', None)
        if cache is None:
            cache = self._mask_cache = {}
        key = (t, s, device)
        mask = cache.get(key)
        if mask is None:
            frame = torch.arange(t, device=device).repeat_interleave(s)
            slot = torch.arange(s, device=device).repeat(t)
            mask = ((frame[None] <= frame[:, None]) & (slot[None] == slot[:, None])) | (frame[None] == frame[:, None])
            cache[key] = mask
        return mask

    def forward(self, x, c):
        b, t, s, _ = x.shape
        x = (x+self.pos_embedding[:, :t, None]+self.space_embedding).flatten(1, 2)
        c = c[:, :, None].expand(-1, -1, s, -1).flatten(1, 2)
        mask = self._mask(t, s, x.device)
        for block in self.layers:
            x = self.run(block, x, c, mask)
        return self.norm(x).unflatten(1, (t, s))


class SlotWorldModel(nn.Module):
    def __init__(self, config=SlotWorldConfig()):
        super().__init__()
        self.config = c = config
        self.embed = nn.Sequential(nn.Linear(c.slot_dim+4*c.frequencies+3, c.width), nn.GELU(),
                                   nn.Linear(c.width, c.width))
        self.projector = Projector(c.width, c.hidden, c.latent)
        self.action_encoder = Embedder(c.action_dim, 10, c.latent, 4)
        self.predictor = (OwnHistoryPredictor if c.own_history else ARPredictor)(
            num_frames=c.history, depth=c.depth, heads=c.heads, dim_head=c.head_dim, mlp_dim=c.mlp, dim=c.latent,
            tokens=c.slots+c.scene_tokens)
        if not c.slot_identity:                                       # P40-P40b: no per-index embedding
            nn.init.zeros_(self.predictor.space_embedding)
            self.predictor.space_embedding.requires_grad_(False)
        self.pred_proj = Projector(c.latent, c.hidden, c.latent)
        nn.init.zeros_(self.pred_proj.net[-1].weight)                # residual: starts as a copy of the last frame
        nn.init.zeros_(self.pred_proj.net[-1].bias)
        self.head = nn.Sequential(nn.Linear(c.latent, 256), nn.GELU(), nn.Linear(256, 2))
        if c.raw_slots:                                              # SlotFormer's way: linear in and out of the predictor
            self.state_in = nn.Linear(c.slot_dim+2+(6 if c.relative else 0)+(4*c.frequencies if c.position_fourier else 0)
                                      +(2 if c.robot_relative else 0)+(1 if c.self_flag else 0)
                                      +(c.action_dim if c.action_per_token else 0), c.latent)
            self.state_out = nn.Linear(c.latent, c.slot_dim+2)
            nn.init.zeros_(self.state_out.weight)                     # residual: starts as a copy
            nn.init.zeros_(self.state_out.bias)
        elif c.action_per_token or c.inverse_weight or c.scene_tokens:
            raise ValueError('action_per_token, inverse_weight and scene_tokens need raw_slots')
        if c.command_head:                                           # P105: starts with no response
            if not (c.raw_slots and c.relative) or c.interaction or len(c.command_scale) != c.action_dim:
                raise ValueError('command_head needs raw_slots and relative, without interaction, a scale per command part')
            h = c.command_hidden
            self.command_head = nn.Sequential(nn.Linear(8+c.action_dim, h), nn.GELU(), nn.Linear(h, h), nn.GELU(),
                                              nn.Linear(h, 2))
            nn.init.zeros_(self.command_head[-1].weight)
            nn.init.zeros_(self.command_head[-1].bias)
            self.register_buffer('command_scales', torch.tensor(c.command_scale, dtype=torch.float32), persistent=False)
        if c.heading_frame and (not c.raw_slots or c.action_dim != 3 or c.scene_tokens or c.interaction):
            raise ValueError('heading_frame needs raw_slots and 3-part commands, without scene tokens or interaction')
        if c.heading_gate:                                           # P109: g = 0.88 for every slot at birth
            if not c.heading_frame:
                raise ValueError('heading_gate needs heading_frame')
            self.heading_gate = nn.Sequential(nn.Linear(c.slot_dim, 64), nn.GELU(), nn.Linear(64, 1))
            nn.init.zeros_(self.heading_gate[-1].weight)
            nn.init.constant_(self.heading_gate[-1].bias, 2.)
        if c.trajectory_head:                                        # P106: holding still at birth
            if not (c.raw_slots and c.relative) or c.interaction or c.scene_tokens or len(c.command_scale) != c.action_dim:
                raise ValueError('trajectory_head needs raw_slots and relative, without interaction or scene tokens')
            h = c.trajectory_hidden
            self.trajectory_in = nn.Sequential(nn.Linear(c.slot_dim+8, h), nn.GELU(), nn.Linear(h, h), nn.Tanh())
            self.trajectory_cell = nn.GRUCell(c.action_dim+(h if c.trajectory_detach else 0), h)
            self.trajectory_out = nn.Linear(h, 2)
            nn.init.zeros_(self.trajectory_out.weight)
            nn.init.zeros_(self.trajectory_out.bias)
            self.register_buffer('plan_scales', torch.tensor(c.command_scale, dtype=torch.float32), persistent=False)
        if c.scene_tokens:                                           # P102: the scene stream's own layers in and out
            if not c.slot_identity or c.own_history or c.interaction or c.robot_relative or c.inverse_weight:
                raise ValueError('scene_tokens needs slot_identity (the grid places), without own_history or the heads')
            self.scene_in = nn.Linear(c.scene_dim, c.latent)
            self.scene_out = nn.Linear(c.latent, c.scene_dim)
            nn.init.zeros_(self.scene_out.weight)                     # residual: starts as a copy of the last frame
            nn.init.zeros_(self.scene_out.bias)
        if c.inverse_weight:                                         # P99e: a set head, per slot then pooled
            h = c.inverse_hidden
            self.inverse_phi = nn.Sequential(nn.Linear(5, h), nn.GELU(), nn.Linear(h, h), nn.GELU())
            self.inverse_rho = nn.Sequential(nn.Linear(h, h), nn.GELU(), nn.Linear(h, c.action_dim))
        self.place = nn.Sequential(nn.Linear(c.latent, 256), nn.GELU(), nn.Linear(256, 2))   # P40b, trained jointly
        if c.interaction:                                            # P71: the response head, starting at no response
            h = c.interaction_hidden
            self.response = nn.Sequential(nn.Linear(INTERACTION_FEATURES+(c.latent if c.interaction_memory else 0), h),
                                          nn.GELU(), nn.Linear(h, h), nn.GELU(), nn.Linear(h, 2*max(1, c.interaction_modes)))
            nn.init.zeros_(self.response[-1].weight)
            nn.init.zeros_(self.response[-1].bias)
            if c.presence:                                            # P87: the obstacles' response, starting at none
                if not (c.action_blind and c.relative) or c.interaction_modes or c.interaction_memory:
                    raise ValueError('presence needs action_blind and relative, without modes or memory')
                self.presence = nn.Sequential(nn.Linear(PRESENCE_FEATURES, h), nn.GELU(), nn.Linear(h, h), nn.GELU(),
                                              nn.Linear(h, 2))
                nn.init.zeros_(self.presence[-1].weight)
                nn.init.zeros_(self.presence[-1].bias)
            if c.horizon_history and not c.horizon_response:
                raise ValueError('horizon_history needs horizon_response')
            if c.presence_radius and not c.presence:
                raise ValueError('presence_radius needs presence')
            if c.horizon_response:                                    # P94: the gated recurrence over the horizon
                if not (c.action_blind and c.relative) or c.interaction_modes or c.presence:
                    raise ValueError('horizon_response needs action_blind and relative, without modes or presence')
                f, hh = HORIZON_FEATURES+(6 if c.horizon_history else 0), c.horizon_hidden
                self.horizon_gates = nn.Linear(f+hh, 2*hh)
                self.horizon_cand = nn.Linear(f+hh, hh)
                self.horizon_out = nn.Linear(hh, 2)
                nn.init.zeros_(self.horizon_out.weight)               # starts with no obstacle response
                nn.init.zeros_(self.horizon_out.bias)
            if c.interaction_modes:                                   # P77: the modes' probabilities, uniform at first
                self.mode_logits = nn.Sequential(nn.Linear(INTERACTION_FEATURES-2, h), nn.GELU(), nn.Linear(h, c.interaction_modes))
                nn.init.zeros_(self.mode_logits[-1].weight)
                nn.init.zeros_(self.mode_logits[-1].bias)
        self.register_buffer('scales', math.pi*2.**torch.arange(c.frequencies), persistent=False)

    def position_features(self, xy, held):
        """(…, 2) px and (…,) bool to (…, 4 x frequencies + 3): Q3's position in [-1, 1], its Fourier features, and held."""
        u = xy/self.config.size*2-1
        phase = u[..., None]*self.scales
        return torch.cat((u, phase.sin().flatten(-2), phase.cos().flatten(-2), held[..., None].float()), -1)

    def tokens(self, slots, positions, mass):
        """Slots (B, T, K, D), positions (B, T, K, 2) px and masses (B, T, K) px to tokens (B, T, K, latent)."""
        x = torch.cat((slots, self.position_features(positions, mass >= self.config.held_px)), -1)
        b, t, k = x.shape[:3]
        return self.projector(self.embed(x).flatten(0, 2)).unflatten(0, (b, t, k))

    def predict(self, z, actions):
        """Tokens (B, T, K, D) and actions (B, T, 2) to the predicted next tokens at every position (B, T, K, D)."""
        out = self.predictor(z, self.action_encoder(actions))
        return z+self.pred_proj(out.flatten(0, 2)).unflatten(0, out.shape[:3])

    def rollout(self, z, actions, steps):
        """The history's tokens (B, N, K, D) and N - 1 + steps actions to the next `steps` frames' tokens."""
        n = self.config.history
        if z.size(1) != n or actions.size(1) < n-1+steps:
            raise ValueError(f'{n} history frames and {n-1+steps} actions required')
        sequence, predicted = z, []
        for k in range(steps):
            nxt = self.predict(sequence[:, -n:], actions[:, k:k+n])[:, -1:]
            predicted.append(nxt)
            sequence = torch.cat((sequence, nxt), dim=1)
        return torch.cat(predicted, dim=1)


def slot_state(world, slots, positions):
    """The raw slot state (…, D + 2): the vector and the position over the frame's size."""
    return torch.cat((slots, positions/world.config.size), -1)


def steps_px(world, states, actions=None):
    """P42: each frame's last two steps of its slot's position in px, (B, T, K, 4), and whether each exists (B, T, K, 2):
    frames at a window's start lack them. P59 (`ego_steps`, `actions` (B, T, 2), frame t's action leading to t + 1):
    each step plus the robot's action at it, so it is the step relative to the ground."""
    u = states[..., -2:]*world.config.size
    d1 = torch.zeros_like(u)
    d1[:, 1:] = u[:, 1:]-u[:, :-1]
    d2 = torch.zeros_like(u)
    d2[:, 2:] = u[:, 1:-1]-u[:, :-2]
    if world.config.ego_steps and actions is not None:
        a = actions.float()[:, :, None]
        d1[:, 1:] = d1[:, 1:]+a[:, :-1]
        d2[:, 2:] = d2[:, 2:]+a[:, :-2]
    has = torch.zeros(u.shape[:-1]+(2,), device=u.device, dtype=u.dtype)
    has[:, 1:, :, 0], has[:, 2:, :, 1] = 1., 1.
    return torch.cat((d1, d2), -1), has


def self_flag_of(positions, masses, agent, px=3.):
    """P63 / P68c: the robot's own slot (..., K) bool: of the slots within `px` of the robot's known position (..., 2)
    (proprioception), the one with the largest mask. Empty slots park on the agent, so a distance rule alone flags
    several."""
    near = (positions-agent[..., None, :]).norm(dim=-1) < px
    best = torch.where(near, masses.float(), torch.full_like(masses.float(), -1.)).argmax(-1, keepdim=True)
    return torch.zeros_like(near).scatter_(-1, best, True) & near


INTERACTION_FEATURES, PRESENCE_FEATURES, REACH_PX, STEP_PX = 11, 7, 12., 3.
HORIZON_FEATURES, HORIZON_NEAR_PX, HORIZON_FAR_PX = 7, 16., 24.   # P94: full weight within 16 px, none beyond 24


def horizon_recurrence(world, x):
    """P94: a gated recurrent unit written out in Linear layers (no fused RNN kernel on this ROCm build), (N, S, F) to
    (N, S, H); step j sees inputs 1..j only."""
    h = x.new_zeros(x.shape[0], world.config.horizon_hidden)
    out = []
    for j in range(x.shape[1]):
        z, r = torch.sigmoid(world.horizon_gates(torch.cat((x[:, j], h), -1))).chunk(2, -1)
        h = (1-z)*h+z*torch.tanh(world.horizon_cand(torch.cat((x[:, j], r*h), -1)))
        out.append(h)
    return torch.stack(out, 1)


def horizon_inputs(prev, robot, own, plan, past=None, rel_step=None):
    """P94: the recurrence's inputs (…, S, K, 7) with the robot, and the same with no robot. `prev` (…, S, K, 2) px is each
    obstacle before the step, `robot` (…, S, 1, 2) px the robot after it, `own` (…, S, K, 2) px the obstacle's own step
    and `plan` (…, S, 2) the actions. P94d (`horizon_history`): also `past` (…, S, K, 4) px, the obstacle's last two
    observed steps (robot-independent: the same in both copies), and `rel_step` (…, S, K, 2) px, its last observed step
    relative to the robot's (robot-dependent: faded with the rest, 0 in the no-robot copy), 13 values in all."""
    rel = prev-robot
    dist = rel.norm(dim=-1, keepdim=True)
    w = ((HORIZON_FAR_PX-dist)/(HORIZON_FAR_PX-HORIZON_NEAR_PX)).clamp(0, 1)
    a = plan.float()[..., None, :].expand(*rel.shape[:-1], 2)/STEP_PX
    own = own/STEP_PX
    near = [rel/REACH_PX*w, (dist*w+HORIZON_FAR_PX*(1-w))/REACH_PX, a*w, own]
    far = [torch.zeros_like(rel), torch.full_like(dist, HORIZON_FAR_PX/REACH_PX), torch.zeros_like(a), own]
    if past is not None:
        near += [past/STEP_PX, rel_step/STEP_PX*w]
        far += [past/STEP_PX, torch.zeros_like(rel_step)]
    return torch.cat(near, -1), torch.cat(far, -1)


def horizon_past(world, states, me):
    """P94d: each slot's last two observed steps (…, T, K, 4) px at every frame of `states`, and its last step relative to
    the robot's (…, T, K, 2) px, detached."""
    steps, _ = steps_px(world, states)
    robot_step = (steps[..., :2]*me).sum(2, keepdim=True)
    return steps.detach(), (steps[..., :2]-robot_step).detach()


def horizon_first_response(world, states, step, response, actions, flag):
    """P94c: the recurrence's first step at every frame of a window (B, T, K, 2) px, for the one-step term only: the
    rollout's first-step inputs (each obstacle at t against the robot's predicted next position, its predictor step plus
    its head's; the action at t; the obstacle's own predicted step), detached. The one-step term then trains the
    response at all frames of every window, as it trained P79's head; nothing here is fed back into a rollout."""
    size = world.config.size
    me = flag.float()[:, None, :, None]                                                 # (B, 1, K, 1)
    pos, step = (states[..., -2:]*size).detach(), step.detach()
    robot = ((pos+step+response.detach())*me).sum(2, keepdim=True)                      # (B, T, 1, 2)
    past = horizon_past(world, states, me) if world.config.horizon_history else (None, None)
    near, far = horizon_inputs(pos, robot, step, actions, *past)
    b, t, k, f = near.shape
    run = lambda x: world.horizon_out(horizon_recurrence(world, x.reshape(b*t*k, 1, f))).reshape(b, t, k, 2)
    return (run(near)-run(far))*(1-me)*flag.any(-1).float()[:, None, None, None]


def horizon_response_of(world, history, rolled, plan, flag):
    """P94: each obstacle's response at every horizon (B, S, K, 2) px from the whole plan. `history` (B, N, K, D + 2) and
    `rolled` (B, S, K, D + 2) are the raw states before and after each step (the robot's slot rolled out by its head, the
    obstacles by the predictor alone), `plan` (B, S, 2) the actions. Step j's input: the obstacle's position before step j
    relative to the robot's after it (the toy's order: the robot moves, then the obstacles react) over the reach, that
    distance, the action, and the obstacle's own rolled-out step. The robot's part fades from full weight at 16 px to none
    at 24, where the input is exactly the no-robot one, so a plan that never comes within 24 px gives exactly 0, and so
    does any correction that does not depend on the robot. Inputs are detached: D trains only its own weights."""
    size = world.config.size
    me = flag.float()[:, None, :, None]                                                 # (B, 1, K, 1)
    pos = (rolled[..., -2:]*size).detach()                                              # (B, S, K, 2), after each step
    prev = torch.cat((history[:, -1:, :, -2:]*size, rolled[:, :-1, :, -2:]*size), 1).detach()
    past = (None, None)
    if world.config.horizon_history:             # P94d: the last observed steps at the moment, at every horizon
        steps, rel_step = horizon_past(world, history, me)
        past = (steps[:, -1:].expand(-1, pos.shape[1], -1, -1), rel_step[:, -1:].expand(-1, pos.shape[1], -1, -1))
    near, far = horizon_inputs(prev, (pos*me).sum(2, keepdim=True), pos-prev, plan, *past)
    b, s, k, f = near.shape

    def run(x):
        y = world.horizon_out(horizon_recurrence(world, x.permute(0, 2, 1, 3).reshape(b*k, s, f)))
        return y.reshape(b, k, s, 2).permute(0, 2, 1, 3)
    d = (run(near)-run(far)).cumsum(1)*(1-me)*flag.any(-1).float()[:, None, None, None]
    ablation = getattr(world, 'obstacle_response', True)
    if ablation is False:                        # after P86's ablation: no obstacle response
        d = d*0
    elif ablation == 'mean':                     # P89c: each obstacle's response its mean over the task's candidates
        g = world.response_group
        assert d.shape[0] % g == 0, (d.shape, g)
        d = d.unflatten(0, (-1, g)).mean(1, keepdim=True).expand(-1, g, *d.shape[1:]).flatten(0, 1)
    return d


def presence_response(world, states, step, response, flag):
    """P87: the response (B, T, K, 2) px with each obstacle's part from where the robot will be. `step` (B, T, K, 2) is
    the predictor's position step in px and `response` P79's head's (`interaction_response`); the robot's slot keeps
    that head's part, and its next position, pos + step + response, is detached: an input to the obstacles' reaction
    (the ego's state as an intervention, Tang et al. 2022), not something their errors move. Each other slot gets
    phi(its position relative to that next position over the reach (2), that distance (1), its own last two steps (4),
    steps over the robot's top speed), zero wherever no slot is flagged as the robot. No minus phi at rest: standing
    beside an obstacle is a reason for it to move. P88 (`presence_radius` R px): phi(rel) - phi(rel scaled to the edge),
    within R only, so an offset that does not depend on where the robot is cancels, and beyond R there is none."""
    pos = states[..., -2:]*world.config.size                                            # (B, T, K, 2)
    steps, _ = steps_px(world, states)                                                  # (B, T, K, 4)
    me = flag.float()[:, None, :, None]                                                 # (B, 1, K, 1)
    robot_next = ((pos+step+response)*me).sum(2, keepdim=True).detach()                 # (B, T, 1, 2)
    rel = (pos-robot_next)/REACH_PX
    dist, own = rel.norm(dim=-1, keepdim=True), steps/STEP_PX
    phi = world.presence(torch.cat((rel, dist, own), -1))
    if world.config.presence_radius:             # P88: the shifted-force cutoff
        edge = world.config.presence_radius/REACH_PX
        at_edge = world.presence(torch.cat((rel*edge/dist.clamp_min(1e-6), torch.full_like(dist, edge), own), -1))
        phi = (phi-at_edge)*(dist < edge).float()
    gate = (1-me)*flag.any(-1).float()[:, None, None, None]
    return response*me+phi*gate


def interaction_response(world, states, actions, flag, latent=None):
    """P71: each slot's response to the robot's action, (B, T, K, 2) px: h(features with the action) - h(features with no
    action), zero for the robot's own slot (except with `action_blind`, P79) and wherever no slot is flagged as the
    robot. Features per slot: its position
    relative to the robot over the reach (2) and its distance (1); its last step relative to the robot's (2); the
    robot's action (2); its own last two steps (4); steps over the robot's top speed."""
    size = world.config.size
    pos = states[..., -2:]*size                                                         # (B, T, K, 2)
    steps, _ = steps_px(world, states)                                                  # (B, T, K, 4): last two steps
    me = flag.float()[:, None, :, None]                                                 # (B, 1, K, 1)
    robot = (pos*me).sum(2, keepdim=True)
    robot_step = (steps[..., :2]*me).sum(2, keepdim=True)
    rel = (pos-robot)/REACH_PX
    base = torch.cat((rel, rel.norm(dim=-1, keepdim=True), (steps[..., :2]-robot_step)/STEP_PX), -1)
    a = actions.float()[:, :, None].expand(-1, -1, pos.shape[2], -1)/STEP_PX
    own = steps/STEP_PX

    memory = () if latent is None else (latent,)       # P73: (B, T, K, latent), the slot's history as the predictor read it

    def h(act):
        return world.response(torch.cat((base, act, own)+memory, -1))
    gate = (1 if world.config.action_blind else 1-me)*flag.any(-1).float()[:, None, None, None]
    modes = world.config.interaction_modes
    if not modes:
        return (h(a)-h(torch.zeros_like(a)))*gate
    r = (h(a)-h(torch.zeros_like(a))).unflatten(-1, (modes, 2))*gate[..., None]          # (B, T, K, M, 2)
    if world.config.action_blind:                # P81: the robot's own step is not split into kinds: mode 0 for all
        r = torch.where(me[..., None] > 0, r[..., :1, :].expand_as(r), r)
    logits = world.mode_logits(torch.cat((base, own), -1))                               # (B, T, K, M)
    world.last_mode_logits = logits
    mode = getattr(world, 'mode', None)
    if mode is None:                             # P77: the expected response, for forecasts and planning
        return (logits.softmax(-1)[..., None]*r).sum(-2)
    return r[..., mode, :]


def heading_offsets(actions):
    """P108: each window frame's heading relative to its last frame (B, T) rad, and the heading of the frame after each
    (B, T), from the commands' turns (B, T, 3), frame t's leading to t + 1, positive right."""
    turn = actions.float()[..., 2]
    rest = turn[:, :-1].flip(1).cumsum(1).flip(1)                                     # the turns from t to the last
    psi = torch.cat((-rest, torch.zeros_like(turn[:, :1])), 1)
    return psi, psi+turn


def to_heading(world, states, psi, gain=None):
    """P108: raw states (B, T, K, D + 2), their column as a heading-fixed coordinate in px at the view's centre:
    c + F (atan((x - c) / F) + psi), psi (B, T) each frame's heading relative to the reference; `gain` (B, K) scales it
    per slot (P109)."""
    size, f = world.config.size, world.config.camera_focal
    x = states[..., -2]*size-size/2
    turn = psi[..., None] if gain is None else psi[..., None]*gain[:, None]
    u = f*(torch.atan(x/f)+turn)+size/2
    return torch.cat((states[..., :-2], (u/size)[..., None], states[..., -1:]), -1)


def from_heading(world, states, psi, gain=None):
    """P108: the inverse of `to_heading`, the angle off the view's axis held within 0.9 rad: the view spans 0.68 either
    side, so a prediction further out carries nothing and would only make outliers through tan."""
    size, f = world.config.size, world.config.camera_focal
    turn = psi[..., None] if gain is None else psi[..., None]*gain[:, None]
    angle = ((states[..., -2]*size-size/2)/f-turn).clamp(-.9, .9)
    x = size/2+f*torch.tan(angle)
    return torch.cat((states[..., :-2], (x/size)[..., None], states[..., -1:]), -1)


def trajectory_of(world, states, plan):
    """P106: each slot's displacement from the history's last frame at each of the plan's horizons, (B, H, K, 2) px, open
    loop: from the slot's state there (its vector, its place over the frame's size, its last two steps over STEP_PX and
    whether they exist) and the plan's commands (B, H, A) over their ranges, a GRU over the plan whose increments add
    up. It never reads a predicted step."""
    d = world.config.slot_dim
    steps, has = steps_px(world, states)
    last = states[:, -1]
    x = torch.cat((last, steps[:, -1]/STEP_PX, has[:, -1]), -1)                       # (B, K, D + 8)
    b, k = x.shape[:2]
    enc = world.trajectory_in(x).reshape(b*k, -1)
    a = (plan.float()/world.plan_scales)[:, None].expand(-1, k, -1, -1).reshape(b*k, plan.shape[1], -1)
    total, out, hid, cut = torch.zeros(b*k, 2, device=x.device, dtype=x.dtype), [], enc, world.config.trajectory_detach
    for h in range(plan.shape[1]):
        if cut:                                          # P107: only this horizon's increment learns from its loss
            hid = world.trajectory_cell(torch.cat((enc, a[:, h]), -1), hid.detach() if h else hid)
            total = total.detach()+world.trajectory_out(hid)
        else:
            hid = world.trajectory_cell(a[:, h], hid)
            total = total+world.trajectory_out(hid)
        out.append(total)
    return torch.stack(out, 1).reshape(b, k, plan.shape[1], 2).transpose(1, 2)


def command_response(world, states, actions):
    """P105: each slot's response to its frame's command, (B, T, K, 2) px: h(x, a) - h(x, 0), x being the slot's place
    in view over the frame's size (2), its last two steps over STEP_PX (4) and whether they exist (2), a the command over
    its range. Zero with no command, so the predictor alone carries every other motion."""
    steps, has = steps_px(world, states)
    base = torch.cat((states[..., -2:], steps/STEP_PX, has), -1)
    a = (actions.float()/world.command_scales)[:, :, None].expand(-1, -1, states.shape[2], -1)
    return world.command_head(torch.cat((base, a), -1))-world.command_head(torch.cat((base, torch.zeros_like(a)), -1))


def predict_state(world, states, actions, extra=None, flag=None, horizon_first=False, scene=None):
    """Raw slot states (B, T, K, D + 2) and actions (B, T, 2) to the next states at every position, residual. With
    `relative` (P42) the inputs add the last two steps in px and the position step comes out in px. `horizon_first`
    (P94c, the one-step term only): with `horizon_response`, the obstacles also get the recurrence's first step. With
    `scene_tokens` (P102) the scene's features (B, T, S, F) join the slots in the predictor, and the return is the pair
    (next states, next scene)."""
    joint = world.config.scene_tokens
    if joint and scene is None:
        raise ValueError('a world model with scene tokens needs the scene')
    framed = world.config.heading_frame
    if framed:                                   # P108: predict in the heading-fixed frame of the window's last frame
        psi, psi_next = heading_offsets(actions)
        gain = torch.sigmoid(world.heading_gate(states[:, -1, :, :world.config.slot_dim]))[..., 0] \
            if world.config.heading_gate else None                                     # P109: (B, K)
        states = to_heading(world, states, psi, gain)
    x = states
    if world.config.relative:
        x = torch.cat((states, *steps_px(world, states, actions)), -1)
    if world.config.position_fourier:            # P49: sin and cos of the position at Q3's frequencies
        phase = (states[..., -2:]*2-1)[..., None]*world.scales
        x = torch.cat((x, phase.sin().flatten(-2), phase.cos().flatten(-2)), -1)
    if world.config.robot_relative:              # P61: (B, T, K, 2), the slot's position relative to the robot
        x = torch.cat((x, extra), -1)
    if world.config.self_flag:                   # P63: (B, K), 1 for the slot on the robot, the same at every frame
        x = torch.cat((x, flag.float()[:, None, :, None].expand(*x.shape[:3], 1)), -1)
    if world.config.action_per_token:            # P99c: (B, T, A), frame t's action beside every slot's own inputs
        x = torch.cat((x, actions.float()[:, :, None].expand(-1, -1, x.shape[2], -1)), -1)
    blind = world.config.interaction and world.config.action_blind     # P79: the action only through the head
    tokens = world.state_in(x)
    k = tokens.shape[2]
    if joint:                                    # P102: the scene's tokens after the slots, one predictor over both
        tokens = torch.cat((tokens, world.scene_in(scene)), 2)
    latent = world.predictor(tokens, world.action_encoder(torch.zeros_like(actions) if blind else actions))
    if joint:
        scene_next = scene+world.scene_out(latent[:, :, k:])
        latent = latent[:, :, :k]
    step = world.state_out(latent)
    if world.config.command_head:                # P105: in px, as `relative` gives the position step
        step = torch.cat((step[..., :-2], step[..., -2:]+command_response(world, states, actions)), -1)
    if world.config.interaction:                 # P71: the response, in px (`relative` gives the position step in px)
        response = interaction_response(world, states, actions, flag,
                                        latent if world.config.interaction_memory else None)
        if world.config.presence:                # P87: obstacles from the robot's next position, not its action
            response = presence_response(world, states, step[..., -2:], response, flag)
        if world.config.horizon_response:        # P94: the obstacles' response comes per horizon, in the rollout
            response = response*flag.float()[:, None, :, None]
            if horizon_first:                    # P94c: the one-step term trains the recurrence's first step
                response = response+horizon_first_response(world, states, step[..., -2:], response, actions, flag)
        ablation = getattr(world, 'obstacle_response', True)
        if ablation is False:                    # after P86 (an ablation): the head's part on the robot only
            response = response*flag.float()[:, None, :, None]
        elif ablation == 'mean':                 # P89c: each obstacle's response is its mean over a group of rows (the
            g = world.response_group             # planner's candidates for one task), the robot's kept per row
            assert response.shape[0] % g == 0, (response.shape, g)
            mean = response.unflatten(0, (-1, g)).mean(1, keepdim=True).expand(-1, g, *response.shape[1:]).flatten(0, 1)
            robot = flag.float()[:, None, :, None]
            response = response*robot+mean*(1-robot)
        part = getattr(world, 'train_part', 'both')  # P71c: 'base' trains all but the head; 'head' trains the head alone
        if part == 'base':
            response = response.detach()
        elif part == 'head':
            step = step.detach()
        step = torch.cat((step[..., :-2], step[..., -2:]+response), -1)
    if world.config.relative:
        step = torch.cat((step[..., :-2], step[..., -2:]/world.config.size), -1)
    if framed:                                   # P108: back to the view, with the predicted step's turn
        return from_heading(world, states+step, psi_next, gain)
    return (states+step, scene_next) if joint else states+step


def rollout_state(world, states, actions, steps, flag=None, scene=None, return_scene=False, detach=False):
    """The history's raw states (B, N, K, D + 2) and N - 1 + steps actions to the next `steps` states, each fed back.
    With `scene_tokens` (P102) the history's scene (B, N, S, F) is rolled out beside them and fed back too; it is
    returned as well with `return_scene`. `detach` (P103b): the fed-back predictions carry no gradient."""
    n = world.config.history
    joint = world.config.scene_tokens
    sequence, predicted, view, seen = states, [], scene, []
    for k in range(steps):
        if joint:
            nxt, nxt_view = predict_state(world, sequence[:, -n:], actions[:, k:k+n], flag=flag, scene=view[:, -n:])
            nxt, nxt_view = nxt[:, -1:], nxt_view[:, -1:]
            seen.append(nxt_view)
            view = torch.cat((view, nxt_view), dim=1)
        else:
            nxt = predict_state(world, sequence[:, -n:], actions[:, k:k+n], flag=flag)[:, -1:]
        predicted.append(nxt)
        sequence = torch.cat((sequence, nxt.detach() if detach else nxt), dim=1)
        if joint and detach:
            view = torch.cat((view[:, :-1], view[:, -1:].detach()), dim=1)
    rolled = torch.cat(predicted, dim=1)
    if joint and return_scene:
        return rolled, torch.cat(seen, dim=1)
    if world.config.trajectory_head:             # P106: the positions open loop from the history's last frame
        d = trajectory_of(world, states, actions[:, n-1:n-1+steps])
        rolled = torch.cat((rolled[..., :-2], states[:, -1:, :, -2:]+d/world.config.size), -1)
    if world.config.horizon_response and flag is not None:   # P94: added per horizon, never fed back
        plan = actions[:, n-1:n-1+steps]
        assert plan.shape[1] == steps, (actions.shape, n, steps)
        d = horizon_response_of(world, states, rolled, plan, flag)
        rolled = torch.cat((rolled[..., :-2], rolled[..., -2:]+d/world.config.size), -1)
    return rolled


def raw_world_losses(world, slots, positions, mass, actions, rollout_steps, flag=None, loss=None, scene=None, noise=0.):
    """SlotFormer's way on the raw slot states: teacher-forced (`pred`) and rolled out (`rollout`) against the slots'
    own states, the vector and the position each scaled by its own spread (P39's latent loss), each slot weighted by
    the mass it holds; `world` = pred + rollout. The targets carry no gradient. With `scene_tokens` (P102), the
    window's standardised scene features (B, n + rollout_steps, S, F) roll out beside the slots, and their own L1 terms
    (`scene_pred`, `scene_rollout`, P100a's) are added to `world`."""
    if world.config.scene_tokens:
        return joint_world_losses(world, slots, positions, mass, actions, rollout_steps, scene, loss)
    # P111: `noise` px of independent Gaussian noise on every input frame's positions, the targets true (learned
    # simulators' noise injection, Sanchez-Gonzalez et al. 2020): the model learns to correct a slightly wrong history
    n, d = world.config.history, world.config.slot_dim
    s = slot_state(world, slots, positions)
    target, w = s.detach(), mass.detach()
    sized = world.config.size_channel
    dv = d-1 if sized else d                             # P114a: the vector's own channels, the size apart
    spread_v = target[..., :dv].var()+1e-8 if dv else None
    spread_s = target[..., dv:d].var()+1e-8 if sized else None
    spread_p = target[..., d:].var()+1e-8
    if world.config.step_scale:                          # P72: the spread of one step's motion, mass-weighted
        moved = target[:, 1:, :, d:]-target[:, :-1, :, d:]
        keep = (w[:, 1:] > 0) & (w[:, :-1] > 0)
        spread_p = moved[keep].var()+1e-8 if keep.any() else spread_p

    def error(a, b, m):
        if (loss or world.config.loss) == 'l1':          # P41: absolute error over each part's own spread (its std)
            e = ((a[..., :dv]-b[..., :dv]).abs().mean(-1)/spread_v.sqrt() if dv else 0.) \
                + (a[..., d:]-b[..., d:]).abs().mean(-1)/spread_p.sqrt() \
                + ((a[..., dv:d]-b[..., dv:d]).abs().mean(-1)/spread_s.sqrt() if sized else 0.)
        else:
            e = ((a[..., :dv]-b[..., :dv]).square().mean(-1)/spread_v if dv else 0.) \
                + (a[..., d:]-b[..., d:]).square().mean(-1)/spread_p \
                + ((a[..., dv:d]-b[..., dv:d]).square().mean(-1)/spread_s if sized else 0.)
        return (e*m).sum()/(m.sum()+1e-8)

    inp = s
    if noise:                                            # P111: the inputs only; `target` was taken clean above
        inp = torch.cat((s[..., :-2], s[..., -2:]+torch.randn_like(s[..., -2:])*noise/world.config.size), -1)
    pred = predict_state(world, inp[:, :n], actions[:, :n], flag=flag, horizon_first=True)   # P94c: no-op unless horizon_response
    terms = dict(pred=error(pred, target[:, 1:n+1], w[:, 1:n+1]))
    if rollout_steps:
        rolled = rollout_state(world, inp[:, :n], actions, rollout_steps, flag=flag, detach=world.config.rollout_detach)
        terms['rollout'] = error(rolled, target[:, n:n+rollout_steps], w[:, n:n+rollout_steps])
    else:                                                # P103: teacher-forced one step only, the rollout term off
        terms['rollout'] = torch.zeros_like(terms['pred'])
    terms['world'] = terms['pred']+terms['rollout']
    if world.config.inverse_weight:                      # P99e: the action from the forecast's steps alone
        held = (w[:, :n] > 0) & (w[:, 1:n+1] > 0)
        steps = (pred[..., d:]-s[:, :n, :, d:])*world.config.size
        act = actions[:, :n].float()
        scale = act.flatten(0, 1).std(0)+1e-6            # each action part over its own spread
        terms['inverse'] = ((inverse_actions(world, s[:, :n, :, d:], steps, held)-act)/scale).pow(2).mean()
        terms['world'] = terms['world']+world.config.inverse_weight*terms['inverse']
    return terms


def joint_world_losses(world, slots, positions, mass, actions, rollout_steps, scene, loss=None):
    """P102: `raw_world_losses` with the scene stream beside the slots. The slots' terms are exactly
    `raw_world_losses`'s; the scene's are P100a's L1 on the standardised features, teacher-forced and rolled out."""
    if scene is None:
        raise ValueError('a world model with scene tokens needs the scene')
    n, d = world.config.history, world.config.slot_dim
    s = slot_state(world, slots, positions)
    target, w, view = s.detach(), mass.detach(), scene.detach()
    spread_v = target[..., :d].var()+1e-8
    spread_p = target[..., d:].var()+1e-8
    if world.config.step_scale:                          # P72: the spread of one step's motion, mass-weighted
        moved = target[:, 1:, :, d:]-target[:, :-1, :, d:]
        keep = (w[:, 1:] > 0) & (w[:, :-1] > 0)
        spread_p = moved[keep].var()+1e-8 if keep.any() else spread_p

    def error(a, b, m):
        if (loss or world.config.loss) == 'l1':
            e = (a[..., :d]-b[..., :d]).abs().mean(-1)/spread_v.sqrt()+(a[..., d:]-b[..., d:]).abs().mean(-1)/spread_p.sqrt()
        else:
            e = (a[..., :d]-b[..., :d]).square().mean(-1)/spread_v+(a[..., d:]-b[..., d:]).square().mean(-1)/spread_p
        return (e*m).sum()/(m.sum()+1e-8)

    pred, pred_view = predict_state(world, s[:, :n], actions[:, :n], scene=scene[:, :n])
    rolled, rolled_view = rollout_state(world, s[:, :n], actions, rollout_steps, scene=scene[:, :n], return_scene=True)
    terms = dict(pred=error(pred, target[:, 1:n+1], w[:, 1:n+1]),
                 rollout=error(rolled, target[:, n:n+rollout_steps], w[:, n:n+rollout_steps]),
                 scene_pred=(pred_view-view[:, 1:n+1]).abs().mean(),
                 scene_rollout=(rolled_view-view[:, n:n+rollout_steps]).abs().mean())
    terms['world'] = terms['pred']+terms['rollout']+terms['scene_pred']+terms['scene_rollout']
    return terms


def inverse_actions(world, positions, steps, held):
    """P99e: each frame's action (B, T, A) recovered from its slots' positions over the frame's size (B, T, K, 2), their
    next steps in px (B, T, K, 2) and whether each holds something at both frames (B, T, K): a per-slot MLP averaged
    over the slots that hold something, then an MLP, so slot order does not matter and empty slots do not count."""
    x = torch.cat((positions, steps/STEP_PX, held[..., None].float()), -1)
    keep = held[..., None].float()
    pooled = (world.inverse_phi(x)*keep).sum(-2)/(keep.sum(-2)+1e-6)
    return world.inverse_rho(pooled)


def mixture_world_losses(world, slots, positions, mass, actions, rollout_steps, flag=None):
    """P77: `raw_world_losses` winner-takes-all over the head's modes (Rupprecht et al. 2017, multiple hypotheses).
    Each mode is rolled out with every slot taking it throughout the window (a kind holds), each slot's error over the
    window is read per mode, and the slot counts its best mode's error. The modes' probabilities learn which mode won
    (cross-entropy at the history's frames), off the robot's own slot."""
    n, d, modes = world.config.history, world.config.slot_dim, world.config.interaction_modes
    s = slot_state(world, slots, positions)
    target, w = s.detach(), mass.detach()
    spread_v = target[..., :d].var()+1e-8
    spread_p = target[..., d:].var()+1e-8
    if world.config.step_scale:
        moved = target[:, 1:, :, d:]-target[:, :-1, :, d:]
        keep = (w[:, 1:] > 0) & (w[:, :-1] > 0)
        spread_p = moved[keep].var()+1e-8 if keep.any() else spread_p

    def per_slot(a, b, m):                          # (B, T, K) errors to (B, K), mass-weighted over the window
        e = (a[..., :d]-b[..., :d]).abs().mean(-1)/spread_v.sqrt()+(a[..., d:]-b[..., d:]).abs().mean(-1)/spread_p.sqrt()
        return (e*m).sum(1)/(m.sum(1)+1e-8)

    errors = []
    for mode in range(modes):
        world.mode = mode
        pred = predict_state(world, s[:, :n], actions[:, :n], flag=flag)
        rolled = rollout_state(world, s[:, :n], actions, rollout_steps, flag=flag)
        errors.append(torch.stack((per_slot(pred, target[:, 1:n+1], w[:, 1:n+1]),
                                   per_slot(rolled, target[:, n:n+rollout_steps], w[:, n:n+rollout_steps])), -1))
    world.mode = None
    errors = torch.stack(errors, -2)                                                     # (B, K, M, 2)
    total = errors.sum(-1)
    best = total.argmin(-1)                                                              # (B, K)
    chosen = errors.gather(-2, best[..., None, None].expand(-1, -1, 1, 2)).squeeze(-2)   # (B, K, 2)
    slot_w = w.sum(1)
    terms = dict(pred=(chosen[..., 0]*slot_w).sum()/(slot_w.sum()+1e-8),
                 rollout=(chosen[..., 1]*slot_w).sum()/(slot_w.sum()+1e-8))
    interaction_response(world, s[:, :n], actions[:, :n], flag)                          # the history's logits
    logits = world.last_mode_logits                                                      # (B, n, K, M)
    off = (~flag).float() if flag is not None else torch.ones_like(best, dtype=torch.float)
    ce = nn.functional.cross_entropy(logits.flatten(0, 2), best[:, None].expand(-1, n, -1).flatten(), reduction='none')
    cw = (off[:, None]*(w[:, :n] > 0).float()).flatten()
    terms['modes'] = (ce*cw).sum()/(cw.sum()+1e-8)
    terms['world'] = terms['pred']+terms['rollout']+.1*terms['modes']
    return terms


def world_losses(world, slots, positions, mass, actions, sigreg, lam, rollout_steps, generator=None,
                 position_weight=0., position_by_spread=False):
    """Q3's objective on slot tokens over a window of T >= history + rollout_steps frames: `pred` (teacher-forced over
    the history), `rollout` (the next `rollout_steps` frames rolled out), each slot's squared error weighted by the
    mass it holds in the target frame; `sigreg` on every token; `world` = pred + rollout + lam x sigreg. `head`: the
    position probe on detached tokens, its error over the frame size, mass-weighted. actions (B, T - 1, 2)."""
    n = world.config.history
    z = world.tokens(slots, positions, mass)
    w = mass.detach()

    def weighted(a, b, m):
        return ((a-b).square().mean(-1)*m).sum()/(m.sum()+1e-8)

    pred = world.predict(z[:, :n], actions[:, :n])
    rolled = world.rollout(z[:, :n], actions, rollout_steps)
    terms = dict(pred=weighted(pred, z[:, 1:n+1], w[:, 1:n+1]),
                 rollout=weighted(rolled, z[:, n:n+rollout_steps], w[:, n:n+rollout_steps]),
                 sigreg=sigreg(z.float().flatten(1, 2).transpose(0, 1), generator))
    terms['world'] = terms['pred']+terms['rollout']+lam*terms['sigreg']
    if position_weight:                  # P40b: the slots' own (future) positions read from real and predicted tokens
        own = positions.detach()
        # the frame's size (P40b-c), or (`position_by_spread`) the positions' own spread, as P39's latent loss: the
        # frame's size under-weighted position about 12 times (64 px against about 18 px)
        size = (own.var()+1e-8).sqrt() if position_by_spread else world.config.size
        terms['position'] = (weighted(world.place(z)/size, own/size, w)
                             + weighted(world.place(pred)/size, own[:, 1:n+1]/size, w[:, 1:n+1])
                             + weighted(world.place(rolled)/size, own[:, n:n+rollout_steps]/size,
                                        w[:, n:n+rollout_steps]))/3
        terms['world'] = terms['world']+position_weight*terms['position']
    guess = world.head(z.detach())
    terms['head'] = weighted(guess/world.config.size, positions.detach()/world.config.size, w)
    return terms



class WorldPrior:
    """P45 (docs/REVIEW_2026-11-20_overnight.md, route 2): a JEPA world model as the slot tracker's motion prior. Installed
    on the slot model's Carry (its forward replaced in place, so its parameters and saved names are unchanged): the Carry
    still updates each slot's vector, but once `history` corrected slot states are known, each slot's forecast position
    (before slot attention corrects it) is the world model's one-step forecast. The world model is frozen and reads
    detached states: it shapes the slots through its forecasts only, never by gradients into them. The slot model calls
    `carry.reset()` at each fresh start."""

    def __init__(self, carry, world):
        self.inner, self.world, self.buffer, self.on = carry.forward, world, [], True
        for q in world.parameters():
            q.requires_grad_(False)
        carry.forward, carry.reset = self.forward, self.reset

    def reset(self):
        self.buffer = []

    def forward(self, slots, positions, action):
        out_slots, out_positions = self.inner(slots, positions, action)
        world = self.world
        self.buffer = (self.buffer+[(slots.detach(), positions.detach(), action.detach())])[-world.config.history:]
        if self.on and len(self.buffer) == world.config.history:
            states = torch.stack([slot_state(world, s, p) for s, p, _ in self.buffer], 1)
            acts = torch.stack([a for _, _, a in self.buffer], 1)
            with torch.no_grad():
                out_positions = predict_state(world, states, acts)[:, -1, :, -2:]*world.config.size
        return out_slots, out_positions

"""P38 (docs/dynamic/PLAN.md P38): learned slots carried by the world model, for scenes with any number of objects.

P37's detector learned where identical obstacles are, but hand rules still made objects of its mask (a peak threshold,
local maxima, at most 6), followed them (the nearest within 5 px), held a lost one, and found the agent by its colour.
Here slots do all of that, and nothing is told how many objects there are: `slots` is a ceiling.

- **Encoder** (`encoder`): P30's five 3 x 3 convolutions at full resolution to `dim` features a pixel, plus Slot
  Attention's position embedding (a linear map of each pixel's [x, y, 1 - x, 1 - y]), then a LayerNorm and an MLP.
- **Slots with a position** (`PositionalSlotAttention`, after Invariant Slot Attention, Biza et al., ICML 2023, for
  translation): each slot is a vector and a position in pixels.
  - Each pixel's attention is a softmax over the slots and one learned "nothing" query, which is neither carried nor
    counted; a slot's logit is its query against the pixel's key plus a learned function of the pixel's distance from
    the slot's position (`profile`: piecewise linear over 0-`reach` px). It starts as -d^2 / (2 x `profile_init_px`^2)
    (P38's amendment: from a flat start every slot's first attention was the same, and all 8 fell on one point).
    The PLAN's relative position encoding in the keys is replaced by this profile, which costs K x N, not K x N x D.
  - A slot's position is the attention-weighted mean of the pixel centres: a centre of mass, with no threshold. Its
    vector is updated by a GRU and a residual MLP.
- **Carried** (`Carry`): each later frame's slots start from the last frame's through a transformer block over the
  slots, conditioned on the frame's action by AdaLN-zero (`models.lewm.ConditionalBlock`, on the math attention
  kernel, P23's trap). It predicts each slot's new vector and its step; the new position is the old plus the step.
- **A window's first slots** are drawn from a learned Gaussian, at positions uniform over the frame (Slot Attention's;
  a generator makes them repeat).
- **Each slot's mask** (`MaskDecoder`, the PLAN's): decoded from the slot's vector over each pixel's offset from the
  slot's position (an MLP of 2 hidden layers of `decoder_hidden`), a softmax over the slots and a fixed "nothing" logit
  of 0. Since the mask comes from the slot alone, the slot has to hold where its object is and its shape. Run in
  blocks of at most `ROWS` rows (K x N a frame).
  `masks='attention'` takes the slot attention itself, as the first smokes did: the rebuilding then sees only the
  masks' sum, and nothing asks the slots to divide the objects (the third smoke: every slot held an even share of
  every disc).
- **Rebuilding** (`rebuild`, P37's): M is the slots' masks summed (one minus the nothing's), and frame t is rebuilt
  from the window's first frame s: F <- (1 - M_s)(1 - M_t) F_s + M_t F_t, then P37's decoder. Every pixel of M gets a
  gradient, and only what changed needs a slot.
- **Both directions** (`rebuild(..., reverse=True)`, P38f): frame 0 is also rebuilt from each later frame, so each
  frame's masks must cover its own objects (P38e's first-frame masks vanished, and the carried masks covered both).
- **All-or-nothing masks** (`hard_masks`, P38b): the rebuilding uses M rounded at 0.5, so each pixel comes wholly from
  frame s or frame t, and the gradient reaches the soft M as if unrounded (straight-through). P38 round 2's soft masks
  held about 0.3 of each disc, the feature map making up the scale.
- **A decoder that sees each pixel alone** (`decoder_kernel=1`, P38b round 2): P37's 3 x 3 decoder painted a whole
  disc from a marked part, so the mask cost shrank the masks to markers. With 1 x 1 convolutions, an unmarked pixel
  has only frame s's features and cannot be rebuilt.
- **Exclusive assignment** (`assignment='mesh'`, P38g; Zhang et al., "Unlocking Slot Attention by Changing Optimal
  Transport Costs", ICML 2023, and their code, github.com/davzha/MESH): each frame's attention is a transport plan
  between the pixels' masses and the columns' capacities (the nothing's and each slot's, learned as MESH's: MLPs and a
  softmax scaled to the number of columns), by Sinkhorn, after MESH's steps down the plan's entropy from tiny noise,
  which break ties between alike slots. Each pixel's shares of the plan are the attention, as before. P38c-P38f's
  softmax at each pixel shared discs softly, merged them and left spare slots alike: slot attention's lack of
  tie-breaking on identical inputs, which the paper names.
- **Moving layers** (`rebuild='move'`, P38h, option B of docs/REVIEW_2026-11-19.md): frame t is rebuilt by moving
  each slot's share of frame s, with s's features under it, by the slot's own displacement, in place of pasting frame
  t's features inside the masks. What moves together must then share a slot ("common fate"): in P38g a slot of one
  disc's capacity often held parts of two.
- **Competition-modulated aggregation** (`cma_alpha`, P38l; Dual-State Slot Attention, arXiv 2606.12601): each slot's
  renormalised weights are multiplied by its raw share to the power alpha (0.5), not renormalised again, for its
  vector's update and its position's step. Renormalisation let a slot holding almost nothing move all the way onto
  an object (P38h's duplicates: 2.3 slots an object); now weak slots make weak updates. With `cma_in_frame` (round
  2), the damped position is kept inside the image and each slot's scale is its attention's spread about its own
  centre of mass, as both were before CMA: round 1's positions, no longer corrected to a centre each frame, ran out of
  the frame (2.5 x 10^8 px by frame 59).
- No labels, no colours and no count. Float32 throughout (P23: bf16 autocast in slot attention gave illegal memory
  accesses on this ROCm build); the LayerNorms are `models.norm`'s (affine gradients are wrong in this torch build's).
- **Per-pixel linear layers run in blocks of at most `ROWS` rows** (`by_rows`): on this build (torch 2.12, ROCm 7.2) a
  linear layer with 64 outputs over more than 2^19 rows returns wrong rows, from the first on (P38's smoke: 144 frames
  of 4,096 pixels made 131,072 of 589,824 rows wrong; 2^19 rows and 128 outputs are right).
"""
import math
from dataclasses import asdict, dataclass

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from go2nav.models.keypoints import conv
from go2nav.models.lewm import ConditionalBlock
from go2nav.models.norm import LayerNorm

MAX_ACTION = 3.
ROWS = 2**18


def by_rows(f, x, rows=ROWS):
    """f over x (N, ..., D) in blocks along N of at most `rows` rows (everything but the last dimension)."""
    per = max(1, rows//max(1, x[0, ..., 0].numel()))
    return f(x) if len(x) <= per else torch.cat([f(x[i:i+per]) for i in range(0, len(x), per)])


@dataclass(frozen=True)
class SlotConfig:
    slots: int = 8               # a ceiling, not a count
    dim: int = 64
    width: int = 32              # the encoder's first convolutions (P30's)
    features: int = 32           # the rebuilding's feature map (P37's)
    hidden: int = 128            # slot attention's residual MLP
    first_iterations: int = 3
    iterations: int = 1
    reach: float = 32.           # px: the distance profile's extent (flat beyond)
    knots: int = 65
    profile_init_px: float = 8.  # the profile starts as -d^2 / (2 s^2); 0: flat (the first smokes)
    masks: str = 'decoded'       # 'decoded' (the PLAN's) or 'attention' (the first smokes)
    decoder_hidden: int = 64
    offset_px: float = 8.        # the decoder's offsets are in units of this
    hard_masks: bool = False     # P38b: the rebuilding's masks rounded at 0.5, straight-through
    decoder_kernel: int = 3      # P38b round 2: 1, a decoder that sees each pixel alone
    scale_locality: bool = False # P38e: the profile read on distance over each slot's own spread
    scale_reach: float = 8.      # P38e: the profile's extent in scales (flat beyond); it starts as -u^2 / 2
    scale_init_px: float = 8.    # P38e: a window's first scales, so the start equals P38c's -d^2 / (2 x 8^2)
    scale_min_px: float = .5     # P38e: half a pixel, the image's resolution
    assignment: str = 'softmax'  # P38g: 'mesh', each frame's attention a transport plan made near-exclusive (MESH)
    mesh_lr: float = 8.          # P38g: MESH's reference settings (davzha/MESH, config/model/slot_attention/mesh.yaml)
    mesh_steps: int = 4
    sinkhorn_steps: int = 5
    mesh_noise: float = 1e-3
    rebuild: str = 'paste'       # P38h: 'move', each slot's layer of frame s moved by its own displacement (B)
    cma_alpha: float = 0.        # P38l: competition-modulated aggregation's power (Dual-State Slot Attention's 0.5)
    cma_in_frame: bool = False   # P38l round 2: CMA's damped position kept inside the image, scales about the centre
    state_size: float = 0.       # P39: each slot vector rescaled to this root-mean-square after every update (0: off)
    background_motion: bool = False  # P43c: the moving layers' background moves too, by a global shift found by matching
                                     # frame s's features to frame t's (the egocentric toy: the view moves with the agent)
    background_reach: int = 6    # P43c: px, the largest background shift searched each way
    drop_entering: bool = False  # P53: with a moving background, what frame s cannot supply (outside its moved frame: the
                                 # strip entering the view) is dropped from the rebuild's loss instead of filled with
                                 # frame t's own features (P52's measure: 13% of the frame on average, 21% at gap 10)
    ego_from_action: bool = False  # P51a: the view's motion from the robot's own action (the toy: minus its step). The
                                 # rebuild's background moves by minus the window's summed actions; every slot's forecast
                                 # moves by minus the action before attention corrects it. Needs background_motion
    track_ego: bool = False      # P46: camera-motion compensation for the tracker (BoT-SORT's GMC): each slot's forecast
                                 # position is moved by the background's shift from the last frame to this one, matched
                                 # on the rebuild's features over the last frame's background, before attention corrects it
    background_own: bool = False # P43e: the shift fitted on the background only, each pixel weighted by the nothing's
                                 # share in both frames (layered motion: each layer's motion from its own support), and
                                 # found frame to frame then accumulated (P43c's s-to-t search could not reach far gaps)
    keep_gate: bool = False      # P97e: AdaSlot's keep-or-drop gate (Fan et al., CVPR 2024): each slot at each frame is
                                 # kept or dropped by a hard sample of a learned probability from its starting vector
                                 # (straight-through). A dropped slot's capacity in MESH's plan goes to the others, so
                                 # kept slots can take its pixels, and its share of the masks goes back by
                                 # renormalising (`gate_masks`). Its cost is the training's `keep_weight`
    keep_init: float = 2.        # P97e: the gate's starting logit (a keep probability of 0.88)
    layer_scale: bool = False    # P97f: with `rebuild='move'`, each slot's layer is also zoomed about its position by the
                                 # ratio of its spread at t to its spread at s (both from its own mask; clamped to
                                 # 1/ZOOM_LIMIT..ZOOM_LIMIT): an object nearing or leaving the camera grows or shrinks
    heads: int = 4
    mlp: int = 256               # the carry block's
    size: int = 64
    channels: int = 3

    def to_dict(self):
        return asdict(self)


class ProfileLookup(torch.autograd.Function):
    """The profile, piecewise linear over 0-`reach` px and flat beyond, at each distance. The same values and gradients
    as indexing the profile, but its gradient is a histogram (`bincount`): indexing's backward put a million updates
    into 65 bins one at a time on this ROCm build (9 ms a call against 1, checked equal in float64)."""

    @staticmethod
    def forward(ctx, profile, distance, reach):
        n = len(profile)
        scaled = distance/reach*(n-1)
        at = scaled.clamp(0, n-1)
        lo = at.floor().clamp(max=n-2)
        frac = at-lo
        lo = lo.long()
        a, b = profile[lo], profile[lo+1]
        ctx.save_for_backward(lo, frac, (b-a)*((scaled > 0) & (scaled < n-1))*((n-1)/reach))
        ctx.n = n
        return a*(1-frac)+b*frac

    @staticmethod
    def backward(ctx, g):
        lo, frac, slope = ctx.saved_tensors
        f, gf = lo.flatten(), (g*frac).flatten()
        grad = torch.bincount(f, g.flatten()-gf, ctx.n)+torch.bincount(f+1, gf, ctx.n)
        return grad.to(g.dtype), g*slope, None


def sinkhorn(scores, log_a, log_b, steps, v=None):
    """Log-space Sinkhorn (MESH's `sinkhorn`): scores (B, N, M) = -cost, marginals log_a (B, N), log_b (B, M), from the
    column potentials `v` (B, M) or zero. Returns the potentials u (B, N), v (B, M); the plan is exp(scores + u + v),
    its columns exactly b (v is updated last)."""
    if v is None:
        v = torch.zeros_like(log_b)
    for _ in range(steps):
        u = log_a-torch.logsumexp(scores+v[:, None], 2)
        v = log_b-torch.logsumexp(scores+u[..., None], 1)
    return u, v


@torch.enable_grad()
def minimise_entropy(scores, log_a, log_b, noise, lr, steps, sinkhorn_steps):
    """MESH's `minimize_entropy_of_sinkhorn` on a detached copy: the scores (B, N, M) plus the noise, moved `steps`
    times against the gradient of the plan's mean entropy, normalised over each frame (Zhang et al., ICML 2023). Returns
    the adjustment to add to the scores (detached) and the last column potentials, for the warm start."""
    base = scores.detach()
    s, v, a, b = base+noise, None, log_a.detach(), log_b.detach()
    for _ in range(steps):
        s = s.detach().requires_grad_(True)
        u, v = sinkhorn(s, a, b, sinkhorn_steps, v)
        entropy = torch.special.entr((s+u[..., None]+v[:, None]).exp().clamp(1e-20, 1)).mean((1, 2)).sum()
        (g,) = torch.autograd.grad(entropy, s)
        g = F.normalize((g+1e-20).flatten(1), dim=1).view_as(g)
        s, v = s-lr*g, v.detach()
    return (s-base).detach(), v


def competition(weights, own, alpha, floor=1e-6):
    """P38l: competition-modulated aggregation (Dual-State Slot Attention, arXiv 2606.12601, eq. 5): each slot's
    weights over the pixels (renormalised to sum to 1) times its raw share at each pixel to the power `alpha`, not
    renormalised again, so a slot that holds little makes a small update and one that holds its pixels whole a full
    one. `floor` keeps the power's gradient finite at a share of zero."""
    return weights*(own+floor).pow(alpha)


def bounded(slots, size):
    """P39: each slot vector (..., D) rescaled to root-mean-square `size`, its direction kept. Carried, the vectors grew
    about twentyfold every 9 frames (the predictor's residual output contains the vector, so each step multiplies it),
    and the forecasts with them; slot attention reads a slot through a LayerNorm and never saw the size."""
    return slots*(size/slots.square().mean(-1, keepdim=True).add(1e-8).sqrt()) if size else slots


ZOOM_LIMIT = 2.                                    # P97f: a layer grows or shrinks at most this much from s to t


def uncovered_fill(cover, plain_cover, source_m):
    """P97f round 2: the moving layers' fill where no moved layer lands, as weights on frame s's features and on frame
    t's own: cover = 1 - W (the zoomed layers), plain_cover = 1 - W for the same layers slid without a zoom, source_m =
    M_s. Frame t's features fill only what a plain slide would uncover, min(plain_cover, cover) M_s, so a shrunken layer
    cannot copy the target (P97f's leak); the rest of the cover takes frame s's. With no zoom (plain_cover = cover) this
    is P38h's fill: cover (1 - M_s) from s and cover M_s from t."""
    from_t = torch.minimum(plain_cover, cover)*source_m
    return cover-from_t, from_t


def layer_spreads(own, positions, size, eps=1e-6):
    """P97f: each slot's spread (B, T, K) px from its mask own (B, T, K, N) about its position (B, T, K, 2): the square
    root of half its weighted mean squared distance, as slot attention's scales; at least half a pixel."""
    d2 = (grid(size, own.device)[None, None, None]-positions[..., None, :]).square().sum(-1)      # (B, T, K, N)
    return ((own*d2).sum(-1)/(2*own.sum(-1)+eps)).clamp(min=.25).sqrt()


DROPPED_CAPACITY = .05                             # P97e: a dropped slot's share of its capacity left in MESH's plan:
                                                   # near zero, float32's plan drifts 0.3 from float64's; its mask is
                                                   # zeroed anyway (`gate_masks`)


def gate_masks(masks, keep, eps=1e-8):
    """P97e: masks (B, T, 1 + K, N), the nothing's first, with each slot's share times its gate keep (B, T, K) and
    every pixel renormalised over the nothing and the slots: a dropped slot's share goes back to the others in
    proportion to theirs. With every gate 1 the masks are unchanged."""
    gated = torch.cat((masks[:, :, :1], masks[:, :, 1:]*keep[..., None]), 2)
    return gated/gated.sum(2, keepdim=True).clamp(min=eps)


def grid(size, device):
    """Pixel centres (size * size, 2) px, (x, y), row-major."""
    c = torch.arange(size, dtype=torch.float32, device=device)+.5
    y, x = torch.meshgrid(c, c, indexing='ij')
    return torch.stack((x.flatten(), y.flatten()), -1)


class PositionalSlotAttention(nn.Module):
    def __init__(self, c, eps=1e-8):
        super().__init__()
        d, self.eps, self.scale = c.dim, eps, c.dim**-.5
        self.relative, self.bounds = c.scale_locality, (c.scale_min_px, c.size/2)
        self.alpha, self.in_frame, self.size = c.cma_alpha, c.cma_in_frame, float(c.size)
        self.state_size = c.state_size
        self.reach = c.scale_reach if c.scale_locality else c.reach
        self.norm_inputs, self.norm_slots, self.norm_mlp = LayerNorm(d), LayerNorm(d), LayerNorm(d)
        self.q, self.k, self.v = (nn.Linear(d, d, bias=False) for _ in range(3))
        self.nothing = nn.Parameter(torch.randn(d)*d**-.5)
        knots = torch.linspace(0, self.reach, c.knots)
        if c.scale_locality:                              # P38e: in scales, -u^2 / 2
            start = -knots.square()/2
        else:
            start = -knots.square()/(2*c.profile_init_px**2) if c.profile_init_px else torch.zeros(c.knots)
        self.profile = nn.Parameter(start)
        self.gru = nn.GRUCell(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, c.hidden), nn.ReLU(), nn.Linear(c.hidden, d))
        self.mesh = c.assignment == 'mesh'
        if self.mesh:                                     # P38g: MESH's learned marginals
            self.mesh_settings = c.mesh_lr, c.mesh_steps, c.sinkhorn_steps
            self.total = float(c.slots+1)                 # MESH's scale_marginals: the number of columns
            self.input_marginals = nn.Sequential(nn.Linear(d, c.hidden), nn.ReLU(), nn.Linear(c.hidden, 1, bias=False))
            self.slot_marginals = nn.Sequential(nn.Linear(d, c.hidden), nn.ReLU(), nn.Linear(c.hidden, 1, bias=False))
            self.nothing_marginal = nn.Parameter(torch.zeros(1))
        elif c.assignment != 'softmax':
            raise ValueError(f'unknown assignment {c.assignment}')

    def assign(self, scores, log_a, slots, noise, keep=None):
        """P38g: the scores (B, 1 + K, N), the nothing's first, to each pixel's shares (B, 1 + K, N) of MESH's plan:
        Sinkhorn between the pixels' masses (log_a (B, N)) and the columns' capacities (the nothing's learned number and
        an MLP of each normalised slot (B, K, D), a softmax scaled to the number of columns), after MESH's entropy
        steps from the noise (B, N, 1 + K); the gradient passes through the last Sinkhorn iterations."""
        lr, steps, sinkhorn_steps = self.mesh_settings
        b = scores.shape[0]
        log_b = torch.cat((self.nothing_marginal.expand(b, 1), self.slot_marginals(slots)[..., 0]), 1)
        log_b = log_b.log_softmax(1)+math.log(self.total)
        if keep is not None:                              # P97e: a dropped slot's capacity goes to the other columns.
            capacity = log_b.exp()                        # The gate is held fixed here (AdaSlot's gate learns through
            kept = keep.detach()                          # the masks): through the log of a capacity near zero its
            capacity = torch.cat((capacity[:, :1], capacity[:, 1:]*(kept+(1-kept)*DROPPED_CAPACITY)), 1)  # gradient
            log_b = (capacity/capacity.sum(1, keepdim=True)*self.total).log()       # was 1e5 (P97e's first run)
        s = scores.transpose(1, 2)                                                                   # (B, N, 1 + K)
        shift, v = minimise_entropy(s, log_a, log_b, noise, lr, steps, sinkhorn_steps)
        s = s+shift
        _, v = sinkhorn(s, log_a, log_b, sinkhorn_steps, v)
        return (s+v[:, None]).softmax(2).transpose(1, 2)

    def locality(self, distance):
        """The learned profile at each distance (px), piecewise linear, flat beyond `reach` (`ProfileLookup`)."""
        return ProfileLookup.apply(self.profile, distance, self.reach)

    def forward(self, inputs, slots, positions, centres, iterations, scales=None, noise=None, keep=None):
        """inputs (B, N, D), slots (B, K, D), positions (B, K, 2) px, centres (N, 2) px to slots, positions, attention
        (B, 1 + K, N), the nothing's first (each pixel's sums to 1), each slot's mass (B, K) in pixels, and (P38e) its
        scale (B, K) px: the square root of half its weighted mean squared distance from its position, which the
        profile's distance is divided by (`scales` in; None without scale-relative locality). With MESH (P38g),
        `noise` (B, N, 1 + K) is the frame's, already scaled, the same for each iteration (MESH's)."""
        b, k, d = slots.shape
        x = by_rows(self.norm_inputs, inputs)
        keys, values = by_rows(self.k, x), by_rows(self.v, x)
        nothing = torch.einsum('d,bnd->bn', self.nothing, keys)[:, None]*self.scale
        if self.mesh:
            log_a = by_rows(self.input_marginals, x)[..., 0].log_softmax(1)+math.log(self.total)
        for _ in range(iterations):
            normed = self.norm_slots(slots)
            q = self.q(normed)
            distance = (positions[:, :, None]-centres[None, None]).norm(dim=-1)                     # (B, K, N)
            if self.relative:
                distance = distance/scales[..., None]
            logits = torch.einsum('bkd,bnd->bkn', q, keys)*self.scale+self.locality(distance)
            scores = torch.cat((nothing, logits), 1)
            attention = self.assign(scores, log_a, normed, noise, keep) if self.mesh else scores.softmax(1)
            own = attention[:, 1:]
            mass = own.sum(-1)
            weights = (own+self.eps)/(mass[..., None]+own.shape[-1]*self.eps)
            step = competition(weights, own, self.alpha) if self.alpha else weights     # P38l
            slots = self.gru(torch.einsum('bkn,bnd->bkd', step, values).reshape(b*k, d),
                             slots.reshape(b*k, d)).reshape(b, k, d)
            slots = bounded(slots+self.mlp(self.norm_mlp(slots)), self.state_size)
            centre = torch.einsum('bkn,nc->bkc', weights, centres)          # the attention's centre of mass
            if self.alpha:                      # the position moves towards the centre of mass by the update's size
                positions = (positions*(1-step.sum(-1, keepdim=True))+torch.einsum('bkn,nc->bkc', step, centres))
                if self.in_frame:               # round 2: a point of the image, as a centre of mass always was
                    positions = positions.clamp(0., self.size)
            else:
                positions = centre
            if self.relative:                   # the spread about the centre of mass (round 2), as it was before CMA
                about = centre if self.in_frame or not self.alpha else positions
                spread = (weights*(centres[None, None]-about[:, :, None]).square().sum(-1)).sum(-1)
                scales = (spread/2).clamp(min=1e-12).sqrt().clamp(*self.bounds)
        return slots, positions, attention, mass, scales


class Carry(nn.Module):
    """The last frame's slots, positions and action to the next frame's starting slots and positions."""

    def __init__(self, c):
        super().__init__()
        d, self.size = c.dim, c.size
        self.position = nn.Sequential(nn.Linear(2, d), nn.GELU(), nn.Linear(d, d))
        self.action = nn.Sequential(nn.Linear(2, d), nn.SiLU(), nn.Linear(d, d))
        self.block = ConditionalBlock(d, c.heads, d//c.heads, c.mlp)
        self.to_vector, self.to_step = nn.Linear(d, d), nn.Linear(d, 2)
        for layer in (self.to_vector, self.to_step):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, slots, positions, action):
        """slots (B, K, D), positions (B, K, 2) px, action (B, 2) px to slots and positions."""
        k = slots.shape[1]
        x = slots+self.position(positions/self.size*2-1)
        c = self.action(action/MAX_ACTION)[:, None].expand(-1, k, -1)
        everyone = torch.ones(k, k, dtype=torch.bool, device=slots.device)
        with sdpa_kernel(SDPBackend.MATH):
            x = self.block(x, c, everyone)
        return slots+self.to_vector(x), positions+self.to_step(x)


class MaskDecoder(nn.Module):
    """Slots (M, K, D) and positions (M, K, 2) px to mask logits (M, K, N) over the pixel centres (N, 2)."""

    def __init__(self, c):
        super().__init__()
        h, self.scale = c.decoder_hidden, c.offset_px
        self.from_slot, self.from_offset = nn.Linear(c.dim, h), nn.Linear(2, h, bias=False)
        self.mid, self.out = nn.Linear(h, h), nn.Linear(h, 1)

    def block(self, slots, positions, centres):
        """The first layer on the offset (c - p) / scale is folded into a slot term and a pixel term (the same sums
        without a (m, K, N, 2) tensor), and the last layer is a weighted sum, not a matrix product with one column
        (P38: 311 against 203 ms a forward and backward for 144 frames, the same values)."""
        w = self.from_offset.weight                                                             # (H, 2)
        per_slot = self.from_slot(slots)-(positions/self.scale)@w.T                             # (m, K, H)
        h = F.relu(per_slot[:, :, None]+((centres/self.scale)@w.T)[None, None])                 # (m, K, N, H)
        return (F.relu(self.mid(h))*self.out.weight[0]).sum(-1)+self.out.bias[0]

    def forward(self, slots, positions, centres):
        per = max(1, ROWS//(slots.shape[1]*len(centres)))
        return torch.cat([self.block(slots[i:i+per], positions[i:i+per], centres) for i in range(0, len(slots), per)])


class ObjectSlots(nn.Module):
    def __init__(self, config=SlotConfig()):
        super().__init__()
        self.config = c = config
        w, d = c.width, c.dim
        self.convs = nn.Sequential(conv(c.channels, w), nn.ReLU(), conv(w, w), nn.ReLU(), conv(w, 2*w), nn.ReLU(),
                                   conv(2*w, 2*w), nn.ReLU(), conv(2*w, d))
        self.embed = nn.Linear(4, d)
        self.encoder_mlp = nn.Sequential(LayerNorm(d), nn.Linear(d, d), nn.ReLU(), nn.Linear(d, d))
        self.attention = PositionalSlotAttention(c)
        self.carry = Carry(c)
        if c.masks == 'decoded':
            self.mask_decoder = MaskDecoder(c)
        if c.keep_gate:                                   # P97e: AdaSlot's gate, an MLP on each slot's vector
            self.keep = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, 1))
            nn.init.zeros_(self.keep[-1].weight)
            nn.init.constant_(self.keep[-1].bias, c.keep_init)
            self.gate_noise = True                        # the logistic noise of a Gumbel sample while training
        self.mu = nn.Parameter(torch.randn(1, 1, d)*.02)
        self.log_sigma = nn.Parameter(torch.zeros(1, 1, d))
        self.features = nn.Sequential(conv(c.channels, w), nn.ReLU(), conv(w, w), nn.ReLU(), conv(w, c.features))
        k = c.decoder_kernel
        self.decoder = nn.Sequential(conv(c.features, 2*w, k), nn.ReLU(), conv(2*w, 2*w, k), nn.ReLU(),
                                     conv(2*w, c.channels, k))

    def encode(self, pixels):
        """Frames (N, 3, H, W) in [-1, 1] to inputs (N, H * W, D)."""
        x = self.convs(pixels.float()).flatten(2).transpose(1, 2)
        centres = grid(self.config.size, x.device)/self.config.size
        x = x+self.embed(torch.cat((centres, 1-centres), -1))
        return by_rows(self.encoder_mlp, x)

    def forward(self, pixels, actions, generator=None, state=None, initial=None, predictions=False):
        """A window's frames (B, T, 3, H, W) in [-1, 1] and actions (B, T - 1, 2) px to the slots (B, T, K, D),
        positions (B, T, K, 2) px, attention (B, T, 1 + K, N) and masses (B, T, K) px. `state` (slots, positions) or
        (slots, positions, scales) (P38e) continues from an earlier frame (whole episodes in chunks); `actions` (B, T, 2)
        then holds the one before each frame. `initial` (noise (B, K, D), positions (B, K, 2) px) gives the first frame's
        draw (checks across devices). The last frame's scales (P38e) are kept in `last_scales`. With `predictions` (P39),
        a fifth output: the predictor's forecast for each frame before slot attention corrects it, (slots (B, T, K, D),
        positions (B, T, K, 2), has (T,) bool; frames without a forecast, a fresh window's first, are zeros)."""
        with torch.autocast(device_type=pixels.device.type, enabled=False):
            b, t = pixels.shape[:2]
            c = self.config
            inputs = self.encode(pixels.flatten(0, 1)).unflatten(0, (b, t))
            centres = grid(c.size, pixels.device)
            scales = torch.full((b, c.slots), c.scale_init_px, device=pixels.device) if c.scale_locality else None
            if state is None and hasattr(self.carry, 'reset'):     # P45: a world-model prior starts afresh
                self.carry.reset()
            if state is None and initial is not None:
                noise, positions = initial
                slots = self.mu+self.log_sigma.exp()*noise
            elif state is None:
                noise = torch.randn(b, c.slots, c.dim, device=pixels.device, generator=generator)
                slots = self.mu+self.log_sigma.exp()*noise
                positions = torch.rand(b, c.slots, 2, device=pixels.device, generator=generator)*c.size
            else:
                slots, positions, *rest = state
                if rest and rest[0] is not None:
                    scales = rest[0]
            out, forecast, keeps = [], [], []
            track = None
            if c.ego_from_action:                         # P51a: the actions between this window's frames, for move()
                self.window_between = (actions if state is None else actions[:, 1:]).float()
            if c.track_ego:                               # P46: the rebuild's features, and the last frame's background
                feats = self.features(pixels.flatten(0, 1).float()).unflatten(0, (b, t))
                track = getattr(self, 'last_track', None) if state is not None else None
            for i in range(t):
                if i or state is not None:
                    slots, positions = self.carry(slots, positions, actions[:, i-1 if state is None else i].float())
                    slots = bounded(slots, c.state_size)
                    if c.ego_from_action:                 # the view moves by minus the robot's step
                        positions = positions-actions[:, i-1 if state is None else i].float()[:, None]
                    if track is not None:                 # the camera's motion since the last frame, on its background
                        with torch.no_grad():
                            shift = self.background_shift(track[0], feats[:, i], track[1])
                        positions = positions+shift[:, None]
                    forecast.append((slots, positions, True))
                else:
                    forecast.append((torch.zeros_like(slots), torch.zeros_like(positions), False))
                first = i == 0 and state is None
                noise = None
                if c.assignment == 'mesh':                # P38g: MESH's noise, drawn once a frame
                    shape = (b, c.size*c.size, c.slots+1)
                    noise = (torch.randn(shape, device=pixels.device, generator=generator)*c.mesh_noise
                             if c.mesh_noise else torch.zeros(shape, device=pixels.device))
                keep = None
                if c.keep_gate:                           # P97e: kept or dropped this frame, from its starting slots
                    keep, probability = self.gate(slots, generator)
                    keeps.append((keep, probability))
                slots, positions, attention, mass, scales = self.attention(
                    inputs[:, i], slots, positions, centres, c.first_iterations if first else c.iterations, scales,
                    noise, keep)
                out.append((slots, positions, attention, mass))
                if c.track_ego:
                    track = (feats[:, i].detach(), attention[:, :1].detach().reshape(b, 1, c.size, c.size))
            self.last_scales = None if scales is None else scales.detach()   # for continuing whole episodes
            if c.keep_gate:
                self.last_keep, self.last_keep_probability = (torch.stack(z, 1) for z in zip(*keeps))
            if c.track_ego:
                self.last_track = track
            result = tuple(torch.stack(z, 1) for z in zip(*out))
            if not predictions:
                return result
            fs, fp, has = zip(*forecast)
            return result+((torch.stack(fs, 1), torch.stack(fp, 1), torch.tensor(has, device=pixels.device)),)

    def masks(self, slots, positions, attention):
        """Each slot's mask (B, T, 1 + K, N), the nothing's first: decoded from the slots (B, T, K, D) and positions
        (B, T, K, 2) (`masks='decoded'`), or the attention itself. With `keep_gate` (P97e), gated: `last_keep` (B, T, K)
        holds the gate (0 or 1, its gradient the probability's while training) and `last_keep_probability`."""
        masks = self._masks(slots, positions, attention)
        if not self.config.keep_gate:
            return masks
        return gate_masks(masks, self.last_keep)

    def gate(self, slots, generator=None):
        """P97e: each slot's gate (B, K), 0 or 1, from its vector (B, K, D): while training a hard sample of the learned
        probability with the logistic noise of a Gumbel sample (from `generator`), the probability's gradient passed
        straight through; otherwise kept where the probability exceeds a half. Also the probability."""
        logits = self.keep(slots.float()).squeeze(-1)
        probability = torch.sigmoid(logits)
        if not self.training:
            return (logits > 0).float(), probability
        noisy = logits
        if self.gate_noise:
            u = torch.rand(logits.shape, device=logits.device, generator=generator).clamp(1e-6, 1-1e-6)
            noisy = logits+u.log()-(-u).log1p()
        soft = torch.sigmoid(noisy)
        return (soft > .5).float()+soft-soft.detach(), probability

    def _masks(self, slots, positions, attention):
        if self.config.masks != 'decoded':
            return attention
        with torch.autocast(device_type=slots.device.type, enabled=False):
            b, t = slots.shape[:2]
            logits = self.mask_decoder(slots.flatten(0, 1).float(), positions.flatten(0, 1).float(),
                                       grid(self.config.size, slots.device))
            logits = torch.cat((torch.zeros_like(logits[:, :1]), logits), 1)
            return logits.softmax(1).unflatten(0, (b, t))

    def decode(self, mixed):
        frames = mixed.flatten(0, 1)
        per = max(1, ROWS//(frames.shape[-2]*frames.shape[-1]))  # 1 x 1 convolutions may run as matrix products
        return torch.cat([self.decoder(frames[i:i+per]) for i in range(0, len(frames), per)]).unflatten(0, mixed.shape[:2])

    def rebuild(self, pixels, masks, reverse=False):
        """P37's rebuilding of frames 1.. of each window from its frame 0: frames (B, T, 3, H, W) and the slots' masks
        (B, T, 1 + K, N) to the rebuilt frames (B, T - 1, 3, H, W) and M (B, T, 1, H, W). With `reverse` (P38f), also
        frame 0 rebuilt from each later frame t with the same masks, F <- (1 - M_t)(1 - M_s) F_t + M_s F_s (B, T - 1, 3,
        H, W), returned third."""
        with torch.autocast(device_type=pixels.device.type, enabled=False):
            b, t, _, h, w = pixels.shape
            m = (1-masks[:, :, 0]).reshape(b, t, 1, h, w)
            used = m+((m > .5).to(m.dtype)-m).detach() if self.config.hard_masks else m
            f = self.features(pixels.flatten(0, 1).float()).unflatten(0, (b, t))
            kept = (1-used[:, :1])*(1-used[:, 1:])
            rebuilt = self.decode(kept*f[:, :1]+used[:, 1:]*f[:, 1:])
            if not reverse:
                return rebuilt, m
            return rebuilt, m, self.decode(kept*f[:, 1:]+used[:, :1]*f[:, :1])

    def warp(self, layers, shift, zoom=None, anchor=None):
        """P38h: layers (B, K, C, H, W) moved by shift (B, L, K, 2) px, each slot's by its own: (B, L, C, H, W), the slots
        summed. Each pixel centre x takes the layer at x - shift, bilinear, zero outside the frame. P97f: with `zoom`
        (B, L, K) and `anchor` (B, L, K, 2) px (each slot's position in the layers' own frame), the layer is also zoomed
        about its anchor: x takes the layer at anchor + (x - anchor - shift) / zoom."""
        b, k, ch, h, w = layers.shape
        n = shift.shape[1]
        x = grid(self.config.size, layers.device)[None, None, None]                              # (1, 1, 1, N, 2)
        if zoom is None:
            source = x-shift[..., None, :]
        else:
            a = anchor[..., None, :]
            source = a+(x-a-shift[..., None, :])/zoom[..., None, None]
        at = source/self.config.size*2-1
        moved = F.grid_sample(layers[:, None].expand(b, n, k, ch, h, w).reshape(b*n*k, ch, h, w),
                              at.reshape(b*n*k, h, w, 2), mode='bilinear', padding_mode='zeros', align_corners=False)
        return moved.view(b, n, k, ch, h, w).sum(2)

    def background_shift(self, source, target, keep_source=None, keep_target=None):
        """P43c: the global shift (B, 2) px that best carries feature maps `source` (B, C, H, W) onto `target`: the
        integer shift within `background_reach` with the least mean squared difference over the pixels both cover,
        refined to sub-pixel by a parabola through its neighbours in x and in y. Without gradient: a fixed geometric
        operation on the learned features, as the warp itself is. With `keep_source` and `keep_target` (B, 1, H, W) (P43e),
        each pixel's difference is weighted by the background's share at it in both frames, so independently moving
        objects (the slots' regions) do not pull the background's shift toward their own motion."""
        with torch.no_grad():
            r = self.config.background_reach
            b, c, h, w = source.shape
            padded = F.pad(source, (r+1, r+1, r+1, r+1))
            ones = F.pad(torch.ones_like(source[:, :1]) if keep_source is None else keep_source, (r+1, r+1, r+1, r+1))
            weight_t = torch.ones_like(target[:, :1]) if keep_target is None else keep_target
            span = range(-r-1, r+2)
            cost = torch.empty(b, len(span), len(span), device=source.device)
            for i, dy in enumerate(span):
                for j, dx in enumerate(span):        # target(x) against source(x - d)
                    y0, x0 = r+1-dy, r+1-dx
                    moved, valid = padded[:, :, y0:y0+h, x0:x0+w], ones[:, :, y0:y0+h, x0:x0+w]*weight_t
                    cost[:, i, j] = ((moved-target).square().mean(1, keepdim=True)*valid).sum((1, 2, 3)) \
                        / valid.sum((1, 2, 3)).clamp(min=1)
            inner = cost[:, 1:-1, 1:-1].flatten(1)
            best = inner.argmin(1)
            iy, ix = best//(2*r+1)+1, best % (2*r+1)+1
            rows = torch.arange(b, device=source.device)
            centre = cost[rows, iy, ix]

            def refine(lo, hi):
                curve = (lo-2*centre+hi).clamp(min=1e-12)
                return ((lo-hi)/(2*curve)).clamp(-.5, .5)
            dx = ix.float()-(r+1)+refine(cost[rows, iy, ix-1], cost[rows, iy, ix+1])
            dy = iy.float()-(r+1)+refine(cost[rows, iy-1, ix], cost[rows, iy+1, ix])
            return torch.stack((dx, dy), -1)

    def move(self, pixels, masks, positions, reverse=False):
        """P38h's rebuilding (option B of docs/REVIEW_2026-11-19.md, moving layers): frame t of each window from its
        frame s (the first) by moving each slot's layer, its share of s times s's features, by its own displacement
        p_t - p_s (the slots' positions, (B, T, K, 2) px). Where no moved layer lands, the background: frame s's
        features, and frame t's where s's objects were (what their moving away uncovers):
            F <- sum_k warp(m_k,s F_s) + (1 - W)(1 - M_s) F_s + (1 - W) M_s F_t,  W = sum_k warp(m_k,s).
        A slot over two objects that move differently cannot rebuild both. Returns as `rebuild`: the rebuilt frames
        (B, T - 1, 3, H, W) and M (B, T, 1, H, W); with `reverse`, frame s rebuilt from each later frame t the same way
        (each t's layers moved by p_s - p_t), third."""
        with torch.autocast(device_type=pixels.device.type, enabled=False):
            b, t, _, h, w = pixels.shape
            k = masks.shape[2]-1
            m = (1-masks[:, :, 0]).reshape(b, t, 1, h, w)
            own = masks[:, :, 1:].reshape(b, t, k, 1, h, w)
            f = self.features(pixels.flatten(0, 1).float()).unflatten(0, (b, t))
            shift = positions[:, 1:]-positions[:, :1]                                       # (B, T - 1, K, 2)
            zoom = None
            if self.config.layer_scale:                   # P97f: each slot's spread at t over its spread at s, held
                with torch.no_grad():                     # fixed (round 2: with its gradient, the slots steered it)
                    spread = layer_spreads(masks[:, :, 1:], positions, self.config.size)        # (B, T, K)
                    zoom = (spread[:, 1:]/spread[:, :1]).clamp(1/ZOOM_LIMIT, ZOOM_LIMIT)        # (B, T - 1, K)
                self.last_zoom = zoom
            ground = None
            if self.config.background_motion:            # P43c: the background's own shift from frame s to each t
                keep = (1-m).detach() if self.config.background_own else None              # (B, T, 1, H, W)
                if self.config.ego_from_action:           # P51a: minus the summed actions since frame s
                    ground = -self.window_between[:, :t-1].cumsum(1)
                elif self.config.background_own:            # P43e: frame to frame, accumulated (a window's whole
                    steps = self.background_shift(        # motion can exceed the search's reach), on the background
                        f[:, :-1].flatten(0, 1), f[:, 1:].flatten(0, 1), keep[:, :-1].flatten(0, 1),
                        keep[:, 1:].flatten(0, 1)).unflatten(0, (b, t-1))
                    coarse = steps.cumsum(1).round()                                            # (B, T - 1, 2)
                    # then s to t directly, searched about the chained estimate (frame s and its background moved
                    # by it, exact at whole pixels), so the chain's accumulated error does not stay
                    at = (grid(self.config.size, f.device)[None]-coarse.flatten(0, 1)[:, None])/self.config.size*2-1
                    at = at.view(-1, h, w, 2)
                    src = F.grid_sample(f[:, :1].expand(-1, t-1, -1, -1, -1).flatten(0, 1), at, mode='bilinear',
                                        padding_mode='zeros', align_corners=False)
                    src_keep = F.grid_sample(keep[:, :1].expand(-1, t-1, -1, -1, -1).flatten(0, 1), at,
                                             mode='bilinear', padding_mode='zeros', align_corners=False)
                    fine = self.background_shift(src, f[:, 1:].flatten(0, 1), src_keep, keep[:, 1:].flatten(0, 1))
                    ground = coarse+fine.unflatten(0, (b, t-1))                                # (B, T - 1, 2)
                else:
                    ground = self.background_shift(
                        f[:, :1].expand(-1, t-1, -1, -1, -1).flatten(0, 1), f[:, 1:].flatten(0, 1)).unflatten(0, (b, t-1))
                self.last_background = ground

            valid = []                                    # P53: where frame s reaches, for the loss

            def compose(source_own, source_f, source_m, target_f, by, ground_by=None, zoom_by=None, anchor=None):
                layers = torch.cat((source_own*source_f[:, None], source_own), 2)            # (B', K, C + 1, H, W)
                moved = self.warp(layers, by, zoom_by, anchor)
                cover = (1-moved[:, :, -1:]).clamp(min=0)
                if ground_by is None and zoom_by is not None:   # P97f round 2: the target only where a slide uncovers
                    plain = self.warp(source_own, by)                                       # (B', L, 1, H, W)
                    from_s, from_t = uncovered_fill(cover, (1-plain).clamp(min=0), source_m[:, None])
                    return moved[:, :, :-1]+from_s*source_f[:, None]+from_t*target_f
                if ground_by is None:
                    return moved[:, :, :-1]+cover*((1-source_m[:, None])*source_f[:, None]+source_m[:, None]*target_f)
                # P43c: frame s's background moved by its shift; frame t's features where nothing of s's lands (what
                # s's objects uncover, and the strip entering the view)
                back = self.warp(torch.cat(((1-source_m)*source_f, 1-source_m), 1)[:, None], ground_by[:, :, None])
                if not self.config.drop_entering:
                    return moved[:, :, :-1]+cover*(back[:, :, :-1]+(1-back[:, :, -1:]).clamp(min=0)*target_f)
                inside = self.warp(torch.ones_like(source_m)[:, None], ground_by[:, :, None]).clamp(0, 1)
                valid.append((inside > .999).float().detach())
                fill = (inside-back[:, :, -1:]).clamp(min=0)          # what s's objects uncover, inside s's frame
                return moved[:, :, :-1]+cover*(back[:, :, :-1]+fill*target_f)

            anchor = None if zoom is None else positions[:, :1].expand(-1, t-1, -1, -1)
            rebuilt = self.decode(compose(own[:, 0], f[:, 0], m[:, 0], f[:, 1:], shift, ground, zoom, anchor))
            self.last_valid = valid[0] if valid else None                                   # (B, T - 1, 1, H, W)
            if not reverse:
                return rebuilt, m
            back = compose(own[:, 1:].flatten(0, 1), f[:, 1:].flatten(0, 1), m[:, 1:].flatten(0, 1),
                           f[:, :1].expand(-1, t-1, -1, -1, -1).flatten(0, 1)[:, None], -shift.flatten(0, 1)[:, None],
                           None if ground is None else -ground.flatten(0, 1)[:, None],
                           None if zoom is None else 1/zoom.flatten(0, 1)[:, None],
                           None if zoom is None else positions[:, 1:].flatten(0, 1)[:, None])
            self.last_valid_back = valid[1].unflatten(0, (b, t-1))[:, :, 0] if len(valid) > 1 else None
            return rebuilt, m, self.decode(back.unflatten(0, (b, t-1))[:, :, 0])

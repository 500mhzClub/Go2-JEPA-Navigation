"""P97's first-person toy (docs/dynamic/PLAN.md P97, approved 26 November): P33's hard toy seen from a camera on the
robot, which is never drawn. The world's dynamics are P33's, unchanged; only a heading and a camera are added.

- **The heading and the commands.** An action is a body-frame command (forward, sideways, turn), as the Go2 takes
  (vx, vy, yaw rate), the turn at most TURN a step and the step's length clipped to 3 px as P33's. `Interactive` is
  P33's interactive policy in the body frame, and `episodes` drives P33's world with it. For P33's world-frame tapes
  (the branches), `commands` gives the commands of a robot that turns towards each step.
- **The camera** is horizontal at H_CAM (half an obstacle's height) on the robot's centre, with FOV (the Go2's front
  camera, as `sim/scene.py` records it) across 64 columns and the horizon at row CY. A point at height h and depth z
  along the view (perpendicular depth) is at row CY + F (H_CAM - h) / z.
- **What is drawn, by casting SSX rays a column:** the obstacles as identical upright cylinders (P33's colour, shaded by
  the angle of their surface to the ray; with `stripes`, P97d, that many vertical stripes round each, fixed to its
  surface, the dark ones at DARK_STRIPE), the bars as low walls of H_BAR (they occlude but do not block, as in P33; a
  bar the camera stands inside is not drawn), the arena's walls (H_WALL, striped every STRIPE px along their length),
  and the floor with P43's specks, sampled SSY x SSX a pixel. Everything fades towards the sky's colour with distance.
  Each column's objects are composited far to near, each covering its rows exactly (`row_cover`).

World coordinates are P33's: (x, y) px with y down, so the robot's right is its heading turned by +90 degrees. Image
rows run down and columns to the right; pixel k's centre is at k + 0.5.
"""
import math

import numpy as np
import torch

from go2nav.sim import reactive_balls as world
from go2nav.sim.balls import RADIUS, SIZE, clip_actions
from go2nav.sim.reactive_balls import OCCLUDER, OUTSIDE, SAME, SPECK, SPECK_RADIUS

FOV = math.radians(78.323)                 # the Go2's front camera, horizontal (`go2nav.sim.scene.HORIZONTAL_FOV_DEG`)
F = SIZE/2/math.tan(FOV/2)                 # px: the focal length for 64 columns (39.3)
CY = 21.                                   # the horizon's row: about the top third
H_CAM, H_OBJ, H_BAR, H_WALL = 3., 6., 4., 8.
TURN = math.radians(20.)                   # the most the robot turns in a step
STILL = .25                                # px: a step shorter than this does not turn the robot
WARY = 12.                                 # px: a wall this near straight ahead turns a wandering robot
NEAR = .05                                 # px: nothing nearer the camera than this is drawn
SSX, SSY = 4, 4                            # rays a column; floor samples a row
STRIPE, FOG_PX = 4., 150.
DARK_STRIPE = .6                           # P97d: a striped obstacle's dark stripes, against 1 for the light ones
FLOOR = np.array((25., 25., 25.))
WALL = np.array(((140., 110., 80.), (110., 85., 60.)))     # the walls' two stripes
SKY = OUTSIDE


def wrap(angle):
    return (angle+np.pi) % (2*np.pi)-np.pi


def commands(steps, heading):
    """World steps (B, T, 2) px, as P33's policies give them, and starting headings (B,) to the body-frame commands
    (B, T, 3) (forward, sideways, turn) and the headings at every frame (B, T + 1). The robot turns towards each step
    by at most TURN (not at all for a step under STILL), and the step is expressed in the frame halfway through the
    turn, so a command turns back into exactly its world step (`world_steps`)."""
    b, t = steps.shape[:2]
    headings, out = [np.asarray(heading, np.float64)], []
    for i in range(t):
        out.append(command_towards(steps[:, i], headings[-1]))
        headings.append(wrap(headings[-1]+out[-1][:, 2]))
    return np.stack(out, 1), np.stack(headings, 1)


def command_towards(d, h):
    """One step of `commands`: world steps (B, 2) at headings (B,) to the commands (B, 3) of a robot that turns towards
    the step by at most TURN (not at all under STILL), the step expressed halfway through the turn."""
    turn = np.where(np.linalg.norm(d, axis=-1) < STILL, 0., np.clip(wrap(np.arctan2(d[:, 1], d[:, 0])-h), -TURN, TURN))
    mid = h+turn/2
    c, s = np.cos(mid), np.sin(mid)
    return np.stack((c*d[:, 0]+s*d[:, 1], -s*d[:, 0]+c*d[:, 1], turn), -1)


def world_steps(command, heading):
    """The inverse of `commands` for one step: commands (..., 3) at headings (...) to world steps (..., 2)."""
    mid = heading+command[..., 2]/2
    c, s = np.cos(mid), np.sin(mid)
    return np.stack((c*command[..., 0]-s*command[..., 1], s*command[..., 0]+c*command[..., 1]), -1)


class Interactive:
    """P97: P33's interactive policy, in the body frame (the plan's "turns towards an obstacle and walks at it").
    Segments of 5-20 steps. In about half, the robot chases an obstacle that exists: it turns by half its bearing a step
    (at most TURN) and walks forward at a speed uniform in 1-3 px a step times the bearing's cosine (none while it is
    behind), with noise of 0.3 px on both axes. In the rest it wanders: forward uniform in -1 to 3 px, sideways in -1 to
    1 and a turn in -TURN/2 to TURN/2, redrawn every 1-5 steps. While wandering with an arena wall within WARY px
    straight ahead, it turns towards the arena's middle instead (half the bearing, at most TURN) and walks forward no
    more than brings it to 6 px short of the wall: a robot does not press into walls. Neither depends on the obstacles'
    kinds."""

    def __init__(self, rng, batch):
        self.rng, self.left = rng, np.zeros(batch, int)
        self.chase, self.target, self.speed = np.zeros(batch, bool), np.zeros(batch, int), np.zeros(batch)
        self.hold, self.wander = np.zeros(batch, int), np.zeros((batch, 3))

    def __call__(self, state, heading):
        rng, n, k = self.rng, len(self.left), state.obstacle.shape[1]
        new = self.left <= 0
        self.left = np.where(new, rng.integers(5, 21, n), self.left)-1
        self.chase = np.where(new, rng.random(n) < .5, self.chase)
        pick = np.argmax(rng.random((n, k))*state.active, -1)
        self.target = np.where(new, pick, self.target)
        self.speed = np.where(new, rng.uniform(1., 3., n), self.speed)
        redraw = new | (self.hold <= 0)
        self.hold = np.where(redraw, rng.integers(1, 6, n), self.hold)-1
        draw = np.stack((rng.uniform(-1, 3, n), rng.uniform(-1, 1, n), rng.uniform(-TURN/2, TURN/2, n)), -1)
        self.wander = np.where(redraw[:, None], draw, self.wander)
        to = state.obstacle[np.arange(n), self.target]-state.agent
        bearing = wrap(np.arctan2(to[:, 1], to[:, 0])-heading)
        noise = rng.normal(0, .3, (n, 2))
        chase = np.stack((self.speed*np.clip(np.cos(bearing), 0, 1)+noise[:, 0], noise[:, 1],
                          np.clip(bearing/2, -TURN, TURN)), -1)
        ahead = wall_ahead(state.agent, heading)
        middle = SIZE/2-state.agent
        back = np.clip(wrap(np.arctan2(middle[:, 1], middle[:, 0])-heading)/2, -TURN, TURN)
        wary = np.stack((np.minimum(self.wander[:, 0], np.maximum((ahead-6.)/2, 0.)), self.wander[:, 1], back), -1)
        wander = np.where((ahead < WARY)[:, None], wary, self.wander)
        return np.where(self.chase[:, None], chase, wander)


def wall_ahead(agent, heading):
    """The distance (B,) from robots at `agent` (B, 2) to the arena's wall straight ahead along `heading` (B,)."""
    d = np.stack((np.cos(heading), np.sin(heading)), -1)
    with np.errstate(divide='ignore', invalid='ignore'):
        t = np.where(d > 1e-9, (SIZE-agent)/d, np.where(d < -1e-9, -agent/d, np.inf))
    return t.min(-1)


class Still:
    """P97b's diagnosis: the robot stands where it starts, facing its first heading, so the camera is still."""

    def __init__(self, rng, batch):
        pass

    def __call__(self, state, heading):
        return np.zeros((len(heading), 3))


class Coverage:
    """P99 (your choice, 27 November): the Genesis corpus's collection mix (data-spec section 13, `corpus.collectors`)
    in the first-person toy, so the data cover the commands a planner will ask about. Each robot switches source every
    8-16 steps, drawn by MIX, the Genesis mix's shares (goal-directed 60%: route teacher, frontier and loop revisit;
    primitive curriculum 20%; OU noise 10%; recovery's 10% to the planner-like tapes):
    - **interactive** (60%): `Interactive`, the chase and wander of the first corpus (called every step, so its own
      segments run on underneath);
    - **ou** (10%): Ornstein-Uhlenbeck noise in command space, each of forward, sideways and turn mean-reverting to 0
      (OU_THETA a step, noise OU_SIGMA of its range), clipped to its range (3, 3 px, TURN);
    - **primitive** (20%): one of PRIMITIVES held for the segment: hold still, turn in place, sidestep, reverse, full
      forward, an arc, or a sidestep while turning (an orbit), sizes and signs drawn each segment;
    - **tape** (10%): P33's branch tapes (`reactive_balls.branches`): hold, approach or retreat at 3 px from the
      obstacle nearest at the segment's start, or a random world step (length up to 3 px, redrawn every 1-5 steps),
      each as `command_towards` turns it into a command.
    Outside **interactive**, the forward command is limited as `Interactive`'s wary rule limits it, so a robot does not
    walk into a wall straight ahead. Neither the sources nor their draws depend on the obstacles' kinds."""
    SOURCES = ('interactive', 'ou', 'primitive', 'tape')
    MIX = (.6, .1, .2, .1)              # P99 round 2: P99's 40 / 20 / 20 / 20 left obstacles in view too rarely
    PRIMITIVES = ('hold', 'turn', 'sidestep', 'reverse', 'forward', 'arc', 'orbit')
    OU_THETA, OU_SIGMA = .15, .35

    def __init__(self, rng, batch):
        self.rng, self.inner = rng, Interactive(rng, batch)
        self.left, self.source = np.zeros(batch, int), np.zeros(batch, int)
        self.ou, self.primitive = np.zeros((batch, 3)), np.zeros((batch, 3))
        self.tape, self.target = np.zeros(batch, int), np.zeros(batch, int)
        self.hold, self.random = np.zeros(batch, int), np.zeros((batch, 2))

    def primitives(self, n):
        rng = self.rng
        sign = lambda: rng.choice((-1., 1.), n)
        big = lambda lo, hi: rng.uniform(lo, hi, n)
        turn = lambda: sign()*big(.5, 1.)*TURN
        zero = np.zeros(n)
        table = np.stack((np.stack((zero, zero, zero), -1), np.stack((zero, zero, turn()), -1),
                          np.stack((zero, sign()*big(1., 3.), zero), -1), np.stack((-big(1., 3.), zero, zero), -1),
                          np.stack((big(2., 3.), zero, zero), -1), np.stack((big(1., 3.), zero, turn()), -1),
                          np.stack((zero, sign()*big(1., 3.), turn()), -1)), 1)                       # (n, 7, 3)
        return table[np.arange(n), rng.integers(0, len(self.PRIMITIVES), n)]

    def __call__(self, state, heading):
        rng, n = self.rng, len(self.left)
        span = np.array((3., 3., TURN))
        new = self.left <= 0
        self.left = np.where(new, rng.integers(8, 17, n), self.left)-1
        self.source = np.where(new, rng.choice(len(self.SOURCES), n, p=self.MIX), self.source)
        self.primitive = np.where(new[:, None], self.primitives(n), self.primitive)
        self.tape = np.where(new, rng.integers(0, 4, n), self.tape)
        far = np.where(state.active, np.linalg.norm(state.obstacle-state.agent[:, None], axis=-1), np.inf)
        self.target = np.where(new, far.argmin(-1), self.target)
        self.ou = np.clip(self.ou*(1-self.OU_THETA)+self.OU_SIGMA*span*rng.normal(size=(n, 3)), -span, span)
        inner = self.inner(state, heading)
        to = state.obstacle[np.arange(n), self.target]-state.agent
        unit = to/np.maximum(np.linalg.norm(to, axis=-1), 1e-9)[:, None]
        redraw = self.hold <= 0
        self.hold = np.where(redraw, rng.integers(1, 6, n), self.hold)-1
        angle, norm = rng.uniform(0, 2*np.pi, n), rng.uniform(0, 3., n)
        self.random = np.where(redraw[:, None], np.stack((norm*np.cos(angle), norm*np.sin(angle)), -1), self.random)
        world_step = np.select([self.tape[:, None] == 0, self.tape[:, None] == 1, self.tape[:, None] == 2],
                               [np.zeros((n, 2)), 3.*unit, -3.*unit], self.random)
        tape = command_towards(world_step, heading)
        out = np.select([self.source[:, None] == i for i in range(4)], [inner, self.ou, self.primitive, tape])
        ahead = wall_ahead(state.agent, heading)
        guarded = np.minimum(out[:, 0], np.maximum((ahead-6.)/2, 0.))
        out[:, 0] = np.where(self.source == 0, out[:, 0], guarded)
        return out


POLICIES = dict(interactive=Interactive, still=Still, coverage=Coverage)


def drive(command, heading):
    """A command (B, 3) at headings (B,) to the world step (B, 2), its length clipped to 3 px as P33's actions are, the
    command as executed (its forward and sideways scaled by the same clip) and the next heading."""
    step = clip_actions(world_steps(command, heading))
    raw = np.linalg.norm(command[:, :2], axis=-1)
    scale = np.where(raw > 1e-9, np.linalg.norm(step, axis=-1)/np.maximum(raw, 1e-9), 1.)
    executed = np.concatenate((command[:, :2]*scale[:, None], command[:, 2:]), -1)
    return step, executed, wrap(heading+command[:, 2])


def episodes(rng, batch, frames, moments=0, obstacles=3, counts=(1, 3), policy='interactive'):
    """P97's episodes: P33's hard world (`reset`, `harden`, `step`) driven by the body-frame `Interactive` policy from a
    random heading. Returns (episode, branch) as `reactive_balls.episodes` (hard) does, without frames: per frame the
    world states, `heading` (B, T); `actions` (B, T-1, 3) the commands as executed and `steps` (B, T-1, 2) their world
    steps; `kind`, `active`, `bars`. `branch`: P33's 4 tapes (world steps) from `moments` frames each, with their
    commands and headings by `commands` from the heading there."""
    state, policy = world.reset(rng, batch, obstacles), POLICIES[policy](rng, batch)
    bars = world.harden(rng, state, counts)
    heading = rng.uniform(-np.pi, np.pi, batch)
    t0 = np.sort(np.stack([rng.choice(np.arange(3, frames-world.BRANCH_STEPS), moments, replace=False)
                           for _ in range(batch)]), -1) if moments else None
    rows, headings, steps, executed, parts = [world.record(state)], [heading], [], [], [[None]*moments for _ in range(batch)]
    for t in range(frames):
        if moments:
            b, m = np.nonzero(t0 == t)
            if len(b):
                acts, target, out = world.branches(rng, state.take(b))
                cmd, hd = commands(acts.reshape(-1, *acts.shape[2:]).astype(np.float64), np.repeat(heading[b], acts.shape[1]))
                for i, (bi, mi) in enumerate(zip(b, m)):
                    parts[bi][mi] = dict(actions=acts[i], target=target[i], commands=cmd.reshape(*acts.shape[:3], 3)[i],
                                         heading=hd.reshape(*acts.shape[:2], -1)[i], **{k: v[i] for k, v in out.items()})
        if t == frames-1:
            break
        step, done, heading = drive(policy(state, heading), heading)
        state = world.step(state, step)
        rows.append(world.record(state)), headings.append(heading), steps.append(step), executed.append(done)
    ep = world.stack(rows)
    f32 = lambda x: x.astype(np.float32) if x.dtype == np.float64 else x
    episode = dict(actions=np.stack(executed, 1).astype(np.float32), steps=np.stack(steps, 1).astype(np.float32),
                   heading=np.stack(headings, 1).astype(np.float32), kind=state.kind.astype(np.int8),
                   active=state.active, bars=bars.astype(np.float32), **{k: f32(v) for k, v in ep.items()})
    if not moments:
        return episode, None
    branch = {k: f32(np.stack([np.stack([parts[b][m][k] for m in range(moments)]) for b in range(batch)])) for k in parts[0][0]}
    return episode, dict(t0=t0.astype(np.int16), **branch)


def project(agent, heading, points):
    """World points (N, K, 2) seen from robots (N, 2) facing `heading` (N,): their depth along the view (N, K), their
    offset to the right (N, K) and their column in the image (N, K) (inf behind the camera)."""
    forward = np.stack((np.cos(heading), np.sin(heading)), -1)[:, None]
    right = np.stack((-np.sin(heading), np.cos(heading)), -1)[:, None]
    rel = points-agent[:, None]
    depth, side = (rel*forward).sum(-1), (rel*right).sum(-1)
    column = np.where(depth > NEAR, SIZE/2+F*side/np.maximum(depth, NEAR), np.inf)
    return depth, side, column


def row_cover(top, bottom, rows=SIZE):
    """The share of each image row covered by the span [top, bottom] in rows (...): (..., rows)."""
    v = torch.arange(rows, device=top.device, dtype=top.dtype)
    return (torch.minimum(v+1, bottom[..., None])-torch.maximum(v, top[..., None])).clamp(0, 1)


def _box_hits(c, d, box):
    """Rays from c (N, 1, 2) along d (N, W, 2) against boxes (N, 4) [x0, y0, x1, y1]: the entry depth (N, W) (inf for a
    miss or a box the camera is inside) and the exit depth."""
    inv = 1/torch.where(d.abs() < 1e-9, torch.full_like(d, 1e-9), d)
    lo, hi = (box[:, None, :2]-c)*inv, (box[:, None, 2:]-c)*inv
    near, far = torch.minimum(lo, hi).amax(-1), torch.maximum(lo, hi).amin(-1)
    hit = (near <= far) & (near > NEAR)
    return torch.where(hit, near, torch.full_like(near, math.inf)), far


def render(agent, heading, obstacle, active, bars, specks, device='cpu', labels=False, stripes=0, image=SIZE,
           supersample=(SSX, SSY), grid=None):
    """First-person frames (N, image, image, 3) uint8 (64 by default) for robots at `agent` (N, 2) px facing `heading`
    (N,) rad, with obstacles (N, K, 2) of which `active` (N, K) exist, bars (N, J, 4) and floor specks (N, S, 2), all in
    world px. With `labels`, also a dict: each obstacle's visible area in pixels (N, K), its visible centroid (N, K, 2)
    as (column, row) (nan where nothing shows), and its area if it stood alone in an unbounded image (N, K), all in the
    64-px image's units whatever `image` is. P98: `image` px a side (the same camera, its focal length and horizon row
    scaled), `supersample` rays a column and floor samples a row, and with `grid` G also `cover` (N, K, G, G): the share
    of each of G x G equal patches each obstacle's visible part covers."""
    sx, sy = supersample
    P, f, cy = image, F*image/SIZE, CY*image/SIZE
    t = lambda x, dtype=torch.float32: torch.as_tensor(np.asarray(x), dtype=dtype, device=device)
    agent, heading, obstacle, bars, specks = t(agent), t(heading), t(obstacle), t(bars), t(specks)
    active = t(active, torch.bool)
    n, k = obstacle.shape[:2]
    fwd = torch.stack((heading.cos(), heading.sin()), -1)
    right = torch.stack((-heading.sin(), heading.cos()), -1)
    xs = ((torch.arange(P*sx, device=device)+.5)/sx-P/2)/f                                 # (W,)
    d = fwd[:, None]+xs[None, :, None]*right[:, None]                                    # (N, W, 2); depth = t
    c = agent[:, None]
    sky = t(SKY)

    def fog(colour, depth):
        e = torch.exp(-depth/FOG_PX)[..., None]
        return colour*e+sky*(1-e)

    # the floor and the sky, SSY samples a row, averaged to rows
    ys = ((torch.arange(P*sy, device=device)+.5)/sy-cy)/f                                  # (H,)
    below = ys > 0
    z = torch.where(below, H_CAM/ys.clamp(min=1e-6), torch.zeros_like(ys))                # (H,)
    ground = c[:, None]+z[None, :, None, None]*d[:, None]                                  # (N, H, W, 2)
    speck = torch.zeros(ground.shape[:3], device=device)
    for s in range(specks.shape[1]):
        speck = torch.maximum(speck, ((ground-specks[:, s, None, None]).norm(dim=-1) < SPECK_RADIUS).float())
    floor = t(FLOOR)+(t(SPECK)-t(FLOOR))*speck[..., None]
    back = torch.where(below[None, :, None, None], fog(floor, z[None, :, None].expand(n, -1, d.shape[1])), sky)
    back = back.view(n, P, sy, -1, 3).mean(2)                                               # (N, P, W, 3)

    # the objects along each ray: the walls, the bars, the obstacles; depth (N, W, M), cover (N, W, M, 64), colour
    depths, covers, colours = [], [], []

    def add(depth, height, colour):
        depth = torch.where(torch.isfinite(depth), depth, torch.full_like(depth, 1e9))
        top, bottom = cy+f*(H_CAM-height)/depth, cy+f*H_CAM/depth
        cover = row_cover(top, bottom, P)*(depth < 1e8)[..., None]
        depths.append(depth), covers.append(cover), colours.append(fog(colour, depth))

    arena = torch.tensor((0., 0., SIZE, SIZE), device=device).expand(n, 4)
    _, exit_ = _box_hits(c, d, arena)
    p = c+exit_[..., None]*d
    along = torch.where(((p[..., 0] < 1e-3) | (p[..., 0] > SIZE-1e-3)), p[..., 1], p[..., 0])
    stripe = (torch.floor(along/STRIPE) % 2).long()
    add(exit_, H_WALL, t(WALL)[stripe])
    for j in range(bars.shape[1]):
        add(_box_hits(c, d, bars[:, j])[0], H_BAR, t(OCCLUDER).expand(n, d.shape[1], 3))
    for i in range(k):
        o = obstacle[:, i, None]-c                                                         # (N, 1, 2)
        dd, b = (d*d).sum(-1), (d*o).sum(-1)
        disc = b*b-dd*((o*o).sum(-1)-RADIUS**2)
        depth = (b-disc.clamp(min=0).sqrt())/dd
        hit = (disc >= 0) & (depth > NEAR) & active[:, i, None]
        depth = torch.where(hit, depth, torch.full_like(depth, math.inf))
        normal = (c+depth.nan_to_num(0, 0, 0)[..., None]*d-obstacle[:, i, None])/RADIUS
        shade = .6+.4*(-(normal*d).sum(-1)/dd.sqrt()).clamp(0, 1)
        if stripes:                                  # P97d: stripes fixed to the surface, by the angle round the axis
            around = torch.atan2(normal[..., 1], normal[..., 0])/(2*math.pi)+.5
            shade = shade*torch.where(torch.floor(around*stripes) % 2 == 0, 1., DARK_STRIPE)
        add(depth, H_OBJ, t(SAME)*shade[..., None])

    depth, cover, colour = torch.stack(depths, -1), torch.stack(covers, -2), torch.stack(colours, -2)
    order = depth.argsort(-1, descending=True)                                             # far to near
    frame = back.permute(0, 2, 1, 3)                                                       # (N, W, 64, 3)
    seen = torch.zeros(n, d.shape[1], P, depth.shape[-1], device=device)                   # each object's visible share
    for m in range(depth.shape[-1]):
        idx = order[..., m]                                                                # (N, W)
        a = cover.gather(2, idx[..., None, None].expand(-1, -1, 1, P))[:, :, 0]            # (N, W, P)
        col = colour.gather(2, idx[..., None, None].expand(-1, -1, 1, 3))[:, :, 0]         # (N, W, 3)
        frame = a[..., None]*col[:, :, None]+(1-a[..., None])*frame
        seen = seen*(1-a[..., None])
        seen.scatter_add_(3, idx[:, :, None, None].expand(-1, -1, P, 1), a[..., None])
    out = frame.reshape(n, P, sx, P, 3).mean(2).permute(0, 2, 1, 3)                         # (N, P rows, P cols, 3)
    out = out.round().clamp(0, 255).to(torch.uint8).cpu().numpy()
    if not labels:
        return out
    first = 1+bars.shape[1]                                                                # the obstacles' objects
    vis = seen[..., first:first+k]/sx                                                      # (N, W, P, K) px
    scale = SIZE/P                                                                          # the labels in 64-px units
    area = vis.sum((1, 2))
    cols = (torch.arange(P*sx, device=device)+.5)/sx
    rows = torch.arange(P, device=device)+.5
    centroid = torch.stack(((vis*cols[None, :, None, None]).sum((1, 2)), (vis*rows[None, None, :, None]).sum((1, 2))), -1)
    centroid = torch.where(area[..., None] > 1e-6, centroid/area.clamp(min=1e-6)[..., None], torch.full_like(centroid, math.nan))
    zc = ((obstacle-c)*fwd[:, None]).sum(-1)
    alone = torch.where(active & (zc > RADIUS), (2*RADIUS*F/zc)*(H_OBJ*F/zc), torch.zeros_like(zc))
    found = dict(area=(area*scale**2).cpu().numpy(), centroid=(centroid*scale).cpu().numpy(), alone=alone.cpu().numpy())
    if grid:                                     # P98: each obstacle's visible share of each of grid x grid patches
        per_pixel = vis.reshape(n, P, sx, P, k).sum(2).permute(0, 3, 2, 1)                  # (N, K, P rows, P cols)
        found['cover'] = torch.nn.functional.avg_pool2d(per_pixel, P//grid).cpu().numpy()
    return out, found

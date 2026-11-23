"""P27's world (docs/dynamic/PLAN.md P27 item 1): reactive balls. A red disc the agent moves, and three obstacles of
their own colours that cruise, bounce off the walls and react to the agent, in 64 x 64 RGB frames.

- An action is the agent's displacement (dx, dy), its norm clipped to 3 px; the agent stops at the walls.
- An obstacle cruises at 0.5-2 px a step and bounces off the walls. Obstacles pass through each other.
- Its kind is drawn per episode: INDIFFERENT cruises whatever the agent does; YIELDING moves at its cruise velocity
  plus FLEE px a step straight away from the agent while the agent is within REACT px; PAUSING stops while the agent
  is within REACT, then waits a hidden delay of 5-15 steps before cruising again.
- Contact: an obstacle whose centre is under 2 radii from the agent's is pushed along the contact normal until they
  are 2 radii apart; if a wall stops it, the agent is moved back instead. Its cruise velocity is unchanged.
- T1 draws a ring round each obstacle that shows its kind (`render(..., kinds)`); T2 does not.

A step is a pure function of the state and the action: the pause delays come from a table drawn at reset and kept in
the state. A copy of the state under another tape is therefore an exact counterfactual (`branches`).

Positions are (x, y) in pixels, pixel k's centre at k + 0.5, as `sim.balls`. Everything is batched over episodes, in
numpy.
"""
from dataclasses import dataclass, replace

import numpy as np

from go2nav.sim.balls import LOW, HIGH, MAX_ACTION, RADIUS, SIZE, clip_actions

K = 3                                  # obstacles
SPEED = (.5, 2.)                       # px a step, an obstacle's cruise speed (uniform)
REACT, FLEE = 12., 2.                  # px: the reaction radius; px a step: a yielding obstacle's added speed
DELAY = (5, 15)                        # steps a pausing obstacle waits after the agent leaves (uniform, inclusive)
DELAYS = 16                            # delays drawn per obstacle at reset (used in turn, cyclically)
INDIFFERENT, YIELDING, PAUSING = 0, 1, 2
KINDS = ('indifferent', 'yielding', 'pausing')
AGENT = np.array((255., 0., 0.))
COLOURS = np.array(((0., 220., 0.), (40., 90., 255.), (235., 215., 0.)))       # green, blue, yellow
RINGS = np.array(((0., 0., 0.), (255., 255., 255.), (255., 0., 255.)))         # by kind: none, white, magenta
SAME, OCCLUDER = np.array((200., 200., 200.)), np.array((90., 90., 90.))      # P33: the hard variant's colours
PARK = -1000.                                                                  # P33: where an absent obstacle waits
RING_RADIUS = 5.
SPECKS, SPECK_RADIUS = 40, 1.                                                  # P43: the egocentric toy's static floor
SPECK, OUTSIDE = np.array((70., 70., 70.)), np.array((35., 35., 60.))          # its specks; beyond the arena's walls
TAPES = ('hold', 'approach', 'retreat', 'random')
BRANCH_STEPS = 16


@dataclass
class State:
    agent: np.ndarray      # (B, 2)
    obstacle: np.ndarray   # (B, K, 2)
    cruise: np.ndarray     # (B, K, 2) px a step: the velocity an obstacle cruises at
    velocity: np.ndarray   # (B, K, 2) px: each obstacle's displacement over the last step (its cruise at reset)
    kind: np.ndarray       # (B, K) int
    timer: np.ndarray      # (B, K) int: steps a pausing obstacle still waits once the agent is away
    delays: np.ndarray     # (B, K, DELAYS) int: the pause delays, used in turn
    pauses: np.ndarray     # (B, K) int: pauses begun so far (indexes `delays`)
    near: np.ndarray       # (B, K) bool: the agent was within REACT at the last step
    contact: np.ndarray    # (B, K) bool: the agent pushed the obstacle at the last step
    bounce: np.ndarray     # (B, K) bool: the obstacle met a wall at the last step
    active: np.ndarray = None  # (B, K) bool, the hard variant (P33): obstacles that exist; the others are parked

    def take(self, index):
        return State(**{k: None if v is None else v[index].copy() for k, v in vars(self).items()})


def reset(rng, batch, obstacles=K):
    """`obstacles`: the state's obstacle slots (P38's held-out set: 5); the default draws exactly as before."""
    n = obstacles
    agent = rng.uniform(LOW, HIGH, (batch, 2))
    obstacle = rng.uniform(LOW, HIGH, (batch, n, 2))
    speed, angle = rng.uniform(*SPEED, (batch, n)), rng.uniform(0, 2*np.pi, (batch, n))
    cruise = np.stack((speed*np.cos(angle), speed*np.sin(angle)), -1)
    flags = np.zeros((batch, n), bool)
    return State(agent, obstacle, cruise, cruise.copy(), rng.integers(0, 3, (batch, n)), np.zeros((batch, n), int),
                 rng.integers(DELAY[0], DELAY[1]+1, (batch, n, DELAYS)), np.zeros((batch, n), int), flags, flags.copy(),
                 flags.copy())


def step(state, actions):
    """One step; see the module's description. Returns a new state."""
    agent = np.clip(state.agent+clip_actions(actions), LOW, HIGH)
    away = state.obstacle-agent[:, None]
    distance = np.linalg.norm(away, axis=-1)
    normal = away/np.maximum(distance, 1e-9)[..., None]
    near = distance < REACT
    yielding, pausing = state.kind == YIELDING, state.kind == PAUSING
    # the pause: a new one takes the next delay from the table; the timer runs once the agent is away
    began = pausing & near & ~state.near
    pauses = state.pauses+began
    delay = np.take_along_axis(state.delays, ((pauses-1) % DELAYS)[..., None], -1)[..., 0]
    waiting = pausing & ~near & (state.timer > 0)
    timer = np.where(pausing & near, delay, np.where(waiting, state.timer-1, state.timer))
    stopped = pausing & (near | waiting)
    move = np.where(stopped[..., None], 0., state.cruise+np.where((yielding & near)[..., None], FLEE*normal, 0.))
    obstacle, cruise = state.obstacle+move, state.cruise.copy()
    below, above = obstacle < LOW, obstacle > HIGH
    obstacle = np.where(below, 2*LOW-obstacle, np.where(above, 2*HIGH-obstacle, obstacle))
    cruise = np.where(below, np.abs(cruise), np.where(above, -np.abs(cruise), cruise))
    # contact: the obstacle is pushed out along the normal; where a wall stops it, the agent gives way
    away = obstacle-agent[:, None]
    distance = np.linalg.norm(away, axis=-1)
    contact = distance < 2*RADIUS
    normal = np.where((distance > 1e-9)[..., None], away/np.maximum(distance, 1e-9)[..., None], np.array((1., 0.)))
    pushed = np.clip(agent[:, None]+2*RADIUS*normal, LOW, HIGH)
    obstacle = np.where(contact[..., None], pushed, obstacle)
    for k in range(obstacle.shape[1]):                                   # the agent backs off an obstacle held by a wall
        gap = obstacle[:, k]-agent
        d = np.linalg.norm(gap, axis=-1)
        back = contact[:, k] & (d < 2*RADIUS-1e-9)
        n = gap/np.maximum(d, 1e-9)[:, None]
        agent = np.where(back[:, None], np.clip(obstacle[:, k]-2*RADIUS*n, LOW, HIGH), agent)
    bounce = (below | above).any(-1)
    if state.active is not None:         # P33: parked obstacles stay where they are and touch nothing
        live = state.active
        obstacle = np.where(live[..., None], obstacle, state.obstacle)
        near, contact, bounce = near & live, contact & live, bounce & live
    return replace(state, agent=agent, obstacle=obstacle, cruise=cruise, velocity=obstacle-state.obstacle, timer=timer,
                   pauses=pauses, near=near, contact=contact, bounce=bounce)


def occluded(occluders):
    """Bars (B, J, 4) [x0, y0, x1, y1] px to their mask (B, 64, 64) in [0, 1] (pixel coverage)."""
    centres = np.arange(SIZE)+.5
    mask = np.zeros((len(occluders), SIZE, SIZE))
    for j in range(occluders.shape[1]):
        x0, y0, x1, y1 = (occluders[:, j, i, None] for i in range(4))
        cx = np.clip(np.minimum(centres+.5, x1)-np.maximum(centres-.5, x0), 0, 1)                    # (B, 64)
        cy = np.clip(np.minimum(centres+.5, y1)-np.maximum(centres-.5, y0), 0, 1)
        mask = np.maximum(mask, cy[:, :, None]*cx[:, None, :])
    return mask


def render(agent, obstacle, kinds=None, active=None, occluders=None, colour=None, specks=None):
    """Frames (B, 64, 64, 3) uint8: the obstacles in order, then the agent over them; each disc covers a pixel by
    clip(radius + 1/2 - distance, 0, 1). With `kinds` (B, K), T1: a ring of width 1 at RING_RADIUS in the kind's
    colour, drawn under its disc (INDIFFERENT has none). The hard variant (P33): only `active` obstacles (B, K) are
    drawn, all in `colour`, and the `occluders` (B, J, 4) are drawn over them in OCCLUDER, under the agent."""
    centres = np.arange(SIZE)+.5
    frame = np.zeros((len(agent), SIZE, SIZE, 3))

    def distances(xy):
        return np.hypot(centres[None, None, :]-xy[:, 0, None, None], centres[None, :, None]-xy[:, 1, None, None])

    if specks is not None:                   # P52: the egocentric toy's static floor specks, on the top-down view
        for k in range(specks.shape[1]):
            a = np.clip(SPECK_RADIUS+.5-distances(specks[:, k]), 0., 1.)[..., None]
            frame = a*SPECK+(1-a)*frame

    for k in range(obstacle.shape[1]):
        d = distances(obstacle[:, k])
        if kinds is not None:
            ring = (np.clip(1.-np.abs(d-RING_RADIUS), 0., 1.)*(kinds[:, k] != INDIFFERENT)[:, None, None])[..., None]
            frame = ring*RINGS[kinds[:, k]][:, None, None]+(1-ring)*frame
        alpha = np.clip(RADIUS+.5-d, 0., 1.)[..., None]
        if active is not None:
            alpha = alpha*active[:, k, None, None, None]
        frame = alpha*(COLOURS[k] if colour is None else colour)+(1-alpha)*frame
    if occluders is not None:
        cover = occluded(occluders)[..., None]
        frame = cover*OCCLUDER+(1-cover)*frame
    alpha = np.clip(RADIUS+.5-distances(agent), 0., 1.)[..., None]
    return np.round(alpha*AGENT+(1-alpha)*frame).astype(np.uint8)


# -- policies ---------------------------------------------------------------------------------------------------------

class Interactive:
    """The data's policy: segments of 5-20 steps. In about half, the agent heads for a random obstacle at a speed
    uniform in 1-3 px a step, with Gaussian noise of 0.7 px; in the rest it takes a random action (direction uniform,
    norm uniform in 0-3) redrawn every 1-5 steps. Neither depends on the obstacles' kinds."""

    def __init__(self, rng, batch):
        self.rng, self.left = rng, np.zeros(batch, int)
        self.chase, self.target, self.speed = np.zeros(batch, bool), np.zeros(batch, int), np.zeros(batch)
        self.hold, self.action = np.zeros(batch, int), np.zeros((batch, 2))

    def __call__(self, state):
        rng, n, k = self.rng, len(self.left), state.obstacle.shape[1]
        new = self.left <= 0
        self.left = np.where(new, rng.integers(5, 21, n), self.left)-1
        self.chase = np.where(new, rng.random(n) < .5, self.chase)
        if state.active is None:
            self.target = np.where(new, rng.integers(0, k, n), self.target)
        else:                            # P33: a random obstacle among those that exist
            pick = np.argmax(rng.random((n, k))*state.active, -1)
            self.target = np.where(new, pick, self.target)
        self.speed = np.where(new, rng.uniform(1., MAX_ACTION, n), self.speed)
        redraw = new | (self.hold <= 0)
        self.hold = np.where(redraw, rng.integers(1, 6, n), self.hold)-1
        angle, norm = rng.uniform(0, 2*np.pi, n), rng.uniform(0, MAX_ACTION, n)
        self.action = np.where(redraw[:, None], np.stack((norm*np.cos(angle), norm*np.sin(angle)), -1), self.action)
        to = state.obstacle[np.arange(n), self.target]-state.agent
        heading = self.speed[:, None]*to/np.maximum(np.linalg.norm(to, axis=-1), 1e-9)[:, None]+rng.normal(0, .7, (n, 2))
        return clip_actions(np.where(self.chase[:, None], heading, self.action))


class Explore(Interactive):
    """P74's exploratory policy: Interactive's segments of 5-20 steps, but a fresh action every step, so the next state
    cannot be told from the history without it. In about half the segments the agent heads for a random obstacle at a
    speed uniform in 1-3 px a step with Gaussian noise of 1.5 px a step (Interactive: 0.7); in the rest a random action
    (direction uniform, norm uniform in 0-3) is drawn every step (Interactive: every 1-5). Interactions stay common;
    the steps vary as the planner's candidate tapes do (2 px a step)."""

    def __call__(self, state):
        self.hold[:] = 0                                  # a random action redrawn at every step
        rng, n, k = self.rng, len(self.left), state.obstacle.shape[1]
        new = self.left <= 0
        self.left = np.where(new, rng.integers(5, 21, n), self.left)-1
        self.chase = np.where(new, rng.random(n) < .5, self.chase)
        if state.active is None:
            self.target = np.where(new, rng.integers(0, k, n), self.target)
        else:
            pick = np.argmax(rng.random((n, k))*state.active, -1)
            self.target = np.where(new, pick, self.target)
        self.speed = np.where(new, rng.uniform(1., MAX_ACTION, n), self.speed)
        angle, norm = rng.uniform(0, 2*np.pi, n), rng.uniform(0, MAX_ACTION, n)
        random = np.stack((norm*np.cos(angle), norm*np.sin(angle)), -1)
        to = state.obstacle[np.arange(n), self.target]-state.agent
        heading = self.speed[:, None]*to/np.maximum(np.linalg.norm(to, axis=-1), 1e-9)[:, None]+rng.normal(0, 1.5, (n, 2))
        return clip_actions(np.where(self.chase[:, None], heading, random))


class Confounded:
    """The confound test's policy (R3 only): a scripted avoider. It heads for a waypoint (redrawn on arrival or after
    30 steps) at 3 px a step. With an obstacle within 18 px it slows in proportion to the nearest one's distance and
    turns away from it, so its actions depend on where the obstacles are, as a planner's do."""

    def __init__(self, rng, batch):
        self.rng, self.goal, self.left = rng, rng.uniform(LOW, HIGH, (batch, 2)), np.full(batch, 30)

    def __call__(self, state):
        rng, n = self.rng, len(self.left)
        to = self.goal-state.agent
        new = (np.linalg.norm(to, axis=-1) < 4.) | (self.left <= 0)
        self.goal = np.where(new[:, None], rng.uniform(LOW, HIGH, (n, 2)), self.goal)
        self.left = np.where(new, 30, self.left)-1
        to = self.goal-state.agent
        heading = to/np.maximum(np.linalg.norm(to, axis=-1), 1e-9)[:, None]
        away = state.agent[:, None]-state.obstacle
        distance = np.linalg.norm(away, axis=-1)
        nearest = distance.argmin(-1)
        d = distance[np.arange(n), nearest]
        flee = away[np.arange(n), nearest]/np.maximum(d, 1e-9)[:, None]
        w = np.clip((18.-d)/12., 0., 1.)[:, None]                         # 0 beyond 18 px, 1 within 6
        direction = (1-w)*heading+w*flee
        direction = direction/np.maximum(np.linalg.norm(direction, axis=-1), 1e-9)[:, None]
        return clip_actions(MAX_ACTION*(1-.7*w)*direction+rng.normal(0, .3, (n, 2)))


class Pausing:
    """P56: the interactive policy with stretches where the agent stands still. At each of its own segment boundaries
    (every 12-30 steps) the agent either stands still for the segment (probability one half) or follows the
    interactive policy, so a still camera's windows occur in the agent's own egocentric view."""

    def __init__(self, rng, batch):
        self.rng, self.inner = rng, Interactive(rng, batch)
        self.left, self.still = np.zeros(batch, int), np.zeros(batch, bool)

    def __call__(self, state):
        n = len(self.left)
        new = self.left <= 0
        self.left = np.where(new, self.rng.integers(12, 31, n), self.left)-1
        self.still = np.where(new, self.rng.random(n) < .5, self.still)
        return np.where(self.still[:, None], 0., self.inner(state))


POLICIES = dict(interactive=Interactive, confounded=Confounded, pausing=Pausing, explore=Explore)


# -- episodes and exact branches --------------------------------------------------------------------------------------

def record(state):
    return dict(agent=state.agent, obstacle=state.obstacle, velocity=state.velocity, timer=state.timer,
                contact=state.contact, bounce=state.bounce, near=state.near)


def stack(rows):
    return {k: np.stack([r[k] for r in rows], 1) for k in rows[0]}


def branches(rng, state, steps=BRANCH_STEPS):
    """The 4 tapes of TAPES from one state, each on its own copy: hold (no motion); approach, towards the obstacle
    nearest at the start at 3 px a step; retreat, away from it; random, a random action redrawn every 1-5 steps.
    Returns the executed actions (B, 4, steps, 2), the target obstacle (B,) and the states after each step, each
    (B, 4, steps, ...)."""
    n = len(state.agent)
    target = np.linalg.norm(state.obstacle-state.agent[:, None], axis=-1).argmin(-1)
    actions, rows = [], []
    for tape in TAPES:
        s, tape_actions, tape_rows = state.take(slice(None)), [], []
        hold, action = np.zeros(n, int), np.zeros((n, 2))
        for _ in range(steps):
            to = s.obstacle[np.arange(n), target]-s.agent
            unit = to/np.maximum(np.linalg.norm(to, axis=-1), 1e-9)[:, None]
            if tape == 'hold':
                a = np.zeros((n, 2))
            elif tape in ('approach', 'retreat'):
                a = (MAX_ACTION if tape == 'approach' else -MAX_ACTION)*unit
            else:
                redraw = hold <= 0
                hold = np.where(redraw, rng.integers(1, 6, n), hold)-1
                angle, norm = rng.uniform(0, 2*np.pi, n), rng.uniform(0, MAX_ACTION, n)
                action = np.where(redraw[:, None], np.stack((norm*np.cos(angle), norm*np.sin(angle)), -1), action)
                a = action
            a = clip_actions(a)
            s = step(s, a)
            tape_actions.append(a), tape_rows.append(record(s))
        actions.append(np.stack(tape_actions, 1)), rows.append(stack(tape_rows))
    return np.stack(actions, 1), target, {k: np.stack([r[k] for r in rows], 1) for k in rows[0]}


def harden(rng, state, counts=(1, K)):
    """P33's hard variant: `counts` obstacles exist (uniform over the inclusive range; 1-3 by default, P38's held-out
    set 4-5), the rest parked out of reach; 2 bars of 4 x 16-28 px, horizontal or vertical at random, anywhere in the
    frame. Returns the bars (B, 2, 4)."""
    n = len(state.agent)
    count = rng.integers(counts[0], counts[1]+1, n)
    state.active = np.arange(state.obstacle.shape[1])[None] < count[:, None]
    state.obstacle = np.where(state.active[..., None], state.obstacle, PARK)
    state.cruise = np.where(state.active[..., None], state.cruise, 0.)
    state.velocity = state.cruise.copy()
    state.kind = np.where(state.active, state.kind, INDIFFERENT)
    length, start = rng.uniform(16, 28, (n, 2)), rng.uniform(0, SIZE, (n, 2, 2))
    vertical = rng.random((n, 2)) < .5
    w = np.where(vertical, 4., length)
    h = np.where(vertical, length, 4.)
    x0, y0 = np.minimum(start[..., 0], SIZE-w), np.minimum(start[..., 1], SIZE-h)
    return np.stack((x0, y0, x0+w, y0+h), -1)


def render_ego(agent, obstacle, active, occluders, specks, colour=SAME):
    """P43's egocentric frames (B, 64, 64, 3) uint8: the view centred on the agent (B, 2), which is not drawn. Beyond
    the arena's walls in OUTSIDE; the static floor specks (B, S, 2) in SPECK; the `active` obstacles (B, K, 2) in
    `colour`; the bars (B, J, 4) over them in OCCLUDER. All in world px, shifted to the view at sub-pixel precision."""
    shift = view_shift(agent)
    centres = np.arange(SIZE)+.5

    def disc(xy, r):
        d = np.hypot(centres[None, None, :]-xy[:, 0, None, None], centres[None, :, None]-xy[:, 1, None, None])
        return np.clip(r+.5-d, 0., 1.)[..., None]

    inside = occluded(np.concatenate((shift, shift+SIZE), -1)[:, None])[..., None]           # the arena's coverage
    frame = (1-inside)*OUTSIDE
    for k in range(specks.shape[1]):
        a = disc(specks[:, k]+shift, SPECK_RADIUS)
        frame = a*SPECK+(1-a)*frame
    for k in range(obstacle.shape[1]):
        a = disc(obstacle[:, k]+shift, RADIUS)*active[:, k, None, None, None]
        frame = a*colour+(1-a)*frame
    cover = occluded(occluders+np.concatenate((shift, shift), -1)[:, None])[..., None]
    return np.round(cover*OCCLUDER+(1-cover)*frame).astype(np.uint8)


def view_shift(agent):
    """P43: world px to view px, for agents (..., 2): the view is centred on the agent."""
    return SIZE/2-agent


def visible_ego(obstacle, occluders, agent):
    """P43: the share of each obstacle's disc inside the view and not under a bar (N, K), for world obstacles (N, K, 2),
    bars (N, J, 4) and agents (N, 2)."""
    shift = view_shift(agent)
    view = obstacle+shift[:, None]
    centres = np.arange(SIZE)+.5
    d0 = np.hypot(centres[None, :]-SIZE/2, centres[:, None]-SIZE/2)
    whole = np.clip(RADIUS+.5-d0, 0., 1.).sum()                            # a disc's coverage wholly in view
    out = []
    for k in range(obstacle.shape[1]):
        d = np.hypot(centres[None, None, :]-view[:, k, 0, None, None], centres[None, :, None]-view[:, k, 1, None, None])
        out.append(np.clip(RADIUS+.5-d, 0., 1.).sum((1, 2))/whole)
    in_view = np.clip(np.stack(out, -1), 0., 1.)
    return in_view*visible(view, occluders+np.concatenate((shift, shift), -1)[:, None])


def visible(obstacle, occluders):
    """The share of each obstacle's disc not under a bar (..., K), for obstacles (N, K, 2) and bars (N, J, 4)."""
    mask = occluded(occluders)
    centres = np.arange(SIZE)+.5
    out = []
    for k in range(obstacle.shape[1]):
        d = np.hypot(centres[None, None, :]-obstacle[:, k, 0, None, None], centres[None, :, None]-obstacle[:, k, 1, None, None])
        alpha = np.clip(RADIUS+.5-d, 0., 1.)
        out.append(1-(alpha*mask).sum((1, 2))/np.maximum(alpha.sum((1, 2)), 1e-9))
    return np.stack(out, -1)


def episodes(rng, batch, frames, policy='interactive', moments=0, branch_frames=False, hard=False, obstacles=K,
             counts=(1, K), ego=False, specks=None):
    """`batch` episodes of `frames` frames under a policy, with `moments` branch moments each. `obstacles` and
    `counts` (the hard variant's): the obstacle slots and the range that exist (P38's held-out set: 5 and 4-5).

    Returns (episode, branch). `episode`: the T2 frames `frames` and T1 frames `frames_t1` (B, T, 64, 64, 3) uint8, the
    actions (B, T-1, 2) as executed, `kind` (B, K), and per frame the agent (B, T, 2), obstacle and velocity (B, T, K,
    2), and timer, contact, bounce and near (B, T, K). `branch` (None without moments): `t0` (B, M), the frame each
    branch starts from, sorted; `target` (B, M); `actions` (B, M, 4, 16, 2); the states after each step (B, M, 4, 16,
    ...); and with `branch_frames`, the frames of both variants (B, M, 4, 16, 64, 64, 3)."""
    state, drive = reset(rng, batch, obstacles), POLICIES[policy](rng, batch)
    bars = harden(rng, state, counts) if hard else None
    t0 = np.sort(np.stack([rng.choice(np.arange(3, frames-BRANCH_STEPS), moments, replace=False) for _ in range(batch)]),
                 -1) if moments else None
    rows, actions, parts = [record(state)], [], [[None]*moments for _ in range(batch)]
    for t in range(frames):
        if moments:
            b, m = np.nonzero(t0 == t)
            if len(b):
                acts, target, out = branches(rng, state.take(b))
                for i, (bi, mi) in enumerate(zip(b, m)):
                    parts[bi][mi] = dict(actions=acts[i], target=target[i], **{k: v[i] for k, v in out.items()})
        if t == frames-1:
            break
        a = drive(state)
        state = step(state, a)
        actions.append(a), rows.append(record(state))
    ep = stack(rows)
    flat = lambda x: x.reshape(-1, *x.shape[2:])
    kinds = np.repeat(state.kind, frames, 0)
    shape = (batch, frames, SIZE, SIZE, 3)
    if ego:                                  # P43: the hard toy seen from the agent, which is not drawn
        live, cover = np.repeat(state.active, frames, 0), np.repeat(bars, frames, 0)
        floor = rng.uniform(0, SIZE, (batch, SPECKS if specks is None else specks, 2))   # P52: `specks` may be 0
        agent_w, obstacle_w = flat(ep['agent']), flat(ep['obstacle'])
        images = render_ego(agent_w, obstacle_w, live, cover, np.repeat(floor, frames, 0)).reshape(shape)
        shift = view_shift(ep['agent'])                                                       # (B, T, 2)
        ep = dict(ep, agent_world=ep['agent'], obstacle_world=ep['obstacle'], obstacle=ep['obstacle']+shift[:, :, None],
                  agent=np.full_like(ep['agent'], SIZE/2))
        extra = dict(active=state.active, bars=bars.astype(np.float32), specks=floor.astype(np.float32),
                     visible=visible_ego(obstacle_w, cover, agent_w).reshape(batch, frames, obstacles).astype(np.float32))
        episode = dict(frames=images, actions=np.stack(actions, 1).astype(np.float32), kind=state.kind.astype(np.int8),
                       **extra, **{k: v.astype(np.float32) if v.dtype == np.float64 else v for k, v in ep.items()})
    elif hard:                               # P33: one colour, absent obstacles undrawn, bars over the obstacles
        live, cover = np.repeat(state.active, frames, 0), np.repeat(bars, frames, 0)
        floor = rng.uniform(0, SIZE, (batch, specks, 2)) if specks else None              # P52: specks, still camera
        images = render(flat(ep['agent']), flat(ep['obstacle']), active=live, occluders=cover, colour=SAME,
                        specks=None if floor is None else np.repeat(floor, frames, 0)).reshape(shape)
        extra = dict(active=state.active, bars=bars.astype(np.float32),
                     visible=visible(flat(ep['obstacle']), cover).reshape(batch, frames, obstacles).astype(np.float32))
        episode = dict(frames=images, actions=np.stack(actions, 1).astype(np.float32), kind=state.kind.astype(np.int8),
                       **extra, **{k: v.astype(np.float32) if v.dtype == np.float64 else v for k, v in ep.items()})
    else:
        episode = None
    episode = episode or dict(frames=render(flat(ep['agent']), flat(ep['obstacle'])).reshape(shape),
                   frames_t1=render(flat(ep['agent']), flat(ep['obstacle']), kinds).reshape(shape),
                   actions=np.stack(actions, 1).astype(np.float32), kind=state.kind.astype(np.int8),
                   **{k: v.astype(np.float32) if v.dtype == np.float64 else v for k, v in ep.items()})
    if not moments:
        return episode, None
    branch = {k: np.stack([np.stack([parts[b][m][k] for m in range(moments)]) for b in range(batch)])
              for k in parts[0][0]}
    if branch_frames and not hard:
        a, o = branch['agent'].reshape(-1, 2), branch['obstacle'].reshape(-1, obstacles, 2)
        shape = (*branch['agent'].shape[:-1], SIZE, SIZE, 3)
        kinds = np.repeat(state.kind, moments*len(TAPES)*BRANCH_STEPS, 0)
        branch['frames'], branch['frames_t1'] = render(a, o).reshape(shape), render(a, o, kinds).reshape(shape)
    branch = {k: v.astype(np.float32) if v.dtype == np.float64 else v for k, v in branch.items()}
    return episode, dict(t0=t0.astype(np.int16), **branch)

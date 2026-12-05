"""A sampling planner over command tapes with an intrinsic cost (docs/dynamic/PLAN.md P17), first on the true model.

Every `REPLAN_FRAMES` frames `Planner.plan` proposes tapes of requested commands over its horizon, predicts each one's
outcome with its model, and returns the cheapest tape's first frames.

**Proposals.** A prior over tapes, built from the layout's distances (`planning.fields`) and holding nothing about
walkers:
- make for the target, forwards only or backing where that turns less, at `SPEEDS`;
- hold;
- walk to the centre of a cell within `HOPS` passages, wait there one of `WAITS_S`, then make for the target (forwards
  only, or backing);
- Gaussian perturbations (at knots `KNOT_FRAMES` apart) of the last plan and of the first proposal.
A tape that makes for a point follows the steepest descent of the point's distance field over a ring `RING_M` round the
robot, turning towards it and driving as its heading allows; within `NEAR_M` of the target it closes on it with forward
and lateral commands.

**Model** (P18 replaces the robot's part with a learned one): the robot's path is the tape's, through the continuous
block's limits, at 100 ms. The walkers' part is one of `MODELS`: `true` (copies of the world's walkers stepped against
that path, random generators included, so the model knows their future draws), `fresh` (the same with new dice each
plan), `velocity`, `frozen` and `frozen_seen` (`SimpleModel`: walkers that do not react), or `ring_frozen` and
`ring_velocity` (`RingModel`, P20: the same two, with the walkers and their velocities taken from the range ring by
`perception.ring_walkers`; the mission hands such a model every frame's scan through `observe`), or
`ring_model:<path>` (P21: the learned ring world model, `planning.ring_model.LearnedRingModel`, rolled out under each
tape: it is also told each frame's request through `record`, and given the tapes), or `objects:<path>` (P22: the
object-level predictor over the ring tracker's objects, `planning.object_model.ObjectModel`, likewise), or
`modes:<path>` (P22 item 8: several futures an object, `planning.object_model.ModesModel`), or `mix:<parts>` (P22
item 12: the true future beside false ones, `planning.mixture.MixtureModel`), or `dice:<draws>` (P22 item 13: the true
rules under new dice only, `planning.mixture.DiceModel`).

**Cost,** in seconds:
- time: 0.1 s for each step further than `ARRIVE_M` from the target;
- clearance: `CLEARANCE_RATE` seconds a second as the body outline's clearance falls from `SOFT_M` to `FLOOR_M`; a tape
  that goes under `FLOOR_M` is discarded (`DISCARD`, less for a later breach, so that if every tape breaches the latest
  is taken);
- progress: the distance left from the tape's end over `V_REF`. `terminal='static'`: through the walls alone.
  `terminal='walkers'`: with the walkers, where the tape leaves them, as obstacles; a sealed way costs `SEALED_S` more.

A model of several futures (one that sets `weights`) is costed in expectation over them, worked out
(`Planner.expected_costs`); `GO2NAV_EXACT=1` sends a model of one future through it too, where `GO2NAV_RECOVER=1` lets a
tape already under the floor move away (by 5 mm) and `GO2NAV_WALKER_PRICE` gives a walker's breach its own price. The
frozen rule (PLAN P22 item 14): all three, the price 300 s, with `GO2NAV_W_STILL=0` (no still future). P22b: with a
`value` (`planning.value.Value`), under the frozen rule, a learned correction to the distance term at each tape's end.
"""
import copy
import os

import numpy as np

from go2nav.locomotion.safety import BLOCKS
from go2nav.perception import ring_walkers
from go2nav.planning.fields import Fields
from go2nav.sim import kinematic as kin
from go2nav.sim import obstacles as moving

FRAME_S = kin.FRAME_S
REPLAN_FRAMES, KNOT_FRAMES = 4, 8
V_REF, ARRIVE_M, NEAR_M = .3, .03, .4
FLOOR_M, SOFT_M, CLEARANCE_RATE, SEALED_S, DISCARD = .08, .20, 2., 200., 1e4
HOPS, WAITS_S, SPEEDS, REVERSE_M_S = 3, (2., 5., 10., 20.), (.4, .25, .12), .25
RING_M, RING, AT_CELL_M, TURN_GAIN, ALIGNED_RAD = .3, 16, .15, 2., .8
GAUSSIANS, SIGMA = 16, (.12, .06, .25)
MIN_APPROACH_M_S = .10    # P24 (Genesis, no sideways commands): the slowest the Go2 executes as asked (STATUS P24 2c)
DIRECTIONS = np.stack([np.cos(np.arange(RING)*2*np.pi/RING), np.sin(np.arange(RING)*2*np.pi/RING)], 1)
ANGLES = np.arange(RING)*2*np.pi/RING


def wrap(angle):
    return (angle+np.pi) % (2*np.pi)-np.pi


def limit(requested, previous):
    """Executed commands (K, 3) of requests (K, 3) after the previous executed ones (K, 3)."""
    lower, upper, delta = BLOCKS['continuous']
    return np.clip(np.clip(requested, lower, upper), previous-delta, previous+delta)


def advance(xy, yaw, executed):
    """One 100-ms step of poses (K, 2), (K,) under executed commands (K, 3), turning through the step's middle."""
    middle = yaw+executed[:, 2]*FRAME_S/2
    c, s = np.cos(middle), np.sin(middle)
    step = np.stack((c*executed[:, 0]-s*executed[:, 1], s*executed[:, 0]+c*executed[:, 1]), 1)*FRAME_S
    return xy+step, yaw+executed[:, 2]*FRAME_S


def integrate(start, requested):
    """The poses a tape leads through: `start` (xy, yaw, executed) and requests (K, T, 3) to xy (K, T, 2), yaw (K, T)."""
    count, frames = requested.shape[:2]
    xy, yaw, executed = np.tile(start['xy'], (count, 1)), np.full(count, start['yaw']), np.tile(start['executed'], (count, 1))
    path, heading = np.empty((count, frames, 2)), np.empty((count, frames))
    for t in range(frames):
        executed = limit(requested[:, t], executed)
        xy, yaw = advance(xy, yaw, executed)
        path[:, t], heading[:, t] = xy, yaw
    return path, heading


RING_MOUNT_M = .30          # the range sensor's mount, ahead of the body's centre (`sim.range_sensor`)
MODELS = ('true', 'fresh', 'velocity', 'frozen', 'frozen_seen', 'ring_frozen', 'ring_velocity')


def carried(at, velocity, count, horizon, geometry):
    """Walkers at `at` (n, 2) carried on at `velocity` (n, 2) for `horizon` frames, each stopping where a wall would
    be within its radius: (count, horizon, n, 2), the same for every tape."""
    path = at[None]+velocity[None]*(np.arange(1, horizon+1)*FRAME_S)[:, None, None]          # (T, n, 2)
    if len(at) and velocity.any():
        free = geometry.wall_distance(path) >= moving.RADIUS_M
        reached = np.minimum.accumulate(free, 0)                       # until the first frame at a wall
        last = np.maximum(reached.sum(0)-1, 0)                          # (n,) the last free frame
        stopped = np.where(reached.any(0)[:, None], path[last, np.arange(len(at))], at)
        path = np.where(reached[..., None], path, stopped[None])
    return np.broadcast_to(path[None], (count, horizon, len(at), 2)).copy()


class TrueModel:
    """The walkers' part of the model: copies of the world's walkers stepped against a robot path at 100 ms. With
    `fresh` dice each plan's copies get a new random generator, the same for every tape of the plan: the model knows
    the walkers' rules and their state, not their future draws."""

    def __init__(self, fresh=False, seed=0):
        self.fresh, self.rng = fresh, np.random.default_rng([seed, 17])

    def walkers(self, snapshot, xy, yaw, frames, geometry=None):
        """Walker positions (K, T, n, 2) along paths xy (K, T, 2), yaw (K, T), each stepped for its first `frames[k]`
        frames (the rest repeat the last position)."""
        count, horizon = xy.shape[:2]
        out = np.zeros((count, horizon, len(snapshot['walkers']), 2))
        if not snapshot['walkers']:
            return out
        seeds = self.rng.integers(2**62, size=len(snapshot['walkers'])) if self.fresh else None
        for k in range(count):
            walkers = copy.deepcopy(snapshot['walkers'])
            if self.fresh:
                for walker, seed in zip(walkers, seeds):
                    walker.rng = np.random.default_rng(int(seed))
            at, heading = snapshot['xy'], snapshot['yaw']
            for t in range(int(frames[k])):
                kin.step_walkers(walkers, FRAME_S, at, heading)      # against the pose the frame starts from
                out[k, t] = [w.xy for w in walkers]
                at, heading = xy[k, t], float(yaw[k, t])
            out[k, int(frames[k]):] = out[k, max(int(frames[k])-1, 0)]
        return out


class SimpleModel:
    """Walkers that do not react to the robot (P17, the ladder of models):
    - `velocity`: each walker carried on at its velocity over the last frame, stopping where a wall would be within
      its radius;
    - `frozen`: each walker where it is now;
    - `frozen_seen`: only what a range ring shows: a walker is where it was last in the sensor's line of sight (the
      mount, `RING_MOUNT_M` ahead of the centre), and is forgotten once that place is in sight and empty. One never
      seen is not in the model."""

    def __init__(self, kind):
        self.kind, self.remembered = kind, {}

    def believed(self, snapshot, geometry):
        """The walkers' positions and velocities the model starts from."""
        xy, velocity = snapshot['walkers_xy'], snapshot['walkers_velocity']
        if self.kind != 'frozen_seen':
            return xy, velocity if self.kind == 'velocity' else np.zeros_like(xy)
        mount = snapshot['xy']+RING_MOUNT_M*np.array([np.cos(snapshot['yaw']), np.sin(snapshot['yaw'])])
        for k, at in enumerate(xy):
            if geometry.visible(mount, at):
                self.remembered[k] = at.copy()
            elif k in self.remembered and geometry.visible(mount, self.remembered[k]):
                del self.remembered[k]
        kept = np.array([self.remembered[k] for k in sorted(self.remembered)], float).reshape(-1, 2)
        return kept, np.zeros_like(kept)

    def walkers(self, snapshot, xy, yaw, frames, geometry=None):
        at, velocity = self.believed(snapshot, geometry)
        return carried(at, velocity, *xy.shape[:2], geometry)


class RingModel:
    """Walkers that do not react, known from the range ring alone (P20): `ring_frozen` where the tracker has them,
    `ring_velocity` carried on at the tracker's velocity. `observe` takes each frame's scan and pose; the snapshot's
    walkers are not read."""

    def __init__(self, kind):
        self.kind, self.tracker, self.fields = kind, ring_walkers.Tracker(), None

    def bind(self, fields):
        """The layout's wall distances (`planning.fields.Fields`), given by the planner."""
        self.fields = fields

    def observe(self, t, scan, xy, yaw, geometry):
        found = ring_walkers.detect(*scan, xy, yaw, self.fields.wall_clearance)
        self.tracker.update(t, found, ring_walkers.mount_of(xy, yaw), geometry)

    def walkers(self, snapshot, xy, yaw, frames, geometry=None):
        at, velocity = self.tracker.state()
        return carried(at, velocity if self.kind == 'ring_velocity' else np.zeros_like(at), *xy.shape[:2], geometry)


def make_model(name, seed=0):
    if name.startswith('ring_model:'):
        from go2nav.planning.ring_model import LearnedRingModel
        return LearnedRingModel(name.partition(':')[2])
    if name.startswith('objects:'):
        from go2nav.planning.object_model import ObjectModel
        return ObjectModel(name.partition(':')[2])
    if name == 'social_force' or name.startswith('social_force:'):
        from go2nav.planning.lifted_model import SocialForcePlannerModel
        if ':' in name:
            A, B, r_sum = (float(x) for x in name.partition(':')[2].split(','))
            return SocialForcePlannerModel(A=A, B=B, r_sum=r_sum)
        return SocialForcePlannerModel()
    if name.startswith(('lifted_gt:', 'lifted_gt_mean:', 'lifted_gt_off:')):
        from go2nav.planning.lifted_model import LiftedGTPlannerModel
        prefix, _, path = name.partition(':')
        mode = 'mean' if prefix == 'lifted_gt_mean' else ('off' if prefix == 'lifted_gt_off' else 'normal')
        return LiftedGTPlannerModel(path, interaction_mode=mode)
    if name.startswith(('lifted:', 'lifted_mean:', 'lifted_off:')):
        from go2nav.planning.lifted_model import LiftedPlannerModel
        prefix, _, path = name.partition(':')
        mode = 'mean' if prefix == 'lifted_mean' else ('off' if prefix == 'lifted_off' else 'normal')
        return LiftedPlannerModel(path, interaction_mode=mode)
    if name.startswith(('hjepa:', 'hjepa_zeroact:', 'hjepa_l2only:')):
        from go2nav.planning.spatial_hjepa_planner import SpatialHJEPAPlannerModel
        prefix, _, path = name.partition(':')
        mode = 'zero_act' if prefix == 'hjepa_zeroact' else 'normal'
        return SpatialHJEPAPlannerModel(path, mode=mode, use_l3_terminal=(prefix != 'hjepa_l2only'))
    if name.startswith(('mmprob:', 'mmprob_zeroact:', 'mmprob_holdz:')):
        from go2nav.planning.mm_jepa_visual import MMJEPARiskPlannerModel
        prefix, _, path = name.partition(':')
        mode = 'zero_act' if prefix == 'mmprob_zeroact' else ('hold_z' if prefix == 'mmprob_holdz' else 'normal')
        return MMJEPARiskPlannerModel(path, mode=mode, expected_risk=True)
    if name.startswith(('mmrisk:', 'mmrisk_zeroact:', 'mmrisk_holdz:')):
        from go2nav.planning.mm_jepa_visual import MMJEPARiskPlannerModel
        prefix, _, path = name.partition(':')
        mode = 'zero_act' if prefix == 'mmrisk_zeroact' else ('hold_z' if prefix == 'mmrisk_holdz' else 'normal')
        return MMJEPARiskPlannerModel(path, mode=mode, expected_risk=False)
    if name.startswith(('mmjepa:', 'mmjepa_zeroact:', 'mmjepa_holdz:')):
        from go2nav.planning.mm_jepa_visual import MMJEPAVisualPlannerModel
        prefix, _, path = name.partition(':')
        mode = 'zero_act' if prefix == 'mmjepa_zeroact' else ('hold_z' if prefix == 'mmjepa_holdz' else 'normal')
        return MMJEPAVisualPlannerModel(path, mode=mode)
    if name.startswith(('sjepa_cam:', 'sjepa_ring:', 'sjepa_zeroact:', 'sjepa_holdz:')):
        from go2nav.planning.spatial_jepa_visual import SpatialJEPAVisualPlannerModel
        prefix, _, path = name.partition(':')
        ring_fb = prefix == 'sjepa_ring'
        mode = 'zero_act' if prefix == 'sjepa_zeroact' else ('hold_z' if prefix == 'sjepa_holdz' else 'normal')
        return SpatialJEPAVisualPlannerModel(path, mode=mode, ring_fallback=ring_fb)
    if name.startswith(('lifted_visual:', 'lifted_visual_mean:', 'lifted_visual_off:')):
        from go2nav.planning.lifted_visual import LiftedVisualPlannerModel
        prefix, _, path = name.partition(':')
        mode = 'mean' if prefix == 'lifted_visual_mean' else ('off' if prefix == 'lifted_visual_off' else 'normal')
        return LiftedVisualPlannerModel(path, interaction_mode=mode)
    if name.startswith('lifted_ens:'):
        from go2nav.planning.ib_jepa_planner import LiftedEnsemblePlannerModel
        return LiftedEnsemblePlannerModel(name.partition(':')[2])
    if name.startswith('lifted_resquad_c'):
        from go2nav.planning.ib_jepa_planner import LiftedResidualQuadPlannerModel
        prefix, _, path = name.partition(':')
        c_val = float(prefix[len('lifted_resquad_c'):])
        return LiftedResidualQuadPlannerModel(path, quad_c=c_val)
    if name.startswith('cmpc_'):
        import math
        import re
        from go2nav.planning.ib_jepa_planner import IBJEPAPlannerModel, IBJEPAVisualPlannerModel
        prefix, _, path = name.partition(':')
        is_vis = prefix.startswith('cmpc_visual_')
        rest = prefix[len('cmpc_visual_'):] if is_vis else prefix[len('cmpc_'):]
        m_spec = re.fullmatch(r'(?:(ps)_)?(?:(rh(?:[0-9.]+)?)_)?(?:tb(\d+)_)?c([0-9.]+)(?:_(nobayes))?', rest)
        if not m_spec:
            raise ValueError(f'Invalid cmpc spec: {prefix}')
        psafe = m_spec.group(1) == 'ps'
        rh_tok = m_spec.group(2)
        qtau = None if rh_tok is None else (1.6 if rh_tok == 'rh' else float(rh_tok[2:]))
        tb = int(m_spec.group(3)) if m_spec.group(3) else 8
        c_val = float(m_spec.group(4))
        obayes = m_spec.group(5) != 'nobayes'
        cls = IBJEPAVisualPlannerModel if is_vis else IBJEPAPlannerModel
        return cls(path, interaction_mode='normal', risk_mode='multimodal',
                   online_bayes=obayes, quad_scale=c_val / math.sqrt(2.0), quad_tau_s=qtau,
                   contingency_tb=tb, prefix_safe=psafe)
    if name.startswith('ibjepa_c'):
        import math
        from go2nav.planning.ib_jepa_planner import IBJEPAPlannerModel
        prefix, _, path = name.partition(':')
        c_val = float(prefix[len('ibjepa_c'):])
        return IBJEPAPlannerModel(path, interaction_mode='normal', risk_mode='multimodal',
                                  online_bayes=True, quad_scale=c_val / math.sqrt(2.0))
    if name.startswith(('ibjepa:', 'ibjepa_mean:', 'ibjepa_off:', 'ibjepa_nomm:', 'ibjepa_nobayes:', 'ibjepa_quad:',
                        'ibjepa_quad05:', 'ibjepa_rhq:')):
        from go2nav.planning.ib_jepa_planner import IBJEPAPlannerModel
        prefix, _, path = name.partition(':')
        imode = 'mean' if prefix == 'ibjepa_mean' else ('off' if prefix == 'ibjepa_off' else 'normal')
        rmode = 'mean_traj' if prefix == 'ibjepa_nomm' else 'multimodal'
        obayes = prefix != 'ibjepa_nobayes'
        qscale = 1.0 if prefix in ('ibjepa_quad', 'ibjepa_rhq') else (0.5 if prefix == 'ibjepa_quad05' else 0.0)
        qtau = 1.6 if prefix == 'ibjepa_rhq' else None
        return IBJEPAPlannerModel(path, interaction_mode=imode, risk_mode=rmode, online_bayes=obayes,
                                  quad_scale=qscale, quad_tau_s=qtau)
    if name.startswith(('ibjepa_visual:', 'ibjepa_visual_mean:', 'ibjepa_visual_off:', 'ibjepa_visual_nomm:',
                        'ibjepa_visual_nobayes:', 'ibjepa_visual_quad:', 'ibjepa_visual_quad05:',
                        'ibjepa_visual_rhq:', 'ibjepa_visual_adapt:', 'ibjepa_visual_resadapt:')):
        from go2nav.planning.ib_jepa_planner import IBJEPAVisualPlannerModel
        prefix, _, path = name.partition(':')
        imode = 'mean' if prefix == 'ibjepa_visual_mean' else ('off' if prefix == 'ibjepa_visual_off' else 'normal')
        rmode = 'mean_traj' if prefix == 'ibjepa_visual_nomm' else 'multimodal'
        obayes = prefix != 'ibjepa_visual_nobayes'
        qscale = 1.0 if prefix in ('ibjepa_visual_quad', 'ibjepa_visual_rhq') else (0.5 if prefix == 'ibjepa_visual_quad05' else 0.0)
        qtau = 1.6 if prefix == 'ibjepa_visual_rhq' else None
        adapt = prefix == 'ibjepa_visual_adapt'
        radapt = prefix == 'ibjepa_visual_resadapt'
        return IBJEPAVisualPlannerModel(path, interaction_mode=imode, risk_mode=rmode, online_bayes=obayes,
                                        quad_scale=qscale, quad_tau_s=qtau, adaptive_jepa=adapt, adaptive_metric=radapt)
    if name.startswith('modes:') or name.startswith('expect:'):     # expect: a contact priced by its probability
        from go2nav.planning.object_model import ModesModel
        model = ModesModel(name.partition(':')[2])
        model.EXPECT = name.startswith('expect:')
        model.W_STILL = float(os.environ.get('GO2NAV_W_STILL', model.W_STILL))   # the frozen rule: 0 (P22 item 14)
        return model
    if name.startswith('mix:'):                                       # P22 item 12: the true future beside false ones
        from go2nav.planning.mixture import MixtureModel
        return MixtureModel(name.partition(':')[2], seed=seed)
    if name.startswith('dice:'):                                      # P22 item 13: the true rules, new dice only
        from go2nav.planning.mixture import DiceModel
        return DiceModel(name.partition(':')[2], seed=seed)
    if name not in MODELS:
        raise ValueError(f'the model is one of {MODELS} or ring_model:<path>')
    if name.startswith('ring_'):
        return RingModel(name)
    return TrueModel(fresh=name == 'fresh', seed=seed) if name in ('true', 'fresh') else SimpleModel(name)


class Planner:
    def __init__(self, geometry, *, horizon_s, terminal='static', seed=0, model='true', max_speed=None, cells=True,
                 value=None, lateral=True, arrive_m=ARRIVE_M):
        if terminal not in ('static', 'walkers'):
            raise ValueError("terminal is 'static' or 'walkers'")
        self.geometry, self.fields, self.terminal = geometry, Fields(geometry), terminal
        self.frames = int(round(horizon_s/FRAME_S))
        self.model = make_model(model, seed) if isinstance(model, str) else model
        if hasattr(self.model, 'bind'):
            self.model.bind(self.fields)
        self.value = None                     # P22b: a learned value of the state at each tape's end (`planning.value`)
        if value is not None:
            from go2nav.planning.value import Value
            self.value = Value(value) if isinstance(value, (str, os.PathLike)) else value
            self.value.bind(self.fields)
        self.speeds = SPEEDS if max_speed is None else tuple(v*max_speed/SPEEDS[0] for v in SPEEDS)
        self.max_speed, self.use_cells = max_speed, cells
        self.lateral, self.arrive_m = lateral, arrive_m     # P24: no sideways commands, the mission's own arrival
        self.rng = np.random.default_rng(seed)
        self.exact = os.environ.get('GO2NAV_EXACT', '0') == '1'          # P22 item 12: `expected_costs` when set
        self.recover = os.environ.get('GO2NAV_RECOVER', '0') == '1'      # ... with a way out from under the floor
        self.walker_price = float(os.environ['GO2NAV_WALKER_PRICE']) if os.environ.get('GO2NAV_WALKER_PRICE') else None
        self.previous, self.target = None, None
        self.cells = {cell: np.asarray(cell, float)*geometry.pitch for cell in geometry.neighbours}

    def near_cells(self, xy):
        """The cells within `HOPS` passages of the robot's (the nearest cell's centre by distance)."""
        if not self.cells:
            return []
        here = min(self.cells, key=lambda c: float(np.linalg.norm(self.cells[c]-xy)))
        hops = moving.hops_from(self.geometry.neighbours, here)
        return sorted(c for c, h in hops.items() if h <= HOPS)

    def follow(self, start, target, programmes):
        """The tapes of `programmes`, each (cell or None, wait frames, backing allowed, speed): walk to the cell's
        centre if one is given, wait, then make for the target. Returns requests (K, T, 3)."""
        count, frames = len(programmes), self.frames
        stack = [self.fields.static(target)]
        index = {}
        for cell, *_ in programmes:
            if cell is not None and cell not in index:
                index[cell] = len(stack)
                stack.append(self.fields.static(self.cells[cell]))
        stack = np.stack(stack)
        first = np.array([index[p[0]] if p[0] is not None else 0 for p in programmes])
        waits = np.array([p[1] for p in programmes], float)
        backing = np.array([p[2] for p in programmes], bool)
        speed = np.array([p[3] for p in programmes], float)
        mode = np.where(first > 0, 0, np.where(waits > 0, 1, 2))      # 0 to the cell, 1 waiting, 2 to the target
        xy, yaw = np.tile(start['xy'], (count, 1)), np.full(count, float(start['yaw']))
        executed = np.tile(start['executed'], (count, 1)).astype(float)
        requested, rows = np.zeros((count, frames, 3)), np.arange(count)
        target = np.asarray(target, float)
        for t in range(frames):
            field = np.where(mode == 0, first, 0)
            node = self.fields.index(xy)
            here = np.full(count, np.inf)
            for dx in (-1, 0, 1):                                    # the least over the 3 x 3 nodes, as `Fields.value`
                for dy in (-1, 0, 1):
                    j = np.clip(node+(dx, dy), 0, np.array(self.fields.shape)-1)
                    here = np.minimum(here, stack[field, j[:, 0], j[:, 1]])
            ring = self.fields.index(xy[:, None]+RING_M*DIRECTIONS)
            values = stack[field[:, None], ring[..., 0], ring[..., 1]]
            best = values.argmin(1)
            descends = values[rows, best] < here
            mode = np.where((mode == 0) & (here < AT_CELL_M), 1, mode)
            error = wrap(ANGLES[best]-yaw)
            back = backing & (np.abs(error) > 1.75)
            turn = np.where(back, wrap(error-np.pi), error)
            aligned = np.abs(turn) < ALIGNED_RAD
            forward = np.where(back, -REVERSE_M_S, speed)*np.cos(turn)**2*aligned
            command = np.stack((forward, np.zeros(count), np.clip(TURN_GAIN*turn, -.8, .8)), 1)
            command[~descends | ~np.isfinite(here)] = 0.
            offset = target-xy
            distance = np.linalg.norm(offset, axis=1)
            close = (mode == 2) & (distance < NEAR_M) & (here < 2*NEAR_M)
            c, s = np.cos(yaw), np.sin(yaw)
            body = np.stack((c*offset[:, 0]+s*offset[:, 1], -s*offset[:, 0]+c*offset[:, 1]), 1)
            if self.lateral:
                approach = np.stack((np.clip(2*body[:, 0], -REVERSE_M_S, speed), np.clip(2*body[:, 1], -.2, .2),
                                     np.zeros(count)), 1)
            else:                  # P24: no sideways command; turn the body's axis onto the target and close along it,
                bearing = np.where(body[:, 0] >= 0., np.arctan2(body[:, 1], body[:, 0]),   # no slower than the Go2
                                   np.arctan2(-body[:, 1], -body[:, 0]))                   # executes (MIN_APPROACH)
                closing = np.sign(body[:, 0])*np.maximum(np.abs(2*body[:, 0]), MIN_APPROACH_M_S)
                approach = np.stack((np.clip(closing, -REVERSE_M_S, speed)*np.cos(bearing)**2, np.zeros(count),
                                     np.clip(TURN_GAIN*bearing, -.8, .8)), 1)
                approach[distance < self.arrive_m] = 0.
            approach[distance < self.arrive_m/2] = 0.
            command = np.where(close[:, None], approach, command)
            command[mode == 1] = 0.
            waits = np.where(mode == 1, waits-1, waits)
            mode = np.where((mode == 1) & (waits <= 0), 2, mode)
            requested[:, t] = command
            executed = limit(command, executed)
            xy, yaw = advance(xy, yaw, executed)
        return requested

    def proposals(self, snapshot, target):
        """The proposed tapes (K, T, 3) of requests and a name for each."""
        frames = self.frames
        speeds = self.speeds
        programmes = [(None, 0, backing, speed) for speed in speeds for backing in (False, True)]
        names = [f'target{"_backing" if backing else ""}@{speed:g}' for speed in speeds for backing in (False, True)]
        programmes.append((None, frames, False, speeds[0]))
        names.append('hold')
        waits = sorted({min(int(round(w/FRAME_S)), frames) for w in WAITS_S})
        for cell in self.near_cells(snapshot['xy']) if self.use_cells else ():
            for wait in waits:
                for backing in (False, True):
                    programmes.append((cell, wait, backing, speeds[0]))
                    names.append(f'cell{cell}_wait{wait*FRAME_S:g}{"_backing" if backing else ""}')
        tapes = [self.follow(snapshot, target, programmes)]
        bases = [tapes[0][0]]
        if self.previous is not None:
            shifted = np.concatenate((self.previous[REPLAN_FRAMES:], np.repeat(self.previous[-1:], REPLAN_FRAMES, 0)))
            tapes.append(shifted[None])
            names.append('previous')
            bases.append(shifted)
        knots = np.arange(0, frames+KNOT_FRAMES, KNOT_FRAMES)
        noise = self.rng.normal(size=(GAUSSIANS, len(knots), 3))*SIGMA
        steps = np.arange(frames)
        smooth = np.stack([np.stack([np.interp(steps, knots, noise[g, :, a]) for a in range(3)], 1)
                           for g in range(GAUSSIANS)])
        if not self.lateral:
            smooth[..., 1] = 0.
        tapes.append(np.stack([bases[g % len(bases)] for g in range(GAUSSIANS)])+smooth)
        names += [f'gaussian{g}' for g in range(GAUSSIANS)]
        requested = np.concatenate(tapes)
        if self.max_speed is not None:                                 # the handicapped robot: no faster than this
            requested[..., 0] = np.clip(requested[..., 0], -min(REVERSE_M_S, self.max_speed), self.max_speed)
        return requested, names

    def costs(self, snapshot, target, requested):
        """Each tape's cost and its terms (see the module docstring)."""
        count, frames = requested.shape[:2]
        xy, yaw = integrate(snapshot, requested)
        walls = self.fields.wall_clearance(kin.body_points(xy, yaw)).min(-1)                    # (K, T)
        breach = walls < FLOOR_M
        alive = np.where(breach.any(1), breach.argmax(1)+1, frames)          # frames worth stepping the walkers for
        extra = dict(requested=requested) if getattr(self.model, 'takes_tapes', False) else {}
        walkers = self.model.walkers(snapshot, xy, yaw, alive, self.geometry, **extra)
        weights = getattr(self.model, 'weights', None)
        if (walkers.shape[2] and (weights is not None or self.exact)) or self.value is not None:
            # a model of several futures (`weights`), in expectation worked out; with `exact` a model of one future too,
            # each walker's at weight 1 (P22 items 12-14); with P22b's value, always
            if self.value is not None and not self.exact:
                raise ValueError("P22b's value is read under the frozen rule (GO2NAV_EXACT=1)")
            groups = self.model.groups if weights is not None else np.arange(walkers.shape[2])
            weights = weights if weights is not None else np.ones((count, walkers.shape[2]))
            c_info = getattr(self.model, 'contingency_info', None)
            if c_info is not None and self.value is None:
                from go2nav.planning.contingency import contingency_costs
                return contingency_costs(self, snapshot, target, requested, xy, yaw, walls, walkers, weights, groups, c_info)
            return self.expected_costs(snapshot, target, xy, yaw, walls, walkers, weights, groups)
        clearance = walls
        if hasattr(self.model, 'walker_risk') and getattr(self.model, 'expected_risk', False):
            r_extra = dict(extra, target=target) if getattr(self.model, 'uses_target', False) else extra
            r_out = self.model.walker_risk(snapshot, xy, yaw, alive, self.geometry, **r_extra)
            if len(r_out) == 5:
                p_breach, p_soft, gap, p_sealed, excess_m = r_out
            else:
                p_breach, p_soft, gap = r_out
                p_sealed = excess_m = None
            return self.expected_risk_costs(snapshot, target, xy, yaw, walls, p_breach, p_soft, gap,
                                            p_sealed=p_sealed, excess_m=excess_m)
        if hasattr(self.model, 'walker_clearance'):
            gap = self.model.walker_clearance(snapshot, xy, yaw, alive, self.geometry, **extra)
            clearance = np.minimum(walls, gap)
        elif walkers.shape[2]:
            gap = kin.rectangle_gap(walkers, xy[:, :, None], yaw[:, :, None]).min(-1)-moving.RADIUS_M
            clearance = np.minimum(walls, gap)
        breach = clearance < FLOOR_M
        breached = breach.any(1)
        first = np.where(breached, breach.argmax(1), frames)
        counted = np.arange(frames)[None] < first[:, None]
        away = np.linalg.norm(xy-np.asarray(target, float), axis=-1) > self.arrive_m
        time = (away & counted).sum(1)*FRAME_S
        soft = (np.clip((SOFT_M-clearance)/(SOFT_M-FLOOR_M), 0., 1.)*counted).sum(1)*FRAME_S*CLEARANCE_RATE
        end = xy[:, -1]
        static = self.fields.value(self.fields.static(target), end)
        left, sealed = static.copy(), np.zeros(count, bool)
        ends = getattr(self.model, 'ends', None)             # a model of several futures: each walker at its likeliest
        ends = walkers[:, -1] if ends is None else ends
        if self.terminal == 'walkers' and walkers.shape[2]:
            for k in np.flatnonzero(~breached):
                value = float(self.fields.value(self.fields.with_walkers(target, ends[k]), end[k:k+1])[0])
                sealed[k] = not np.isfinite(value)
                left[k] = static[k] if sealed[k] else value
        left = np.where(np.isfinite(left), left, 1e3)
        progress = left/V_REF+SEALED_S*sealed
        discard = np.where(breached, DISCARD*(2-first/frames), 0.)
        total = time+soft+progress+discard
        return total, dict(time=time, clearance=soft, progress=progress, sealed=sealed, breached=breached,
                           minimum_clearance=np.where(counted, clearance, np.inf).min(1))

    def expected_costs(self, snapshot, target, xy, yaw, walls, walkers, weights, groups, ends=None):
        """P22 item 12: the true model's rule in expectation over a model of several futures, worked out over every
        joint future rather than drawn, the walkers taken as independent. The breach comes at the
        wall's first frame or a walker's, whichever is first; S(t), the chance that none has come by frame t, is the
        product over walkers of one less the weight of their futures within the floor by then. In expectation: the
        breach cost over its frame (`DISCARD`, the later the cheaper), the time and clearance of each frame times S(t)
        (clearance from the nearest: a frame's worst of the walls and each walker's expected nearness), and the
        distance left, through the walkers where the likeliest futures leave them if none breaches (`ends`), else
        through the walls alone. With one future, the true model's rule exactly. With `recover`, a walker already under
        the floor counts only when a tape goes nearer (the expected-cost rule's way out). `ends` (K, n, 2): where the
        walkers end up for the distance left, in place of the model's (`eval.contact_calibration` costs the truth)."""
        count, frames = xy.shape[:2]
        gaps = kin.rectangle_gap(walkers, xy[:, :, None], yaw[:, :, None])-moving.RADIUS_M          # (K, T, J)
        if self.recover:
            now = kin.rectangle_gap(walkers[:, 0], snapshot['xy'], snapshot['yaw'])-moving.RADIUS_M  # (K, J)
            floor = np.minimum(FLOOR_M, now-.005)[:, None]
        else:
            floor = FLOOR_M
        hits = np.maximum.accumulate(gaps < floor, 1)
        w = np.clip(np.asarray(weights, float), 0., None)
        softs = np.clip((SOFT_M-gaps)/(SOFT_M-FLOOR_M), 0., 1.)                                    # (K, T, J)
        clear, nearness = np.ones((count, frames)), np.zeros((count, frames))
        for g in np.unique(groups):
            members = groups == g
            total = w[:, members].sum(1, keepdims=True)
            share = np.where(total > 0, w[:, members]/np.where(total > 0, total, 1.), 0.)            # (K, m)
            clear = clear*(1.-np.clip((share[:, None]*hits[..., members]).sum(-1), 0., 1.))
            nearness = np.maximum(nearness, (share[:, None]*softs[..., members]).sum(-1))
        wall_breach = walls < FLOOR_M
        wall_first = np.where(wall_breach.any(1), wall_breach.argmax(1), frames)
        survive = np.where(np.arange(frames)[None] < wall_first[:, None], clear, 0.)                # S(t)
        before = np.concatenate((np.ones((count, 1)), survive[:, :-1]), 1)
        breach_at = before-survive                                                                  # P(first at t)
        late = (2-np.arange(frames)/frames)[None]
        walker = np.arange(frames)[None] < wall_first[:, None]           # before the wall's frame: a walker's breach
        price = DISCARD if self.walker_price is None else self.walker_price
        discard = (np.where(walker, price, DISCARD)*breach_at*late).sum(1)
        away = np.linalg.norm(xy-np.asarray(target, float), axis=-1) > self.arrive_m
        time = (survive*away).sum(1)*FRAME_S
        wall_soft = np.clip((SOFT_M-walls)/(SOFT_M-FLOOR_M), 0., 1.)
        soft = (survive*np.maximum(wall_soft, nearness)).sum(1)*FRAME_S*CLEARANCE_RATE
        end = xy[:, -1]
        static = self.fields.value(self.fields.static(target), end)
        aware, sealed_aware = static.copy(), np.zeros(count, bool)
        if self.terminal == 'walkers':
            ends = getattr(self.model, 'ends', None) if ends is None else ends
            ends = walkers[:, -1] if ends is None else ends
            for k in range(count):
                value = float(self.fields.value(self.fields.with_walkers(target, ends[k]), end[k:k+1])[0])
                sealed_aware[k] = not np.isfinite(value)
                aware[k] = static[k] if sealed_aware[k] else value
        static, aware = np.where(np.isfinite(static), static, 1e3), np.where(np.isfinite(aware), aware, 1e3)
        clean = survive[:, -1]                                                                      # no breach at all
        terminal = aware/V_REF+SEALED_S*sealed_aware                  # the distance term where no breach comes
        progress = (1.-clean)*static/V_REF+clean*terminal
        if self.value is not None:            # P22b: the learned correction to the distance term, where none breaches
            progress = progress+clean*self.value.correction(target, end, yaw[:, -1], walkers, terminal)
        breached = clean < .5
        nearest = np.where(w[:, None] > 0, gaps, np.inf).min(-1) if gaps.shape[-1] else np.full_like(walls, np.inf)
        minimum = np.minimum(walls, nearest).min(1)
        return time+soft+progress+discard, dict(time=time, clearance=soft, progress=progress,
                                                sealed=sealed_aware & ~breached, breached=breached,
                                                minimum_clearance=minimum, clean=clean, terminal=terminal)

    def expected_risk_costs(self, snapshot, target, xy, yaw, walls, p_breach, p_soft, gap,
                            p_sealed=None, excess_m=None):
        """Expected-cost rule directly over frozen-latent walker breach/soft probabilities `(K, T)`
        plus optional frozen H-JEPA terminal corridor-sealing `(p_sealed, excess_m)`."""
        count, frames = xy.shape[:2]
        pb = np.clip(np.asarray(p_breach, float), 0.0, 1.0)
        ps = np.clip(np.asarray(p_soft, float), 0.0, 1.0)
        gp = np.asarray(gap, float)
        cum_breach = np.maximum.accumulate(pb, axis=1)
        clear = 1.0 - cum_breach
        wall_breach = walls < FLOOR_M
        wall_first = np.where(wall_breach.any(1), wall_breach.argmax(1), frames)
        survive = np.where(np.arange(frames)[None] < wall_first[:, None], clear, 0.0)
        before = np.concatenate((np.ones((count, 1)), survive[:, :-1]), axis=1)
        breach_at = np.clip(before - survive, 0.0, 1.0)
        late = (2.0 - np.arange(frames) / frames)[None]
        walker = np.arange(frames)[None] < wall_first[:, None]
        price = 300.0 if self.walker_price is None else self.walker_price
        discard = (np.where(walker, price, DISCARD) * breach_at * late).sum(1)
        away = np.linalg.norm(xy - np.asarray(target, float), axis=-1) > self.arrive_m
        time = (survive * away).sum(1) * FRAME_S
        wall_soft = np.clip((SOFT_M - walls) / (SOFT_M - FLOOR_M), 0.0, 1.0)
        gap_soft = np.clip((SOFT_M - gp) / (SOFT_M - FLOOR_M), 0.0, 1.0)
        nearness = np.maximum(ps, gap_soft)
        soft = (survive * np.maximum(wall_soft, nearness)).sum(1) * FRAME_S * CLEARANCE_RATE
        end = xy[:, -1]
        static = self.fields.value(self.fields.static(target), end)
        static = np.where(np.isfinite(static), static, 1e3)
        clean = survive[:, -1]
        progress = static / V_REF
        sealed_flag = np.zeros(count, bool)
        if p_sealed is not None:
            psl = np.clip(np.asarray(p_sealed, float), 0.0, 1.0)
            sealed_price = float(os.environ.get('GO2NAV_SEALED_PRICE', '120.0'))
            progress = progress + clean * sealed_price * psl
            sealed_flag = (psl > 0.5) & (clean >= 0.5)
        if excess_m is not None:
            ex = np.clip(np.asarray(excess_m, float), 0.0, 6.0)
            progress = progress + clean * (ex / V_REF)
        term_soft_s = float(os.environ.get('GO2NAV_TERMINAL_SOFT_S', '0.0'))
        if term_soft_s > 0.0:
            term_block = np.maximum(ps[:, -1], np.clip((1.2 - gp[:, -1]) / 1.0, 0.0, 1.0))
            progress = progress + clean * term_soft_s * term_block
        breached = clean < 0.5
        minimum = np.minimum(walls, gp).min(1)
        return time + soft + progress + discard, dict(
            time=time, clearance=soft, progress=progress,
            sealed=sealed_flag, breached=breached,
            minimum_clearance=minimum, clean=clean, terminal=progress,
        )

    def choose(self, total, terms):
        """The tape taken: the cheapest (P22b's data explore by overriding this)."""
        return int(total.argmin())

    def plan(self, snapshot, target):
        """The next `REPLAN_FRAMES` requests (n, 3) from the world's snapshot towards `target`, and what was chosen."""
        target = np.asarray(target, float)
        if self.target is None or not np.array_equal(target, self.target):
            self.previous, self.target = None, target.copy()
        requested, names = self.proposals(snapshot, target)
        total, terms = self.costs(snapshot, target, requested)
        k = self.choose(total, terms)
        self.previous = requested[k]
        return requested[k, :REPLAN_FRAMES].astype(np.float32), dict(
            chosen=names[k], cost=float(total[k]), proposals=len(names), sealed=bool(terms['sealed'][k]),
            breached=bool(terms['breached'][k]), all_breached=bool(terms['breached'].all()),
            **{key: float(terms[key][k]) for key in ('time', 'clearance', 'progress')})

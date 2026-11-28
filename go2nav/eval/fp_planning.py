"""P114 (docs/dynamic/PLAN.md P114, approved 28 November): the first-person planning test, M3b in first person.

    python -m go2nav.eval.fp_planning run --forecaster truth|marginal|slots_cv|jepa|jepa_mean --out FILE
        [--world RUN/world.pt] [--episodes 1000]

**The task:** P86's all-yielding tasks (`slot_planning.hard_tasks`: the robot at the left edge, the goal straight
across, three obstacles within 6 px of the line, two bars), every obstacle YIELDING, kinds hidden, LIMIT steps. The
robot is the camera, facing the goal at the start; the arena's floor has P43's specks.

**Perception, as the robot runs it** (`Perceiver`): each frame rendered at the encoder's size, encoded by the frozen
DINOv2 ViT-S/14, and P98b round 2's slots carried from frame to frame. Each slot's objectness from P115's head (learned
from the robot's own interventions, no labels); the obstacle slots are those above OBJECT, in use.

**The planner** (`plan`): P86's CEM (SAMPLES tapes, ITERATIONS rounds, ELITES kept, HORIZON steps, replanning every
step) over body-frame command tapes (forward, sideways, turn), the turn within TURN and each step clipped to 3 px as the
robot executes it. A tape's cost is P86's: the robot's predicted distance to the goal at the tape's end, plus
CLEARANCE_COST times the sum over steps and obstacles of how far the predicted gap falls under CLEARANCE_PX. The robot's
own path comes from its commands (its odometry, exact).

**The forecasters,** each mapping the moment and the tapes to the robot's path and the obstacles' world positions:
- `truth`: the simulator from a copy of the state (the ceiling); `marginal`: the same with each obstacle's kind set to
  each of the three, averaged (the fair ceiling for a model that cannot know the kinds);
- `slots_cv`: the obstacle slots' last two observed places lifted to the world (bearing from the column through the
  lens, distance from the apparent size, at the robot's known poses), then constant velocity;
- `jepa`: the world model (a size-channel model, P114a or P115b) rolled out along each tape from the slots' history;
  each predicted column and size lifted to the world at the robot's predicted pose;
- `jepa_mean`: P89c's ablation, each obstacle's predicted world position replaced by its mean over the task's tapes
  (the part common to every plan).

**Distance from apparent size** (a stated harness calibration, fitted once on the training split's labels, PLAN
P114): log distance = SIZE_SLOPE * log(mass + 1) + SIZE_OFFSET, within about 11%. The world model never sees it.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from go2nav.eval.slot_planning import hard_tasks
from go2nav.eval.toy_planning import CLEARANCE_COST, CLEARANCE_PX, ELITES, HORIZON, ITERATIONS, REACHED_PX, SAMPLES, SEED
from go2nav.sim import first_person as fp
from go2nav.sim import reactive_balls as world
from go2nav.sim.balls import HIGH, LOW

LIMIT, FAR, OBJECT, IN_USE = 48, 1000., .5, 1.
SIZE_SLOPE, SIZE_OFFSET = -.5794, 6.3578
SLOTS = 'outputs/learned_slots/runs/p98b2/model.pt'
HEAD = 'outputs/learned_slots/diagnosis/p115_head.pt'
SPAN = np.array((3., 3., fp.TURN))                         # each command part's range
MEMORY_FRACTION, CHUNK = .80, 16384


def tasks(start, n, seed_tag=114):
    """P86's all-yielding tasks in first person: (state, goal, bars, heading, specks)."""
    rng = np.random.default_rng((SEED, seed_tag, start))
    state, goal, bars = hard_tasks(rng, n)
    state.kind[:] = world.YIELDING
    heading = np.zeros(n)                                   # facing the goal, straight across
    specks = rng.uniform(0, world.SIZE, (n, world.SPECKS, 2))
    return state, goal, bars, heading, specks


def drive_path(agent, heading, tapes):
    """The robot's positions (N, C, H, 2) and headings (N, C, H) along command tapes (N, C, H, 3) from (N, 2), (N,), its
    odometry: each step as `first_person.drive` executes it, held within the arena's walls."""
    n, c, h, _ = tapes.shape
    xy, hd = np.repeat(agent, c, 0).astype(np.float64), np.repeat(heading, c).astype(np.float64)
    pos, head = [], []
    for k in range(h):
        step, _, hd = fp.drive(tapes[:, :, k].reshape(n*c, 3), hd)
        xy = np.clip(xy+step, LOW, HIGH)
        pos.append(xy.reshape(n, c, 2)), head.append(hd.reshape(n, c))
    return np.stack(pos, 2), np.stack(head, 2)


def executed(tapes):
    """Command tapes (..., 3) as the robot executes them: forward and sideways scaled so the step is at most 3 px (as
    `first_person.drive` clips it), the turn kept. The world model was trained on executed commands."""
    norm = np.linalg.norm(tapes[..., :2], axis=-1, keepdims=True)
    scale = np.minimum(1., 3./np.maximum(norm, 1e-9))
    return np.concatenate((tapes[..., :2]*scale, tapes[..., 2:]), -1)


def distance_of(size):
    """The distance (px) from a slot's size channel, log(mass + 1)."""
    return np.exp(SIZE_SLOPE*size+SIZE_OFFSET)


def lift(agent, heading, column, distance):
    """View columns and distances to world points, seen from robots at `agent` (..., 2) facing `heading` (...): the
    bearing through the lens (positive right), then the distance along it. Inverse of `first_person.project`'s
    column for a point at that distance."""
    bearing = np.arctan((column-world.SIZE/2)/fp.F)
    angle = heading+bearing                                 # world coordinates have y down: right is heading + 90 degrees
    return agent+distance[..., None]*np.stack((np.cos(angle), np.sin(angle)), -1)


def cost(agent, obstacles, goal):
    """P86's cost: tapes' robot paths (N, C, H, 2) and obstacles (N, C, H, K, 2), goals (N, 2) to (N, C)."""
    reach = np.linalg.norm(agent[:, :, -1]-goal[:, None], axis=-1)
    gap = np.linalg.norm(obstacles-agent[..., None, :], axis=-1)
    return reach+CLEARANCE_COST*np.clip(CLEARANCE_PX-gap, 0, None).sum((-1, -2))


def plan(forecast, moment, goal, rng, active=None):
    """CEM over body-frame command tapes: each task's first command (N, 3).
    When `active` (N,) bool is given, only active tasks are sent to `forecast` while drawing the full-batch noise
    tensor so per-task RNG streams remain identical to running all N tasks."""
    n = len(goal)
    if active is None:
        idx = None
        m_act, g_act, m_n = moment, goal, n
    else:
        idx = np.flatnonzero(active)
        if not len(idx):
            rng.normal(size=(ITERATIONS, n, SAMPLES, HORIZON, 3))
            return np.zeros((n, 3))
        m_act = dict(agent=moment['agent'][idx], heading=moment['heading'][idx], idx=idx)
        g_act, m_n = goal[idx], len(idx)
    to = g_act-m_act['agent']
    bearing = np.arctan2(to[:, 1], to[:, 0])-m_act['heading']
    bearing = (bearing+np.pi) % (2*np.pi)-np.pi
    mean = np.zeros((m_n, HORIZON, 3))
    mean[..., 0], mean[..., 2] = SPAN[0], np.clip(bearing, -fp.TURN, fp.TURN)[:, None]
    std = np.broadcast_to(SPAN/2, (m_n, HORIZON, 3)).copy()
    best, best_cost = mean.copy(), np.full(m_n, np.inf)
    for _ in range(ITERATIONS):
        noise = rng.normal(size=(n, SAMPLES, HORIZON, 3))
        if idx is not None:
            noise = noise[idx]
        tapes = np.clip(mean[:, None]+std[:, None]*noise, -SPAN, SPAN)
        tapes[:, 0] = np.clip(mean, -SPAN, SPAN)
        agent, obstacles = forecast(m_act, tapes)
        c = cost(agent, obstacles, g_act)
        order = np.argsort(c, 1)[:, :ELITES]
        elite = np.take_along_axis(tapes, order[:, :, None, None], 1)
        mean, std = elite.mean(1), elite.std(1)+.05*SPAN
        better = c[np.arange(m_n), order[:, 0]] < best_cost
        best[better] = tapes[np.arange(m_n), order[:, 0]][better]
        best_cost = np.minimum(best_cost, c[np.arange(m_n), order[:, 0]])
    if idx is None:
        return best[:, 0]
    out = np.zeros((n, 3))
    out[idx] = best[:, 0]
    return out


# -- perception -------------------------------------------------------------------------------------------------------

class Perceiver:
    """The frozen encoder and P98b round 2's slots carried through each task as the robot would run them, with each
    slot's objectness from P115's head."""

    def __init__(self, device, slots=SLOTS, head=HEAD):
        from go2nav.data.first_person_features import load_encoder
        from go2nav.eval.feature_slot_bench import load_any
        self.device, self.encoder, self.model = device, load_encoder(device), load_any(slots, device)
        h = torch.load(head, map_location='cpu', weights_only=False)
        self.head = torch.nn.Sequential(torch.nn.Linear(128, 128), torch.nn.GELU(), torch.nn.Linear(128, 128), torch.nn.GELU(),
                                        torch.nn.Linear(128, 1)).to(device)
        self.head.load_state_dict(h['model'])
        self.mu, self.sd = h['mu'].to(device), h['sd'].to(device)
        grid, cell = 16, world.SIZE/16
        centre = (torch.arange(grid, device=device, dtype=torch.float32)+.5)*cell
        self.xy, self.cell = torch.stack((centre.repeat(grid), centre.repeat_interleave(grid)), -1), cell
        self.slots, self.vectors, self.positions, self.masses = None, [], [], []

    @torch.no_grad()
    def observe(self, frames):
        """Frames (N, 224, 224, 3) uint8: one more frame of slots for every task."""
        from go2nav.data.first_person_features import encode
        x = torch.as_tensor(encode(self.encoder, frames, self.device), device=self.device).float()[:, None]
        z, _ = self.model(x, slots=self.slots, generator=torch.Generator(device=self.device).manual_seed(0))
        _, _, masks = self.model.decode(z)
        m = masks[:, -1].float()                                                         # (N, K, 256)
        mass = m.sum(-1)
        self.vectors.append(z[:, -1].float()), self.masses.append(mass*self.cell**2)
        self.positions.append(m@self.xy/mass.clamp(min=1e-6)[..., None])
        self.slots = z[:, -1]

    def last(self, k):
        """The last k frames' vectors (N, k, K, 128), positions (N, k, K, 2) and masses (N, k, K), the first repeated
        when the task has run fewer."""
        out = []
        for seq in (self.vectors, self.positions, self.masses):
            s = seq[-k:]
            out.append(torch.stack([s[0]]*(k-len(s))+s, 1))
        return out

    @torch.no_grad()
    def obstacles(self):
        """Which slots are obstacles now (N, K): in use and above OBJECT by the objectness head."""
        g = self.head((self.vectors[-1]-self.mu)/self.sd)[..., 0]
        return ((g > OBJECT) & (self.masses[-1] >= IN_USE)).cpu().numpy()


def frames_of(state, heading, bars, specks, device):
    from go2nav.data.first_person_features import IMAGE
    img = fp.render(state.agent, heading, state.obstacle, state.active, bars, specks, device, image=IMAGE, supersample=(2, 2))
    return img if isinstance(img, np.ndarray) else img.cpu().numpy()


# -- forecasters ------------------------------------------------------------------------------------------------------

def truth_forecaster(state, kinds=None):
    """The simulator from copies of each task's state, the tapes driven as the robot executes them; `kinds` overrides
    every obstacle's kind (for `marginal`)."""
    def forecast(moment, tapes):
        n, c, h, _ = tapes.shape
        idx = moment.get('idx')
        base = np.arange(n) if idx is None else np.asarray(idx)
        s = state.take(np.repeat(base, c))
        if kinds is not None:
            s.kind[:] = kinds
        hd = np.repeat(moment['heading'], c).astype(np.float64)
        agent, obstacles = [], []
        for k in range(h):
            step, _, hd = fp.drive(tapes[:, :, k].reshape(n*c, 3), hd)
            s = world.step(s, step)
            agent.append(s.agent), obstacles.append(np.where(s.active[..., None], s.obstacle, FAR))
        return np.stack(agent, 1).reshape(n, c, h, 2), np.stack(obstacles, 1).reshape(n, c, h, world.K, 2)
    return forecast


def marginal_forecaster(state):
    def forecast(moment, tapes):
        outs = [truth_forecaster(state, kind)(moment, tapes) for kind in (world.INDIFFERENT, world.YIELDING, world.PAUSING)]
        return np.mean([o[0] for o in outs], 0), np.mean([o[1] for o in outs], 0)
    return forecast


def slots_cv_forecaster(perceiver, poses, still=False):
    """Constant velocity on the obstacle slots lifted to the world at the robot's known poses (the fair baseline);
    `still`: each obstacle held where it is now (a reference)."""
    def forecast(moment, tapes):
        idx = moment.get('idx')
        _, p, m = (x.cpu().numpy() for x in perceiver.last(2))
        (a0, h0), (a1, h1) = poses[-2], poses[-1]
        keep = perceiver.obstacles()
        if idx is not None:
            p, m, a0, h0, a1, h1, keep = p[idx], m[idx], a0[idx], h0[idx], a1[idx], h1[idx], keep[idx]
        w0 = lift(a0[:, None], h0[:, None], p[:, 0, :, 0], distance_of(np.log(m[:, 0]+1.)))
        w1 = lift(a1[:, None], h1[:, None], p[:, 1, :, 0], distance_of(np.log(m[:, 1]+1.)))     # (N, K, 2)
        steps = np.arange(1, tapes.shape[2]+1)[None, None, :, None, None]
        o = w1[:, None, None]+(0. if still else steps*(w1-w0)[:, None, None])
        o = np.where(keep[:, None, None, :, None], o, FAR)
        agent, _ = drive_path(moment['agent'], moment['heading'], tapes)
        return agent, np.broadcast_to(o, (*tapes.shape[:3], *w1.shape[1:]))
    return forecast


def blind_forecaster():
    """No obstacles at all: how far the task goes on the robot's own path alone (a reference)."""
    def forecast(moment, tapes):
        agent, _ = drive_path(moment['agent'], moment['heading'], tapes)
        return agent, np.full((*tapes.shape[:3], world.K, 2), FAR)
    return forecast


def load_world(world_path, device):
    """Load a trained `SlotWorldModel` once per run."""
    from go2nav.models.slot_world import SlotWorldConfig, SlotWorldModel
    st = torch.load(world_path, map_location='cpu', weights_only=False)
    model = SlotWorldModel(SlotWorldConfig(**st['config'])).to(device)
    model.load_state_dict(st['model'])
    return model.eval()


def jepa_forecaster(perceiver, model, device, commands, mean=False):
    """The world model rolled out along each tape from the slots' history; columns and sizes lifted to the world at the
    robot's predicted poses. `mean`: P89c's ablation, each obstacle's world position averaged over the tapes."""
    from go2nav.models.slot_world import rollout_state, slot_state
    if isinstance(model, (str, Path)):
        model = load_world(model, device)
    assert model.config.size_channel, 'the planning test reads the forecast size: a size-channel world model'
    n_hist = model.config.history

    @torch.no_grad()
    def forecast(moment, tapes):
        n, c, h, _ = tapes.shape
        idx = moment.get('idx')
        v, p, m = perceiver.last(n_hist)
        past = commands[-(n_hist-1):] if commands else []
        past = np.stack([np.zeros((v.shape[0], 3))]*(n_hist-1-len(past))+list(past), 1) if n_hist > 1 else np.zeros((v.shape[0], 0, 3))
        keep = perceiver.obstacles()
        if idx is not None:
            v, p, m, past, keep = v[idx], p[idx], m[idx], past[idx], keep[idx]
        v = torch.cat((v, torch.log(m+1.)[..., None]), -1)                              # the size channel
        states = slot_state(model, v, p).repeat_interleave(c, 0)
        acts = torch.as_tensor(np.concatenate((np.repeat(past, c, 0), executed(tapes).reshape(n*c, h, 3)), 1), dtype=torch.float32,
                               device=device)
        rolled = torch.cat([rollout_state(model, states[i:i+CHUNK], acts[i:i+CHUNK], h)
                            for i in range(0, n*c, CHUNK)]).cpu().numpy()                    # (N C, H, K, D + 2)
        column = rolled[..., -2]*model.config.size
        size = np.clip(rolled[..., -3], 0., 10.)
        agent, heading = drive_path(moment['agent'], moment['heading'], tapes)
        o = lift(agent[..., None, :], heading[..., None], column.reshape(n, c, h, -1), distance_of(size).reshape(n, c, h, -1))
        if mean:
            o = np.broadcast_to(o.mean(1, keepdims=True), o.shape)
        return agent, np.where(keep[:, None, None, :, None], o, FAR)
    return forecast


def load_lifted_world(world_path, device):
    """Load a trained `LiftedWorldModel` (P116, Option A) once per run."""
    from go2nav.models.lifted_world import LiftedWorldConfig, LiftedWorldModel
    st = torch.load(world_path, map_location='cpu', weights_only=False)
    model = LiftedWorldModel(LiftedWorldConfig(**st['config'])).to(device)
    model.load_state_dict(st['model'])
    return model.eval()


def lifted_jepa_forecaster(perceiver, model, device, poses, mean=False):
    """P116 (Option A): `LiftedWorldModel` rolled out in the moment-local ground frame. Receives the exact same lifted
    slot observations and objectness filter as `slots_cv`; `mean` runs the unconfounded P89c reaction ablation."""
    from go2nav.models.lifted_world import from_local, to_local
    if isinstance(model, (str, Path)):
        model = load_lifted_world(model, device)
    n_hist = model.config.history

    @torch.no_grad()
    def forecast(moment, tapes):
        n, c, h, _ = tapes.shape
        idx = moment.get('idx')
        v, p, m = perceiver.last(n_hist)
        past = poses[-n_hist:]
        past = [past[0]]*(n_hist-len(past))+list(past)
        past_ag = np.stack([x[0] for x in past], 1)                                          # (N_all, H, 2)
        past_hd = np.stack([x[1] for x in past], 1)                                          # (N_all, H)
        keep = perceiver.obstacles()
        if idx is not None:
            v, p, m, past_ag, past_hd, keep = v[idx], p[idx], m[idx], past_ag[idx], past_hd[idx], keep[idx]
        p_np, m_np = p.cpu().numpy().astype(np.float64), m.cpu().numpy().astype(np.float64)
        hist_w = lift(past_ag[:, :, None].astype(np.float64), past_hd[:, :, None].astype(np.float64),
                      p_np[..., 0], distance_of(np.log(m_np+1.))).astype(np.float32)         # (N, H, K, 2)
        agent, _ = drive_path(moment['agent'], moment['heading'], tapes)                     # (N, C, h, 2)
        orig = torch.as_tensor(moment['agent'], dtype=torch.float32, device=device)          # (N, 2)
        h0 = torch.as_tensor(moment['heading'], dtype=torch.float32, device=device)          # (N,)
        hist_p_loc = to_local(torch.from_numpy(hist_w).to(device), orig[:, None, None], h0[:, None, None])
        past_r_loc = to_local(torch.as_tensor(past_ag, dtype=torch.float32, device=device), orig[:, None], h0[:, None])
        fut_r_loc = to_local(torch.as_tensor(agent, dtype=torch.float32, device=device),
                             orig[:, None, None], h0[:, None, None])
        rposes = torch.cat((past_r_loc[:, None].expand(-1, c, -1, -1), fut_r_loc), 2).reshape(n*c, n_hist+h, 2)
        hv = v.repeat_interleave(c, 0)
        hp = hist_p_loc.repeat_interleave(c, 0)
        model.interaction_mode = 'mean' if mean else 'normal'
        model.response_group = c
        step_chunk = max(c, (CHUNK//c)*c)
        out = [model.rollout(hv[i:i+step_chunk], hp[i:i+step_chunk], rposes[i:i+step_chunk], h)[1]
               for i in range(0, n*c, step_chunk)]
        pred_loc = torch.cat(out, 0).reshape(n, c, h, -1, 2)
        o = from_local(pred_loc, orig[:, None, None, None], h0[:, None, None, None]).cpu().numpy()
        model.interaction_mode = 'normal'
        return agent, np.where(keep[:, None, None, :, None], o, FAR)
    return forecast


# -- the loop ---------------------------------------------------------------------------------------------------------

def run(name, episodes, out, world_path=None, batch=100, limit=LIMIT, seed_tag=114):
    device = torch.device('cuda')
    torch.cuda.set_per_process_memory_fraction(MEMORY_FRACTION)
    rng = np.random.default_rng(SEED+seed_tag)
    results = []
    perceive = name in ('slots_cv', 'slots_still', 'jepa', 'jepa_mean', 'lifted_jepa', 'lifted_jepa_mean')
    world_model = load_world(world_path, device) if name in ('jepa', 'jepa_mean') else (
        load_lifted_world(world_path, device) if name in ('lifted_jepa', 'lifted_jepa_mean') else None)
    perceiver = Perceiver(device) if perceive else None
    for start in range(0, episodes, batch):
        n = min(batch, episodes-start)
        state, goal, bars, heading, specks = tasks(start, n, seed_tag=seed_tag)
        if perceiver:
            perceiver.slots, perceiver.vectors, perceiver.positions, perceiver.masses = None, [], [], []
        poses, commands = [], []
        for _ in range(3):                                                              # the warm-up at rest
            if perceiver:
                perceiver.observe(frames_of(state, heading, bars, specks, device))
            poses.append((state.agent.copy(), heading.copy()))
            commands.append(np.zeros((n, 3)))
            state = world.step(state, np.zeros((n, 2)))
        fixed_forecast = dict(slots_cv=lambda: slots_cv_forecaster(perceiver, poses),
                              slots_still=lambda: slots_cv_forecaster(perceiver, poses, still=True),
                              blind=blind_forecaster,
                              jepa=lambda: jepa_forecaster(perceiver, world_model, device, commands),
                              jepa_mean=lambda: jepa_forecaster(perceiver, world_model, device, commands, mean=True),
                              lifted_jepa=lambda: lifted_jepa_forecaster(perceiver, world_model, device, poses),
                              lifted_jepa_mean=lambda: lifted_jepa_forecaster(perceiver, world_model, device, poses,
                                                                              mean=True)).get(name)
        forecast = fixed_forecast() if fixed_forecast else None
        done, contacts, reached = np.zeros(n, bool), np.zeros(n, int), np.full(n, -1)
        for t in range(limit):
            if done.all():
                break
            if perceiver:
                perceiver.observe(frames_of(state, heading, bars, specks, device))
            poses.append((state.agent.copy(), heading.copy()))
            moment = dict(agent=state.agent.copy(), heading=heading.copy())
            if name == 'truth':
                forecast = truth_forecaster(state)
            elif name == 'marginal':
                forecast = marginal_forecaster(state)
            a = np.where(done[:, None], 0., plan(forecast, moment, goal, rng, active=~done))
            step, exec_cmd, heading = fp.drive(a, heading)
            state = world.step(state, step)
            commands.append(exec_cmd)
            contacts += (state.contact.any(-1) & ~done)
            hit = ~done & (np.linalg.norm(state.agent-goal, axis=-1) < REACHED_PX)
            reached[hit] = t+1
            done |= hit
        for i in range(n):
            results.append(dict(reached=int(reached[i]), contacts=int(contacts[i])))
        print(f'{name}: {start+n} episodes; clean so far {np.mean([r["reached"] > 0 and r["contacts"] == 0 for r in results]):.3f}',
              flush=True)
    summary = dict(forecaster=name, world=world_path, limit=limit, seed_tag=seed_tag, episodes=len(results),
                   success=float(np.mean([r['reached'] > 0 for r in results])),
                   clean_success=float(np.mean([r['reached'] > 0 and r['contacts'] == 0 for r in results])),
                   contacts=float(np.mean([r['contacts'] for r in results])),
                   timeouts=float(np.mean([r['reached'] <= 0 for r in results])),
                   any_contact=float(np.mean([r['contacts'] > 0 for r in results])))
    Path(out).write_text(json.dumps(dict(summary=summary, episodes=results), indent=1))
    print(json.dumps(summary), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)
    r = sub.add_parser('run')
    r.add_argument('--forecaster', required=True, choices=('truth', 'marginal', 'slots_cv', 'slots_still', 'blind',
                                                           'jepa', 'jepa_mean', 'lifted_jepa', 'lifted_jepa_mean'))
    r.add_argument('--out', required=True)
    r.add_argument('--world', default=None)
    r.add_argument('--episodes', type=int, default=1000)
    r.add_argument('--batch', type=int, default=100)
    r.add_argument('--limit', type=int, default=LIMIT)
    r.add_argument('--seed-tag', type=int, default=114, help='114 for P114; 116 for P116 frozen held-out planning test')
    args = parser.parse_args()
    run(args.forecaster, args.episodes, args.out, args.world, args.batch, args.limit, args.seed_tag)


if __name__ == '__main__':
    main()

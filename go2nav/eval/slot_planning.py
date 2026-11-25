"""P50 (docs/dynamic/PLAN.md P50): milestone M3, planning with the learned-slot JEPA on the hard toy. P34's task,
planner, cost and episode loop (`eval.toy_planning`), unchanged; only the world and the forecasters differ.

    python -m go2nav.eval.slot_planning run --forecaster truth|cv|slots_cv|jepa --out FILE [--episodes 1000]
        [--slots RUN/slots.pt --world RUN/world.pt] [--limit 28]

**The task** (`hard_tasks`): P34's (the agent at the left edge, the goal straight across, the three obstacles within
6 px of the line, kinds hidden), on the hard toy: all three obstacles drawn in one grey, and two bars drawn as P33
draws them, which hide what passes under them. Its own seeds.

**The forecasters,** each mapping the last frames and the planner's candidate tapes to the agent's and the obstacles'
positions after each step:
- `truth`: the simulator from a copy of the state (the ceiling);
- `cv`: constant velocity on the true positions;
- `slots_cv`: constant velocity on the learned slots' own positions (the fair baseline for the JEPA);
- `jepa`: the learned slots carried through the task as the robot would (fresh at its first frame), and the world model
  (P49's: raw states, L1, steps in px, Fourier positions) rolled out from the last 3 frames along each tape. The
  obstacles are the slots in use that are not on the agent (more than 3 px from the agent's known position: the robot
  knows where it is).
The agent's own path is its actions with the walls applied in every forecaster, as in P34.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from go2nav.eval import slot_bench as sb
from go2nav.eval.toy_planning import (ELITES, HORIZON, ITERATIONS, LIMIT, REACHED_PX, SAMPLES, SEED, agent_path, cost,
                                     plan, tasks, truth_forecaster)
from go2nav.sim.balls import MAX_ACTION, clip_actions
from go2nav.sim import reactive_balls as world
from go2nav.training.balls import to_pixels

FAR = 1000.             # px: slots that are not obstacles are put out of every gap
OBSTACLE_RESPONSE = True  # after P86, ablations: False zeroes the JEPA head's response on obstacles (the robot's kept);
                          # P89c: 'mean' replaces it with its mean over the task's candidates (the part common to all plans)
PERSIST = 1             # P65: a slot counts while it was in use at any of the last PERSIST frames (1: this frame only)
MEMORY_FRACTION = .3    # the process's VRAM cap; lower when the R9700 is shared
CHUNK = 4096            # JEPA rollouts per forward pass; smaller to fit a lower cap (the result is per rollout)


def hard_tasks(rng, n):
    """P34's tasks on the hard toy: all three obstacles exist; two bars, as P33 draws them."""
    state, goal = tasks(rng, n)
    state.active = np.ones((n, world.K), bool)
    length, start = rng.uniform(16, 28, (n, 2)), rng.uniform(0, world.SIZE, (n, 2, 2))
    vertical = rng.random((n, 2)) < .5
    w, h = np.where(vertical, 4., length), np.where(vertical, length, 4.)
    x0, y0 = np.minimum(start[..., 0], world.SIZE-w), np.minimum(start[..., 1], world.SIZE-h)
    return state, goal, np.stack((x0, y0, x0+w, y0+h), -1)


def draw(state, bars):
    return world.render(state.agent, state.obstacle, active=state.active, occluders=bars, colour=world.SAME)


class SlotTracker:
    """The learned slots carried through each task, frame by frame, as the robot would run them."""

    def __init__(self, slots_path, device):
        from go2nav.training.object_slots import load
        self.model, self.device = load(slots_path, device), device
        self.g = torch.Generator(device=device).manual_seed(sb.SEED+7)
        self.state, self.vectors, self.positions, self.masses = None, [], [], []

    @torch.no_grad()
    def observe(self, frame, action=None):
        """One frame (N, 64, 64, 3) uint8 and the action that led to it (N, 2), None at the first."""
        px = to_pixels(torch.from_numpy(frame[:, None]).to(self.device))
        if self.state is None:
            a = torch.zeros(len(frame), 0, 2, device=self.device)
        else:
            a = torch.as_tensor(action, dtype=torch.float32, device=self.device)[:, None]
        slots, p, att, _ = self.model(px, a, self.g, self.state)
        mass = self.model.masks(slots, p, att)[:, :, 1:].sum(-1)
        self.state = (slots[:, -1], p[:, -1], getattr(self.model, 'last_scales', None))
        self.vectors.append(slots[:, -1]), self.positions.append(p[:, -1]), self.masses.append(mass[:, -1])

    def last(self, k):
        return (torch.stack(self.vectors[-k:], 1), torch.stack(self.positions[-k:], 1), torch.stack(self.masses[-k:], 1))

    def in_use(self):
        """P65: each slot's mass for the obstacle test, the largest over the last PERSIST frames (N, K): a slot whose
        mask fragments for a few frames, still carried on its object, keeps counting."""
        return torch.stack(self.masses[-PERSIST:], 1).amax(1).cpu().numpy()


def obstacle_mask(positions, masses, agent):
    """Slots in use (N, K) that are not on the agent's known position (N, 2)."""
    return (masses >= sb.IN_USE_PX) & (np.linalg.norm(positions-agent[:, None], axis=-1) > 3.)


def slots_cv_forecaster(tracker):
    def forecast(history, tapes):
        _, p, m = (x.cpu().numpy() for x in tracker.last(2))
        keep = obstacle_mask(p[:, -1], tracker.in_use(), history['agent'][:, -1])
        steps = np.arange(1, tapes.shape[2]+1)[None, None, :, None, None]
        o = p[:, -1][:, None, None]+steps*(p[:, -1]-p[:, -2])[:, None, None]
        o = np.where(keep[:, None, None, :, None], o, FAR)
        return agent_path(history['agent'][:, -1], tapes), np.broadcast_to(o, (*tapes.shape[:3], *p.shape[2:]))
    return forecast


def plan_record(forecast, history, goal, rng):
    """`toy_planning.plan` unchanged, also returning the best tape (N, H, 2) and the first round's candidates
    (N, SAMPLES, H, 2), for P64's D2."""
    n = len(goal)
    mean, std = np.zeros((n, HORIZON, 2)), np.full((n, HORIZON, 2), 2.)
    to = goal-history['agent'][:, -1]
    mean[:] = (MAX_ACTION*to/np.maximum(np.linalg.norm(to, axis=-1, keepdims=True), 1e-9))[:, None]
    best, best_cost, first = mean.copy(), np.full(n, np.inf), None
    for _ in range(ITERATIONS):
        tapes = clip_actions(mean[:, None]+std[:, None]*rng.normal(size=(n, SAMPLES, HORIZON, 2)))
        tapes[:, 0] = clip_actions(mean)
        first = tapes if first is None else first
        agent, obstacles = forecast(history, tapes)
        c = cost(agent, obstacles, goal)
        order = np.argsort(c, 1)[:, :ELITES]
        elite = np.take_along_axis(tapes, order[:, :, None, None], 1)
        mean, std = elite.mean(1), elite.std(1)+.1
        better = c[np.arange(n), order[:, 0]] < best_cost
        best[better] = tapes[np.arange(n), order[:, 0]][better]
        best_cost = np.minimum(best_cost, c[np.arange(n), order[:, 0]])
    return best[:, 0], best, first


def min_gap(agent, obstacles):
    """The smallest agent-obstacle distance over the horizon (N, C), for paths (N, C, H, 2) and (N, C, H, K, 2)."""
    return np.linalg.norm(obstacles-agent[..., None, :], axis=-1).min((-1, -2))


def jepa_forecaster(tracker, world_path, device, chunk=None, state_box=None):
    chunk = chunk or CHUNK
    from go2nav.models.slot_world import SlotWorldConfig, SlotWorldModel, rollout_state, self_flag_of, slot_state
    st = torch.load(world_path, map_location='cpu', weights_only=False)
    model = SlotWorldModel(SlotWorldConfig(**st['config'])).to(device)
    model.load_state_dict(st['model'])
    model.eval()
    model.obstacle_response = OBSTACLE_RESPONSE
    n_hist = model.config.history

    @torch.no_grad()
    def forecast(history, tapes):
        n, c, h, _ = tapes.shape
        v, p, m = tracker.last(n_hist)
        if v.shape[1] < n_hist:                      # P73: a longer history than the task has run; frame 0 repeated
            pad = n_hist-v.shape[1]
            v, p, m = (torch.cat((x[:, :1].expand(-1, pad, *x.shape[2:]), x), 1) for x in (v, p, m))
        keep = obstacle_mask(p[:, -1].cpu().numpy(), tracker.in_use(), history['agent'][:, -1])
        states = slot_state(model, v, p).repeat_interleave(c, 0)                       # (N C, n, K, D + 2)
        acts_so_far = history.get('all_actions', history['actions'])
        past = torch.as_tensor(acts_so_far[:, -(n_hist-1):], dtype=torch.float32, device=device)
        if past.shape[1] < n_hist-1:                 # P73: no actions before the task began
            past = torch.cat((torch.zeros(n, n_hist-1-past.shape[1], 2, device=device), past), 1)
        future = torch.as_tensor(tapes.reshape(n*c, h, 2), dtype=torch.float32, device=device)
        acts = torch.cat((past.repeat_interleave(c, 0), future), 1)
        out = []
        flag = None
        if OBSTACLE_RESPONSE == 'mean':              # P89c: the mean over this task's candidates, so a chunk holds whole tasks
            assert chunk % c == 0, (chunk, c)
            model.response_group = c
        if model.config.self_flag:                   # P63: the slot on the robot's own known position
            agent = torch.as_tensor(history['agent'][:, -1], dtype=torch.float32, device=device)
            flag = self_flag_of(p[:, -1], m[:, -1], agent).repeat_interleave(c, 0)
        for i in range(0, n*c, chunk):
            out.append((rollout_state(model, states[i:i+chunk], acts[i:i+chunk], h,
                                      None if flag is None else flag[i:i+chunk])[..., -2:]*model.config.size).cpu().numpy())
        o = np.concatenate(out).reshape(n, c, h, -1, 2)
        if state_box is not None:                    # P64 D3, privileged: no action dependence where none is real
            zero = torch.cat((past, torch.zeros(n, h, 2, device=device)), 1)
            z = rollout_state(model, slot_state(model, v, p), zero, h,
                              None if flag is None else flag[::c])[..., -2:]*model.config.size
            z = z.cpu().numpy()                                                           # (N, H, K, 2)
            state = state_box[0]
            true_agent, true_obst = truth_forecaster([state])(history, tapes)            # (N, C, H, 2), (N, C, H, O, 2)
            reach = np.linalg.norm(true_obst-true_agent[..., None, :], axis=-1).min(2) < 2*world.REACT   # (N, C, O)
            reach |= ~state.active[:, None]
            d = np.linalg.norm(p[:, -1].cpu().numpy()[:, :, None]-state.obstacle[:, None], axis=-1)        # (N, K, O)
            d = np.where(state.active[:, None], d, np.inf)
            match, matched = d.argmin(-1), d.min(-1) < 2.                                 # (N, K)
            calm = ~np.take_along_axis(reach, np.broadcast_to(match[:, None], (n, c, match.shape[1])), 2) & matched[:, None]
            o = np.where(calm[:, :, None, :, None], z[:, None], o)
        o = np.where(keep[:, None, None, :, None], o, FAR)
        return agent_path(history['agent'][:, -1], tapes), o
    return forecast


def cv_forecaster():
    def forecast(history, tapes):
        o, prev = history['obstacle'][:, -1], history['obstacle'][:, -2]
        steps = np.arange(1, tapes.shape[2]+1)[None, None, :, None, None]
        obstacles = np.broadcast_to(o[:, None, None]+steps*(o-prev)[:, None, None], (*tapes.shape[:3], world.K, 2))
        return agent_path(history['agent'][:, -1], tapes), obstacles
    return forecast


def marginal_forecaster(states):
    """After P85 (the fair ceiling; the simulator, privileged): the simulator from copies of each task's state with
    every obstacle's kind set to each of the three in turn, the positions averaged. P67's `marginal`: the best mean
    forecast a model that cannot know the kinds can make, with perfect perception."""
    def forecast(history, tapes):
        outs = []
        for kind in (world.INDIFFERENT, world.YIELDING, world.PAUSING):
            s = states[0].take(np.arange(len(states[0].agent)))
            s.kind[:] = kind
            outs.append(truth_forecaster([s])(history, tapes))
        return np.mean([o[0] for o in outs], 0), np.mean([o[1] for o in outs], 0)
    return forecast


def run(name, episodes, out, slots=None, world_path=None, batch=100, limit=LIMIT, diagnose=False, invariant=False,
        kinds=None):
    device = torch.device('cuda')
    torch.cuda.set_per_process_memory_fraction(MEMORY_FRACTION)
    rng = np.random.default_rng(SEED+50)
    results, record, hits = [], [], []
    for start in range(0, episodes, batch):
        n = min(batch, episodes-start)
        state, goal, bars = hard_tasks(np.random.default_rng((SEED, 50, start)), n)
        if kinds is not None:                        # P66: every obstacle of one kind (still hidden from forecasters)
            state.kind[:] = dict(indifferent=world.INDIFFERENT, yielding=world.YIELDING, pausing=world.PAUSING)[kinds]
        tracker = SlotTracker(slots, device) if name in ('slots_cv', 'jepa') else None
        rows, actions = [world.record(state)], []
        if tracker:
            tracker.observe(draw(state, bars))
        for _ in range(2):                                                                      # the warm-up at rest
            state = world.step(state, np.zeros((n, 2)))
            rows.append(world.record(state)), actions.append(np.zeros((n, 2)))
            if tracker:
                tracker.observe(draw(state, bars), actions[-1])
        box = [state]
        forecast = dict(truth=lambda: truth_forecaster([state]), marginal=lambda: marginal_forecaster([state]), cv=cv_forecaster,
                        slots_cv=lambda: slots_cv_forecaster(tracker),
                        jepa=lambda: jepa_forecaster(tracker, world_path, device,
                                                     state_box=box if invariant else None))[name]()
        done, contacts, reached = np.zeros(n, bool), np.zeros(n, int), np.full(n, -1)
        for t in range(limit):
            history = dict(agent=np.stack([r['agent'] for r in rows[-3:]], 1),
                           obstacle=np.stack([r['obstacle'] for r in rows[-3:]], 1), actions=np.stack(actions[-2:], 1),
                           all_actions=np.stack(actions, 1))
            if name == 'truth':
                forecast = truth_forecaster([state])
            elif name == 'marginal':
                forecast = marginal_forecaster([state])
            box[0] = state
            if diagnose:                             # P64 D2: the selected tape against random candidates
                chosen, best, first = plan_record(forecast, history, goal, rng)
                pick = first[:, rng.choice(np.arange(1, first.shape[1]), 8, replace=False)]
                tapes = np.concatenate((best[:, None], pick), 1)                          # (N, 9, H, 2)
                pa, po = forecast(history, tapes)
                ta, to = truth_forecaster([state])(history, tapes)
                to = np.where(state.active[:, None, None, :, None], to, FAR)
                pred, true = min_gap(pa, po), min_gap(ta, to)                               # (N, 9)
                live = ~done
                record.append(dict(selected_pred=pred[live, 0].tolist(), selected_true=true[live, 0].tolist(),
                                   random_pred=pred[live, 1:].ravel().tolist(), random_true=true[live, 1:].ravel().tolist()))
                a = np.where(done[:, None], 0., chosen)
            else:
                a = np.where(done[:, None], 0., plan(forecast, history, goal, rng))
            before = None if tracker is None else tuple(x.cpu().numpy() for x in tracker.last(1))
            previous = state.obstacle.copy()
            state = world.step(state, a)
            rows.append(world.record(state)), actions.append(a)
            if tracker:
                tracker.observe(draw(state, bars), a)
            if diagnose and before is not None:      # P64 D4: was each contacted obstacle tracked the frame before?
                _, bp, bm = before
                for i, j in zip(*np.nonzero(state.contact & ~done[:, None])):
                    dd = np.where(bm[i, 0] >= sb.IN_USE_PX, np.linalg.norm(bp[i, 0]-previous[i, j], axis=-1), np.inf)
                    hits.append(float(dd.min()))
            contacts += (state.contact.any(-1) & ~done)
            hit = ~done & (np.linalg.norm(state.agent-goal, axis=-1) < REACHED_PX)
            reached[hit] = t+1
            done |= hit
        for i in range(n):
            results.append(dict(reached=int(reached[i]), contacts=int(contacts[i]), kinds=state.kind[i].tolist()))
        print(f'{name}: {start+n} episodes', flush=True)
    if diagnose:
        sp, st_ = np.concatenate([r['selected_pred'] for r in record]), np.concatenate([r['selected_true'] for r in record])
        rp, rt = np.concatenate([r['random_pred'] for r in record]), np.concatenate([r['random_true'] for r in record])
        h = np.array(hits)
        diag = dict(selected_optimism=float(np.mean(sp-st_)), random_optimism=float(np.mean(rp-rt)),
                    selected_optimism_median=float(np.median(sp-st_)), random_optimism_median=float(np.median(rp-rt)),
                    selected_true_gap=float(np.mean(st_)), random_true_gap=float(np.mean(rt)),
                    contact_events=int(len(h)), tracked_within_1px=float(np.mean(h < 1.)) if len(h) else None,
                    tracked_within_2px=float(np.mean(h < 2.)) if len(h) else None)
        print(json.dumps(diag), flush=True)
    summary = dict(forecaster=name, slots=slots, world=world_path, limit=limit, episodes=len(results),
                   diagnose=diag if diagnose else None, invariant=invariant, persist=PERSIST, kinds=kinds,
                   obstacle_response=OBSTACLE_RESPONSE,
                   success=float(np.mean([r['reached'] > 0 for r in results])),
                   clean_success=float(np.mean([r['reached'] > 0 and r['contacts'] == 0 for r in results])),
                   contacts=float(np.mean([r['contacts'] for r in results])))
    Path(out).write_text(json.dumps(dict(summary=summary, episodes=results), indent=1))
    print(json.dumps(summary), flush=True)


def main():
    global PERSIST, OBSTACLE_RESPONSE, MEMORY_FRACTION, CHUNK
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)
    r = sub.add_parser('run')
    r.add_argument('--forecaster', required=True, choices=('truth', 'marginal', 'cv', 'slots_cv', 'jepa'))
    r.add_argument('--out', required=True)
    r.add_argument('--episodes', type=int, default=1000)
    r.add_argument('--slots', default=None)
    r.add_argument('--world', default=None)
    r.add_argument('--limit', type=int, default=LIMIT)
    r.add_argument('--diagnose', action='store_true', help='P64 D2 and D4: plan optimism and recall at collisions')
    r.add_argument('--invariant', action='store_true', help='P64 D3, privileged: no action dependence where none is real')
    r.add_argument('--persist', type=int, default=1, help='P65: frames a slot keeps counting after its last in-use frame')
    r.add_argument('--kinds', default=None, choices=('indifferent', 'yielding', 'pausing'), help='P66: every obstacle one kind')
    ablate = r.add_mutually_exclusive_group()
    ablate.add_argument('--no-obstacle-response', action='store_true',
                        help='after P86, an ablation: the JEPA head moves the robot only, not the obstacles')
    ablate.add_argument('--mean-obstacle-response', action='store_true',
                        help="P89c, an ablation: each obstacle's response is its mean over the task's candidates")
    r.add_argument('--memory-fraction', type=float, default=MEMORY_FRACTION, help='the VRAM cap; lower when shared')
    r.add_argument('--chunk', type=int, default=CHUNK, help='JEPA rollouts per forward pass')
    args = parser.parse_args()
    PERSIST = args.persist
    OBSTACLE_RESPONSE = 'mean' if args.mean_obstacle_response else not args.no_obstacle_response
    MEMORY_FRACTION, CHUNK = args.memory_fraction, args.chunk
    run(args.forecaster, args.episodes, args.out, args.slots, args.world, limit=args.limit, diagnose=args.diagnose,
        invariant=args.invariant, kinds=args.kinds)


if __name__ == '__main__':
    main()

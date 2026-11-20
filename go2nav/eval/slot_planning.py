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
from go2nav.eval.toy_planning import LIMIT, REACHED_PX, SEED, agent_path, plan, tasks, truth_forecaster
from go2nav.sim import reactive_balls as world
from go2nav.training.balls import to_pixels

FAR = 1000.             # px: slots that are not obstacles are put out of every gap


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


def obstacle_mask(positions, masses, agent):
    """Slots in use (N, K) that are not on the agent's known position (N, 2)."""
    return (masses >= sb.IN_USE_PX) & (np.linalg.norm(positions-agent[:, None], axis=-1) > 3.)


def slots_cv_forecaster(tracker):
    def forecast(history, tapes):
        _, p, m = (x.cpu().numpy() for x in tracker.last(2))
        keep = obstacle_mask(p[:, -1], m[:, -1], history['agent'][:, -1])
        steps = np.arange(1, tapes.shape[2]+1)[None, None, :, None, None]
        o = p[:, -1][:, None, None]+steps*(p[:, -1]-p[:, -2])[:, None, None]
        o = np.where(keep[:, None, None, :, None], o, FAR)
        return agent_path(history['agent'][:, -1], tapes), np.broadcast_to(o, (*tapes.shape[:3], *p.shape[2:]))
    return forecast


def jepa_forecaster(tracker, world_path, device, chunk=4096):
    from go2nav.models.slot_world import SlotWorldConfig, SlotWorldModel, rollout_state, slot_state
    st = torch.load(world_path, map_location='cpu', weights_only=False)
    model = SlotWorldModel(SlotWorldConfig(**st['config'])).to(device)
    model.load_state_dict(st['model'])
    model.eval()
    n_hist = model.config.history

    @torch.no_grad()
    def forecast(history, tapes):
        n, c, h, _ = tapes.shape
        v, p, m = tracker.last(n_hist)
        keep = obstacle_mask(p[:, -1].cpu().numpy(), m[:, -1].cpu().numpy(), history['agent'][:, -1])
        states = slot_state(model, v, p).repeat_interleave(c, 0)                       # (N C, n, K, D + 2)
        past = torch.as_tensor(history['actions'][:, -(n_hist-1):], dtype=torch.float32, device=device)
        future = torch.as_tensor(tapes.reshape(n*c, h, 2), dtype=torch.float32, device=device)
        acts = torch.cat((past.repeat_interleave(c, 0), future), 1)
        out = []
        for i in range(0, n*c, chunk):
            out.append((rollout_state(model, states[i:i+chunk], acts[i:i+chunk], h)[..., -2:]*model.config.size).cpu().numpy())
        o = np.concatenate(out).reshape(n, c, h, -1, 2)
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


def run(name, episodes, out, slots=None, world_path=None, batch=100, limit=LIMIT):
    device = torch.device('cuda')
    torch.cuda.set_per_process_memory_fraction(.3)
    rng = np.random.default_rng(SEED+50)
    results = []
    for start in range(0, episodes, batch):
        n = min(batch, episodes-start)
        state, goal, bars = hard_tasks(np.random.default_rng((SEED, 50, start)), n)
        tracker = SlotTracker(slots, device) if name in ('slots_cv', 'jepa') else None
        rows, actions = [world.record(state)], []
        if tracker:
            tracker.observe(draw(state, bars))
        for _ in range(2):                                                                      # the warm-up at rest
            state = world.step(state, np.zeros((n, 2)))
            rows.append(world.record(state)), actions.append(np.zeros((n, 2)))
            if tracker:
                tracker.observe(draw(state, bars), actions[-1])
        forecast = dict(truth=lambda: truth_forecaster([state]), cv=cv_forecaster,
                        slots_cv=lambda: slots_cv_forecaster(tracker),
                        jepa=lambda: jepa_forecaster(tracker, world_path, device))[name]()
        done, contacts, reached = np.zeros(n, bool), np.zeros(n, int), np.full(n, -1)
        for t in range(limit):
            history = dict(agent=np.stack([r['agent'] for r in rows[-3:]], 1),
                           obstacle=np.stack([r['obstacle'] for r in rows[-3:]], 1), actions=np.stack(actions[-2:], 1))
            if name == 'truth':
                forecast = truth_forecaster([state])
            a = np.where(done[:, None], 0., plan(forecast, history, goal, rng))
            state = world.step(state, a)
            rows.append(world.record(state)), actions.append(a)
            if tracker:
                tracker.observe(draw(state, bars), a)
            contacts += (state.contact.any(-1) & ~done)
            hit = ~done & (np.linalg.norm(state.agent-goal, axis=-1) < REACHED_PX)
            reached[hit] = t+1
            done |= hit
        for i in range(n):
            results.append(dict(reached=int(reached[i]), contacts=int(contacts[i]), kinds=state.kind[i].tolist()))
        print(f'{name}: {start+n} episodes', flush=True)
    summary = dict(forecaster=name, slots=slots, world=world_path, limit=limit, episodes=len(results),
                   success=float(np.mean([r['reached'] > 0 for r in results])),
                   clean_success=float(np.mean([r['reached'] > 0 and r['contacts'] == 0 for r in results])),
                   contacts=float(np.mean([r['contacts'] for r in results])))
    Path(out).write_text(json.dumps(dict(summary=summary, episodes=results), indent=1))
    print(json.dumps(summary), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)
    r = sub.add_parser('run')
    r.add_argument('--forecaster', required=True, choices=('truth', 'cv', 'slots_cv', 'jepa'))
    r.add_argument('--out', required=True)
    r.add_argument('--episodes', type=int, default=1000)
    r.add_argument('--slots', default=None)
    r.add_argument('--world', default=None)
    r.add_argument('--limit', type=int, default=LIMIT)
    args = parser.parse_args()
    run(args.forecaster, args.episodes, args.out, args.slots, args.world, limit=args.limit)


if __name__ == '__main__':
    main()

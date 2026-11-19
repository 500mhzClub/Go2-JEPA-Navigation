"""P40's world-model measure (docs/dynamic/PLAN.md P40; labels for scoring only): how well the JEPA on learned slots
forecasts where things go.

On the validation episodes the slots are carried from frame 0 (as the bars are read). At every 4th frame t0 from 2
(P33's moments, while 8 frames remain), the predictor takes the 3 frames of slot tokens up to t0 and rolls 8 steps
forward with the true actions; the position head reads each predicted slot's position. Each object found at t0 (a slot
holding at least `IN_USE_PX` within `FOUND_PX` of it, the bench's rulers) is followed by that slot. Its forecast at 1, 4
and 8 steps is compared with the object's true position, against two baselines from the same slot: holding still at
its position at t0, and constant velocity from t0 - 1 to t0. The agent and the obstacles are reported apart: the
agent's motion is the action's effect (capability 1), the obstacles' their own motion and responses (2 and 3).

    python -m go2nav.eval.slot_forecasts --data ROOT --run RUN_DIR [--name NAME] [--fit-head]

With `--fit-head` (P40's amendment, P27b's Q0 lesson: check the head before blaming the latent), positions are read by
a probe fitted after training on the frozen tokens (`fit_head`: 3 hidden layers of 1,024, 10,000 steps, on the
training split's carried slots that hold at least `IN_USE_PX`, against the slots' own positions), in place of the
small head trained alongside.

writes RUN_DIR/forecasts_NAME.json and prints a table.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from go2nav.data import reactive_balls as data
from go2nav.eval import slot_bench as sb
from go2nav.models.slot_world import SlotWorldConfig, SlotWorldModel
from go2nav.training.balls import to_pixels
from go2nav.training.object_slots import load

STEPS, CHUNK = (1, 4, 8), 10            # and 'now': the head on the current frame's tokens (the probe's own error)


@torch.no_grad()
def carried(model, frames, actions, device, batch=25):
    """Slots carried through whole episodes: vectors (E, T, K, D), positions (E, T, K, 2) and masses (E, T, K)."""
    g = torch.Generator(device=device).manual_seed(sb.SEED+1)
    episodes, length = frames.shape[:2]
    out = [], [], []
    for i in range(0, episodes, batch):
        state, parts = None, ([], [], [])
        for s in range(0, length, CHUNK):
            px = to_pixels(torch.from_numpy(frames[i:i+batch, s:s+CHUNK]).to(device))
            a = actions[i:i+batch, s:s+CHUNK-1] if state is None else actions[i:i+batch, s-1:s+CHUNK-1]
            slots, p, att, mass = model(px, torch.from_numpy(np.ascontiguousarray(a)).to(device), g, state)
            state = (slots[:, -1], p[:, -1], getattr(model, 'last_scales', None))
            for part, x in zip(parts, (slots, p, model.masks(slots, p, att)[:, :, 1:].sum(-1))):
                part.append(x.cpu())
        for whole, part in zip(out, parts):
            whole.append(torch.cat(part, 1))
    return tuple(torch.cat(x) for x in out)


def fit_head(model, world, frames, actions, device, steps=10000, batch=4096, episodes=200, seed=0):
    """A position probe on frozen tokens: an MLP (latent -> 1,024 x 3 -> 2) fitted to the slots' own positions over
    the carried slots of `episodes` training episodes that hold at least `IN_USE_PX`. Returns it, in eval mode."""
    vectors, positions, masses = carried(model, frames[:episodes], actions[:episodes], device)
    with torch.no_grad():
        z = torch.cat([world.tokens(vectors[i:i+25].to(device), positions[i:i+25].to(device), masses[i:i+25].to(device))
                       for i in range(0, len(vectors), 25)])
    keep = (masses >= sb.IN_USE_PX).to(device)
    x, y = z[keep], positions.to(device)[keep]/world.config.size
    d = world.config.latent
    head = torch.nn.Sequential(torch.nn.Linear(d, 1024), torch.nn.GELU(), torch.nn.Linear(1024, 1024), torch.nn.GELU(),
                               torch.nn.Linear(1024, 1024), torch.nn.GELU(), torch.nn.Linear(1024, 2)).to(device)
    opt = torch.optim.Adam(head.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    g = torch.Generator(device=device).manual_seed(seed)
    for _ in range(steps):
        i = torch.randint(0, len(x), (batch,), device=device, generator=g)
        loss = (head(x[i])-y[i]).square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
    print(f'fitted head on {len(x)} tokens: final RMS {float(loss.detach().sqrt())*world.config.size:.2f} px', flush=True)
    size = world.config.size
    return lambda t: head(t)*size


@torch.no_grad()
def score(root, run, name=None, fit=False, zero_actions=False):
    device = torch.device('cuda')
    torch.cuda.set_per_process_memory_fraction(.3)
    run = Path(run)
    frames, labels, _ = data.load(root, 'interactive', 'val', 't2', mmap=False)
    actions = labels['actions'].astype(np.float32)
    model = load(run/'slots.pt', device)
    state = torch.load(run/'world.pt', map_location='cpu', weights_only=False)
    world = SlotWorldModel(SlotWorldConfig(**state['config'])).to(device)
    world.load_state_dict(state['model'])
    world.eval()
    reader = world.head
    if fit:
        train_frames, train_labels, _ = data.load(root, 'interactive', 'train', 't2', mmap=True)
        with torch.enable_grad():
            reader = fit_head(model, world, np.ascontiguousarray(train_frames[:200]),
                              train_labels['actions'][:200].astype(np.float32), device)
    vectors, positions, masses = carried(model, frames, actions, device)
    n, horizon = world.config.history, max(STEPS)
    length = frames.shape[1]
    moments = [t for t in range(2, length-horizon) if (t-2) % 4 == 0 and t >= n-1]
    agent, obstacles = labels['agent'], labels['obstacle']
    live, vis = labels['active'], labels['visible']
    rows = {kind: {k: {m: [] for m in ('model', 'hold', 'velocity')} for k in STEPS} for kind in ('agent', 'obstacles')}
    reading = {kind: [] for kind in rows}              # the head on t0's own tokens against the truth at t0
    for t0 in moments:
        hist = slice(t0-n+1, t0+1)
        z = world.tokens(vectors[:, hist].to(device), positions[:, hist].to(device), masses[:, hist].to(device))
        a = torch.from_numpy(actions[:, t0-n+1:t0+horizon]).to(device)
        if zero_actions:              # diagnosis: does the predictor move the obstacles with the action?
            a = torch.zeros_like(a)
        guess = reader(world.rollout(z, a, horizon)).cpu().numpy()                         # (E, 8, K, 2)
        read = reader(z[:, -1]).cpu().numpy()                                               # (E, K, 2)
        p0, p1 = positions[:, t0].numpy(), positions[:, t0-1].numpy()
        used = masses[:, t0].numpy() >= sb.IN_USE_PX
        targets = [('agent', agent[:, t0], agent, np.ones(len(agent), bool)[:, None])]
        targets += [('obstacles', obstacles[:, t0, j], obstacles[:, :, j], (live[:, j] & (vis[:, t0, j] >= sb.VISIBLE))[:, None])
                    for j in range(obstacles.shape[2])]
        for kind, now, track, ok in targets:
            d = np.where(used, np.linalg.norm(p0-now[:, None], axis=-1), np.inf)            # (E, K)
            slot, found = d.argmin(1), (d.min(1) < sb.FOUND_PX) & ok[:, 0]
            e = np.flatnonzero(found)
            if not len(e):
                continue
            k_ = slot[e]
            reading[kind].append(np.linalg.norm(read[e, k_]-now[e], axis=-1))
            for k in STEPS:
                truth = track[e, t0+k]
                rows[kind][k]['model'].append(np.linalg.norm(guess[e, k-1, k_]-truth, axis=-1))
                rows[kind][k]['hold'].append(np.linalg.norm(p0[e, k_]-truth, axis=-1))
                rows[kind][k]['velocity'].append(np.linalg.norm(p0[e, k_]+k*(p0[e, k_]-p1[e, k_])-truth, axis=-1))
    out = dict(data=str(root), run=str(run), moments=len(moments), head='fitted' if fit else 'trained alongside')
    for kind in rows:
        out[f'{kind}_head_now'] = dict(median=float(np.median(np.concatenate(reading[kind]))),
                                       mean=float(np.mean(np.concatenate(reading[kind]))))
        out[kind] = {str(k): {m: dict(median=float(np.median(np.concatenate(v))), mean=float(np.mean(np.concatenate(v))),
                                     count=int(sum(map(len, v))))
                              for m, v in rows[kind][k].items() if v} for k in STEPS}
    name = name or Path(root).name
    (run/f'forecasts_{name}.json').write_text(json.dumps(out, indent=1))
    print(f'{name}: forecast error, median px (mean), at 1 / 4 / 8 steps')
    for kind in rows:
        print(f"  {kind:9s} head now  {out[kind+'_head_now']['median']:.2f} ({out[kind+'_head_now']['mean']:.2f}), the probe's own error at t0")
        for m in ('model', 'hold', 'velocity'):
            cells = ' / '.join(f"{out[kind][str(k)][m]['median']:.2f} ({out[kind][str(k)][m]['mean']:.2f})"
                               for k in STEPS if m in out[kind][str(k)])
            print(f'  {kind:9s} {m:9s} {cells}')
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data', required=True)
    parser.add_argument('--run', required=True)
    parser.add_argument('--name')
    parser.add_argument('--fit-head', action='store_true')
    parser.add_argument('--zero-actions', action='store_true', help='diagnosis: roll out with every action zero')
    args = parser.parse_args()
    score(args.data, args.run, args.name, args.fit_head, args.zero_actions)


if __name__ == '__main__':
    main()

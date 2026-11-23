"""The world model on cached slots (20 November): the frozen slot model carried through a dataset once, then the world
model trained and scored on its saved states. The same computation as `training.object_slots` with `frozen_slots`
and `carried` and the raw-state world model, without re-running the slot model at every step.

    python -m go2nav.training.world_cached cache --slots RUN/slots.pt --data ROOT --split train|val --out CACHE.npz
    python -m go2nav.training.world_cached train --cache CACHE.npz --out RUN [--set key=value ...]
    python -m go2nav.training.world_cached score --cache VAL_CACHE.npz --data ROOT --world RUN/world.pt

`cache`: the slots carried through whole episodes from frame 0 (the bench's `slot_episodes`), saved as vectors
(E, T, K, D) float16, positions (E, T, K, 2) and masses (E, T, K), with the episodes' actions.
`train`: windows of history + rollout frames drawn anywhere in the carried episodes (the carried trainer draws them at
a sweep's fixed starts), the raw-state world loss (`models.slot_world.raw_world_losses`), Adam, P42's schedule and
clipping, the same world weight.
`score`: from the cache, at P33's moments, the forecast position read directly 1, 4 and 8 steps on, with the true actions
and with them zeroed, against hold still and constant velocity, split by straight, bouncing and agent-within-reach
windows; no fitted probe.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from go2nav.data import reactive_balls as data
from go2nav.eval import slot_bench as sb
from go2nav.eval.slot_forecasts import carried
from go2nav.models.slot_world import (SlotWorldConfig, SlotWorldModel, predict_state, raw_world_losses, rollout_state,
                                     slot_state)
from go2nav.training.balls import schedule

SELF_PX = 3.               # P63: a slot within this of the robot's own known position is the robot's

DEFAULTS = dict(steps=8000, batch=16, lr=3e-4, warmup=1000, clip=1., world_weight=.0102, rollout=8, seed=0, data=None,
                inputs='positions', targets='positions',
                world=dict(slot_identity=True, raw_slots=True, loss='l1', relative=True), memory_fraction=.3)


ROBOT_SCALE = 16.          # P61: px; the slot's position relative to the robot is read in these units (reach: 12 px)


def ground_frame(positions, between):
    """P61: view positions (B, T, K, 2) and the actions between frames (B, T - 1, 2) to positions in the window's ground
    frame (the first frame's view, static things fixed) and the robot's path in it (B, T, 2): the view moves by minus
    the robot's step, so each frame's view is the first's moved by the summed actions."""
    offset = torch.cat((torch.zeros_like(between[:, :1]), between.cumsum(1)), 1)               # (B, T, 2)
    return positions+offset[:, :, None], positions.new_tensor(32.)+offset


def ground_rollout(world, states, robot, actions, steps):
    """P61: `rollout_state` in the ground frame. History states (B, N, K, D + 2) (positions over the frame size),
    the robot's path over the history and the rollout (B, N + steps, 2) px, and N - 1 + steps actions."""
    n, size = world.config.history, world.config.size
    sequence, predicted = states, []
    for k in range(steps):
        window = sequence[:, -n:]
        extra = (window[..., -2:]*size-robot[:, k:k+n, None])/ROBOT_SCALE
        nxt = predict_state(world, window, actions[:, k:k+n], extra)[:, -1:]
        predicted.append(nxt)
        sequence = torch.cat((sequence, nxt), 1)
    return torch.cat(predicted, 1)


def ground_losses(world, slots, positions, mass, actions, rollout_steps):
    """P61: `raw_world_losses` in the window's ground frame, with each slot's position relative to the robot as input."""
    n, d, size = world.config.history, world.config.slot_dim, world.config.size
    ground, robot = ground_frame(positions, actions)
    s = slot_state(world, slots, ground)
    target, w = s.detach(), mass.detach()
    spread_v, spread_p = target[..., :d].var()+1e-8, target[..., d:].var()+1e-8

    def error(a, b, m):
        e = (a[..., :d]-b[..., :d]).abs().mean(-1)/spread_v.sqrt()+(a[..., d:]-b[..., d:]).abs().mean(-1)/spread_p.sqrt()
        return (e*m).sum()/(m.sum()+1e-8)

    extra = (ground[:, :n]-robot[:, :n, None])/ROBOT_SCALE
    pred = predict_state(world, s[:, :n], actions[:, :n], extra)
    rolled = ground_rollout(world, s[:, :n], robot, actions, rollout_steps)
    terms = dict(pred=error(pred, target[:, 1:n+1], w[:, 1:n+1]),
                 rollout=error(rolled, target[:, n:n+rollout_steps], w[:, n:n+rollout_steps]))
    terms['world'] = terms['pred']+terms['rollout']
    return terms


def cache(slots_path, root, split, out, policy='interactive', register=False):
    from go2nav.training.object_slots import load
    device = torch.device('cuda')
    torch.cuda.set_per_process_memory_fraction(.3)
    model = load(slots_path, device)
    if register:
        from go2nav.models.registration import Registered
        model = Registered(model)
    frames, labels, _ = data.load(root, policy, split, 't2', mmap=True)
    actions = labels['actions'].astype(np.float32)
    parts = [carried(model, np.ascontiguousarray(frames[i:i+200]), actions[i:i+200], device) for i in range(0, len(frames), 200)]
    v, p, m = (torch.cat([x[j] for x in parts]).numpy() for j in range(3))
    np.savez(out, vectors=v.astype(np.float16), positions=p.astype(np.float32), masses=m.astype(np.float16),
             actions=actions, slots=str(slots_path), data=str(root), split=split, policy=policy)
    print(f'cached {len(v)} episodes of {v.shape[1]} frames from {slots_path} to {out}', flush=True)


def load_cache(path, device, positions='positions'):
    c = np.load(path)
    return (torch.from_numpy(c['vectors'].astype(np.float32)).to(device), torch.from_numpy(c[positions]).to(device),
            torch.from_numpy(c['masses'].astype(np.float32)).to(device), torch.from_numpy(c['actions']).to(device))


def split_losses(world, slots, inputs, targets, mass, actions, rollout_steps):
    """The 2 x 2 diagnosis (after P61): `raw_world_losses` with the inputs' positions and the targets' apart."""
    n, d = world.config.history, world.config.slot_dim
    s, target, w = slot_state(world, slots, inputs), slot_state(world, slots, targets).detach(), mass.detach()
    spread_v, spread_p = target[..., :d].var()+1e-8, target[..., d:].var()+1e-8

    def error(a, b, m):
        e = (a[..., :d]-b[..., :d]).abs().mean(-1)/spread_v.sqrt()+(a[..., d:]-b[..., d:]).abs().mean(-1)/spread_p.sqrt()
        return (e*m).sum()/(m.sum()+1e-8)

    from go2nav.models.slot_world import predict_state as predict
    pred = predict(world, s[:, :n], actions[:, :n])
    rolled = rollout_state(world, s[:, :n], actions, rollout_steps)
    terms = dict(pred=error(pred, target[:, 1:n+1], w[:, 1:n+1]),
                 rollout=error(rolled, target[:, n:n+rollout_steps], w[:, n:n+rollout_steps]))
    terms['world'] = terms['pred']+terms['rollout']
    return terms


def train(cache_path, out, overrides=None):
    cfg = DEFAULTS | (overrides or {})
    device = torch.device('cuda')
    torch.cuda.set_per_process_memory_fraction(cfg['memory_fraction'])
    torch.manual_seed(2026112058+cfg['seed'])
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    v, p, m, a = load_cache(cache_path, device, cfg['inputs'])
    pt = load_cache(cache_path, device, cfg['targets'])[1] if cfg['targets'] != cfg['inputs'] else p
    episodes, length = v.shape[:2]
    config = SlotWorldConfig(**(dict(slot_dim=v.shape[-1], slots=v.shape[2]) | cfg['world']))
    me = None
    if config.self_flag:                             # P63: the robot's own position (proprioception) marks its slot
        _, lab, _ = data.load(cfg['data'], 'interactive', 'train', 't2', mmap=True)
        agent = torch.from_numpy(lab['agent'].astype(np.float32)).to(device)
        me = (p-agent[:, :, None]).norm(dim=-1) < SELF_PX                                   # (E, T, K)
    world = SlotWorldModel(config).to(device)
    params = [q for q in world.parameters() if q.requires_grad]
    optimiser = torch.optim.Adam(params, lr=cfg['lr'])
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimiser, schedule(cfg['warmup'], cfg['steps']))
    window = config.history+cfg['rollout']
    g = torch.Generator(device=device).manual_seed(cfg['seed'])
    (out/'config.json').write_text(json.dumps(cfg | dict(cache=str(cache_path)), indent=1))
    first, ckpt = 1, out/'checkpoint.pt'
    if ckpt.exists():                                # resume (long runs; a restart picks up where it stopped)
        c = torch.load(ckpt, map_location='cpu', weights_only=False)
        world.load_state_dict(c['model']), optimiser.load_state_dict(c['optimiser']), scheduler.load_state_dict(c['scheduler'])
        g.set_state(c['generator'].to(g.get_state().device) if hasattr(c['generator'], 'to') else c['generator'])
        first = c['step']+1
        print(f'resumed from step {c["step"]}', flush=True)
    with open(out/'metrics.jsonl', 'a') as log:
        for step in range(first, cfg['steps']+1):
            e = torch.randint(0, episodes, (cfg['batch'],), generator=g, device=device)
            s = torch.randint(0, length-window+1, (cfg['batch'],), generator=g, device=device)
            t = s[:, None]+torch.arange(window, device=device)
            if cfg['targets'] != cfg['inputs']:
                terms = split_losses(world, v[e[:, None], t], p[e[:, None], t], pt[e[:, None], t], m[e[:, None], t],
                                     a[e[:, None], t[:, :-1]], cfg['rollout'])
            else:
                if config.robot_relative:
                    terms = ground_losses(world, v[e[:, None], t], p[e[:, None], t], m[e[:, None], t],
                                          a[e[:, None], t[:, :-1]], cfg['rollout'])
                else:
                    flag = None if me is None else me[e, s+config.history-1]
                    terms = raw_world_losses(world, v[e[:, None], t], p[e[:, None], t], m[e[:, None], t],
                                             a[e[:, None], t[:, :-1]], cfg['rollout'], flag)
            loss = cfg['world_weight']*terms['world']
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, cfg['clip'])
            optimiser.step()
            scheduler.step()
            if step % 250 == 0:
                log.write(json.dumps(dict(step=step, pred=round(float(terms['pred']), 5),
                                          rollout=round(float(terms['rollout']), 5)))+'\n')
                log.flush()
            if step % cfg.get('checkpoint_every', 5000) == 0 and step < cfg['steps']:
                torch.save(dict(model=world.state_dict(), optimiser=optimiser.state_dict(),
                                scheduler=scheduler.state_dict(), generator=g.get_state(), step=step), ckpt.with_suffix('.tmp'))
                ckpt.with_suffix('.tmp').replace(ckpt)
    torch.save(dict(config=config.to_dict(), model=world.state_dict(), step=cfg['steps']), out/'world.pt')
    print(f'trained {cfg["steps"]} steps: {out}/world.pt', flush=True)


@torch.no_grad()
def score(cache_path, root, world_path, policy='interactive', name=None, first=2, inputs='positions'):
    device = torch.device('cuda')
    torch.cuda.set_per_process_memory_fraction(.3)
    v, p, m, a = load_cache(cache_path, device, inputs)
    _, labels, _ = data.load(root, policy, 'val', 't2', mmap=True)
    st = torch.load(world_path, map_location='cpu', weights_only=False)
    world = SlotWorldModel(SlotWorldConfig(**st['config'])).to(device)
    world.load_state_dict(st['model'])
    world.eval()
    n, size, K = world.config.history, world.config.size, (1, 4, 8)
    obst, live, vis = labels['obstacle'], labels['active'], labels['visible']
    rows = {w: {k: [] for k in K} for w in ('model', 'model, actions zeroed', 'hold', 'velocity')}
    split = []
    for t0 in [t for t in range(2, v.shape[1]-8, 4) if t >= max(first, n-1)]:     # `first`: common moments
        acts = a[:, t0-n+1:t0+8]
        if world.config.robot_relative:              # P61: forecast in the ground frame, then back into the view
            guess = {}
            for which, use in (('model', acts), ('model, actions zeroed', torch.zeros_like(acts))):
                ground, robot = ground_frame(p[:, t0-n+1:t0+1], use[:, :n-1])
                robot = torch.cat((robot, robot[:, -1:]+use[:, n-1:].cumsum(1)), 1)          # the robot's whole path
                out = ground_rollout(world, slot_state(world, v[:, t0-n+1:t0+1], ground), robot, use, 8)
                guess[which] = out[..., -2:]*size-(robot[:, n:, None]-32.)                    # minus the robot's offset
        else:
            hist = slot_state(world, v[:, t0-n+1:t0+1], p[:, t0-n+1:t0+1])
            flag = None
            if world.config.self_flag:               # P63: the slot on the robot's own known position
                agent = torch.from_numpy(labels['agent'][:, t0].astype(np.float32)).to(device)
                flag = (p[:, t0]-agent[:, None]).norm(dim=-1) < SELF_PX
            guess = {'model': rollout_state(world, hist, acts, 8, flag)[..., -2:]*size,
                     'model, actions zeroed': rollout_state(world, hist, torch.zeros_like(acts), 8, flag)[..., -2:]*size}
        guess = {k: x.cpu().numpy() for k, x in guess.items()}
        p0, p1 = p[:, t0].cpu().numpy(), p[:, t0-1].cpu().numpy()
        used = m[:, t0].cpu().numpy() >= sb.IN_USE_PX
        for j in range(obst.shape[2]):
            now = obst[:, t0, j]
            ok = live[:, j] & (vis[:, t0, j] >= sb.VISIBLE)
            d = np.where(used, np.linalg.norm(p0-now[:, None], axis=-1), np.inf)
            slot, e = d.argmin(1), np.flatnonzero((d.min(1) < sb.FOUND_PX) & ok)
            if not len(e):
                continue
            ks = slot[e]
            split.append(np.stack((labels['bounce'][e, t0+1:t0+9, j].any(1), labels['near'][e, t0+1:t0+9, j].any(1),
                                   (vis[e, t0+1:t0+9, j] > .5).all(1)), 1))     # and whether it stays in view
            for k in K:
                truth = obst[e, t0+k, j]
                for w, x in guess.items():
                    rows[w][k].append(np.linalg.norm(x[e, k-1, ks]-truth, axis=-1))
                rows['hold'][k].append(np.linalg.norm(p0[e, ks]-truth, axis=-1))
                rows['velocity'][k].append(np.linalg.norm(p0[e, ks]+k*(p0[e, ks]-p1[e, ks])-truth, axis=-1))
    split = np.concatenate(split)
    groups = {'straight and alone': ~split[:, 0] & ~split[:, 1], 'bouncing': split[:, 0] & ~split[:, 1],
              'agent within reach': split[:, 1], 'stays in view': split[:, 2], 'leaves the view': ~split[:, 2],
              'straight, stays in view': ~split[:, 0] & ~split[:, 1] & split[:, 2],
              'straight, leaves the view': ~split[:, 0] & ~split[:, 1] & ~split[:, 2]}
    result = {w: {str(k): float(np.median(np.concatenate(rows[w][k]))) for k in K} for w in rows}
    result['by window at 8 steps'] = {g: dict(share=float(sel.mean()), **{w: float(np.median(np.concatenate(rows[w][8])[sel]))
                                                                          for w in rows}) for g, sel in groups.items()}
    name = name or Path(world_path).parent.name
    print(f'{name}: obstacles, median px at 1 / 4 / 8 steps (read directly)')
    for w in rows:
        print(f'  {w:22s} ' + ' / '.join(f'{result[w][str(k)]:.2f}' for k in K))
    for g, r in result['by window at 8 steps'].items():
        print(f'  at 8 steps, {g:20s} ({r["share"]:.0%}): ' + ', '.join(f'{w} {r[w]:.2f}' for w in rows))
    Path(world_path).with_name(f'world_scores_{Path(cache_path).stem}.json').write_text(json.dumps(result, indent=1))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)
    c = sub.add_parser('cache')
    c.add_argument('--slots', required=True)
    c.add_argument('--data', required=True)
    c.add_argument('--split', required=True)
    c.add_argument('--out', required=True)
    c.add_argument('--policy', default='interactive')
    c.add_argument('--register', action='store_true')
    t = sub.add_parser('train')
    t.add_argument('--cache', required=True)
    t.add_argument('--out', required=True)
    t.add_argument('--set', action='append', default=[], help='key=value (a DEFAULTS key; the value parsed as JSON)')
    s = sub.add_parser('score')
    s.add_argument('--cache', required=True)
    s.add_argument('--data', required=True)
    s.add_argument('--world', required=True)
    s.add_argument('--policy', default='interactive')
    s.add_argument('--first', type=int, default=2, help='the first moment (to compare models of different history)')
    s.add_argument('--inputs', default='positions', help="the cache's positions to read: positions or true_positions")
    args = parser.parse_args()
    if args.command == 'cache':
        cache(args.slots, args.data, args.split, args.out, args.policy, args.register)
    elif args.command == 'train':
        train(args.cache, args.out, {k: json.loads(v) for k, v in (x.split('=', 1) for x in args.set)})
    else:
        score(args.cache, args.data, args.world, args.policy, first=args.first, inputs=args.inputs)


if __name__ == '__main__':
    main()

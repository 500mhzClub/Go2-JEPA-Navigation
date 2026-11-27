"""P100a (docs/dynamic/PLAN.md P100): training the scene stream (`models.patch_world`) on cached patch features.

- `cache`: a split's frozen DINOv2 features (`data.first_person_features`, one file a feature episode `epNNNN`, the
  corpus's episode NNNN), pooled to the model's grid and standardised per feature by the training split's mean and
  spread (saved with the cache, so both splits share them), as float16, with the episodes' body-frame commands.
- `train`: windows of history + rollout frames drawn at random, the L1 world loss, Adam with P42's schedule, gradient
  clipping, checkpoints every 5,000 steps (a restart resumes). GPU only.

Run: python -m go2nav.training.patch_world cache --features DIR --split train --out CACHE
     python -m go2nav.training.patch_world train --cache CACHE --out DIR [--set key=value ...]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from go2nav.data import reactive_balls as data
from go2nav.models.patch_world import PatchWorldConfig, PatchWorldModel, losses, pool
from go2nav.training.balls import schedule
from go2nav.training.run_log import RunLog, fixed_windows, snapshot, val_path

DEFAULTS = dict(steps=8000, batch=16, lr=3e-4, warmup=1000, clip=1., rollout=8, seed=0, memory_fraction=.4,
                checkpoint_every=1000, snapshot_every=2500, log_every=250, val_every=500, val_windows=256, world=dict())


def cache(features, split, out, grid=8, stats=None, sample=20000, seed=0):
    """Pool and standardise a split's features. `stats`: a training cache whose mean and spread to use (validation);
    without it they are measured on `sample` random training frames' tokens."""
    root = Path(features)
    index = json.loads((root/'index.json').read_text())
    role = dict(train='lewm_train', val='lewm_val')[split]
    units = index['units'][role]
    episodes = np.array([int(u[2:]) for u in units])
    pooled = np.stack([pool(np.load(root/role/f'{u}.npy', mmap_mode='r').astype(np.float32), grid).astype(np.float16)
                       for u in units])                                               # (E, T, N, D)
    if stats is None:
        rng = np.random.default_rng(seed)
        e, t = rng.integers(0, pooled.shape[0], sample), rng.integers(0, pooled.shape[1], sample)
        flat = pooled[e, t].astype(np.float32).reshape(-1, pooled.shape[-1])
        mean, spread = flat.mean(0), flat.std(0)+1e-6
    else:
        s = np.load(stats)
        mean, spread = s['mean'], s['spread']
    for i in range(len(pooled)):                                                      # in place, an episode at a time
        pooled[i] = ((pooled[i].astype(np.float32)-mean)/spread).astype(np.float16)
    _, labels, _ = data.load(index['corpus'], index.get('policy', 'interactive'), split, 't2', mmap=True)
    np.savez(out, features=pooled, mean=mean.astype(np.float32), spread=spread.astype(np.float32),
             actions=np.asarray(labels['actions'])[episodes].astype(np.float32), episodes=episodes, grid=grid,
             source=str(root), data=index['corpus'], policy=index.get('policy', 'interactive'), split=split)
    print(f'cached {len(pooled)} episodes of {pooled.shape[1]} frames, {pooled.shape[2]} tokens of {pooled.shape[3]} '
          f'features, to {out}', flush=True)


def train(cache_path, out, overrides=None):
    cfg = DEFAULTS | (overrides or {})
    device = torch.device('cuda')
    torch.cuda.set_per_process_memory_fraction(cfg['memory_fraction'])
    torch.manual_seed(2026112700+cfg['seed'])
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    c = np.load(cache_path)
    z = torch.from_numpy(c['features']).to(device)                                   # (E, T, N, D) half
    a = torch.from_numpy(c['actions']).to(device)                                    # (E, T - 1, A)
    episodes, length, tokens, dim = z.shape
    config = PatchWorldConfig(**(dict(feature_dim=dim, grid=int(round(tokens**.5)), action_dim=a.shape[-1]) | cfg['world']))
    world = PatchWorldModel(config).to(device)
    optimiser = torch.optim.Adam(world.parameters(), lr=cfg['lr'])
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimiser, schedule(cfg['warmup'], cfg['steps']))
    window = config.history+cfg['rollout']
    g = torch.Generator(device=device).manual_seed(cfg['seed'])
    (out/'config.json').write_text(json.dumps(cfg | dict(cache=str(cache_path)), indent=1))
    validation = None                               # run_log: the losses on fixed validation windows
    vp = val_path(cache_path) if cfg['val_every'] else None
    if vp is not None:
        cv = np.load(vp)
        vz, va = torch.from_numpy(cv['features']).to(device), torch.from_numpy(cv['actions']).to(device)
        ve, vt = (x.to(device) for x in fixed_windows(vz.shape[0], vz.shape[1], window, cfg['val_windows']))
        validation = (vz, va, ve, vt)

    @torch.no_grad()
    def validate():
        vz, va, ve, vt = validation
        sums, count = {}, 0
        for j in range(0, len(ve), cfg['batch']):
            ej, tj = ve[j:j+cfg['batch']], vt[j:j+cfg['batch']]
            for k, x in losses(world, vz[ej[:, None], tj].float(), va[ej[:, None], tj[:, :-1]], cfg['rollout']).items():
                sums[k] = sums.get(k, 0.)+float(x)*len(ej)
            count += len(ej)
        return {f'val_{k}': round(x/count, 5) for k, x in sums.items()}

    first, ckpt = 1, out/'checkpoint.pt'
    if ckpt.exists():
        k = torch.load(ckpt, map_location='cpu', weights_only=False)
        world.load_state_dict(k['model']), optimiser.load_state_dict(k['optimiser']), scheduler.load_state_dict(k['scheduler'])
        g.set_state(k['generator'].to(g.get_state().device) if hasattr(k['generator'], 'to') else k['generator'])
        first = k['step']+1
        print(f'resumed from step {k["step"]}', flush=True)
    with RunLog(out/'metrics.jsonl', episodes*(length-window+1), cfg['batch'], first) as log:
        for step in range(first, cfg['steps']+1):
            e = torch.randint(0, episodes, (cfg['batch'],), generator=g, device=device)
            s = torch.randint(0, length-window+1, (cfg['batch'],), generator=g, device=device)
            t = s[:, None]+torch.arange(window, device=device)
            terms = losses(world, z[e[:, None], t].float(), a[e[:, None], t[:, :-1]], cfg['rollout'])
            optimiser.zero_grad(set_to_none=True)
            terms['world'].backward()
            torch.nn.utils.clip_grad_norm_(world.parameters(), cfg['clip'])
            optimiser.step()
            scheduler.step()
            extra = validate() if validation is not None and step % cfg['val_every'] == 0 else None
            if step % cfg['log_every'] == 0 or step == cfg['steps'] or extra:
                log.write(step, terms, scheduler.get_last_lr()[0], extra)
            if cfg['snapshot_every'] and step % cfg['snapshot_every'] == 0 and step < cfg['steps']:
                snapshot(out, step, config.to_dict(), world)                 # every length kept for the benches
            if step % cfg['checkpoint_every'] == 0 and step < cfg['steps']:
                torch.save(dict(model=world.state_dict(), optimiser=optimiser.state_dict(), scheduler=scheduler.state_dict(),
                                generator=g.get_state(), step=step), ckpt.with_suffix('.tmp'))
                ckpt.with_suffix('.tmp').replace(ckpt)
    torch.save(dict(config=config.to_dict(), model=world.state_dict(), step=cfg['steps']), out/'world.pt')
    print(f'trained {cfg["steps"]} steps: {out}/world.pt', flush=True)


def load(path, device):
    st = torch.load(path, map_location='cpu', weights_only=False)
    world = PatchWorldModel(PatchWorldConfig(**st['config'])).to(device)
    world.load_state_dict(st['model'])
    return world.eval()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)
    c = sub.add_parser('cache')
    c.add_argument('--features', required=True)
    c.add_argument('--split', required=True, choices=('train', 'val'))
    c.add_argument('--out', required=True)
    c.add_argument('--grid', type=int, default=8)
    c.add_argument('--stats', default=None, help='the training cache whose mean and spread standardise this split')
    t = sub.add_parser('train')
    t.add_argument('--cache', required=True)
    t.add_argument('--out', required=True)
    t.add_argument('--set', action='append', default=[], help='key=value (JSON values)')
    args = parser.parse_args()
    if args.command == 'cache':
        cache(args.features, args.split, args.out, args.grid, args.stats)
    else:
        overrides = {}
        for kv in args.set:
            k, v = kv.split('=', 1)
            try:
                overrides[k] = json.loads(v)
            except json.JSONDecodeError:
                overrides[k] = v
        train(args.cache, args.out, overrides)


if __name__ == '__main__':
    main()

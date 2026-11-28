"""P116 (Option A): train `models.lifted_world.LiftedWorldModel` in the moment-local ground frame on cached first-person
feature slots (`p99_{train,val}.npz` and `p99_{train,val}_branches.npz`), weighted by label-free objectness.

    python -m go2nav.training.lifted_world train --cache CACHE.npz --branches BRANCHES.npz --out RUN
        [--objectness HEAD.pt] [--set key=value ...]

Every episode window and branch moment is transformed on the fly into its **moment-local ground frame** (origin at the
robot's pose at the history's last frame `ref = history - 1`, aligned with its heading there): zero global GPS, exact
SE(2) invariance. Lifted slot positions use the stated apparent-size calibration (`eval.fp_planning.distance_of`,
`lift`); on the Go2, RGB-D depth + VO supplies the same lifted coordinates directly.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from go2nav.data import reactive_balls as data
from go2nav.eval.fp_planning import distance_of, lift
from go2nav.models.lifted_world import (LiftedWorldConfig, LiftedWorldModel, lifted_branch_losses, lifted_world_losses,
                                        to_local)
from go2nav.training.balls import schedule
from go2nav.training.run_log import RunLog, fixed_windows, snapshot, val_path

DEFAULTS = dict(
    steps=16000, batch=32, branch_batch=32, lr=3e-4, warmup=1000, clip=1., rollout=8, seed=0,
    branch_weight=1., log_every=250, val_every=500, val_windows=256, snapshot_every=4000, checkpoint_every=2000,
    memory_fraction=.45, obj_lo=.3, obj_span=.4, obj_floor=.05,
    world=dict(slot_dim=128, use_vectors=True, slots=6, history=12, rollout_detach=True),
)


def objectness_weights(vectors, masses, head_path, lo=.3, span=.4, floor=.05, device='cpu'):
    """Label-free per-slot-frame weights from a trained objectness head (`p115_head.pt`), zero where empty."""
    held = (masses >= 1.).astype(np.float32)
    if not head_path:
        return held
    h = torch.load(head_path, map_location='cpu', weights_only=False)
    net = torch.nn.Sequential(torch.nn.Linear(128, 128), torch.nn.GELU(), torch.nn.Linear(128, 128), torch.nn.GELU(),
                              torch.nn.Linear(128, 1)).to(device)
    net.load_state_dict(h['model'])
    net.eval()
    mu, sd = h['mu'].to(device), h['sd'].to(device)
    flat = vectors.reshape(-1, vectors.shape[-1])
    out = np.empty(len(flat), np.float32)
    with torch.no_grad():
        for i in range(0, len(flat), 65536):
            x = torch.from_numpy(flat[i:i+65536].astype(np.float32)).to(device)
            out[i:i+65536] = net((x-mu)/sd)[..., 0].cpu().numpy()
    score = out.reshape(vectors.shape[:-1])
    return np.clip((score-lo)/span, floor, 1.).astype(np.float32)*held


def load_lifted_episodes(cache_path, head_path, cfg, device):
    """Load slot cache + robot odometry poses and lift every slot observation to world coordinates (then transformed
    to moment-local coordinates per sampled window)."""
    c = np.load(cache_path)
    ep = c['episodes']
    _, lab, _ = data.load(str(c['data']), str(c['policy']), str(c['split']), 't2', mmap=True)
    ag = np.asarray(lab['agent_world'][ep], np.float32)                  # (E, T, 2)
    hd = np.asarray(lab['heading'][ep], np.float32)                      # (E, T)
    pos = c['positions'].astype(np.float64)                              # (E, T, K, 2)
    mass = c['masses'].astype(np.float64)                                # (E, T, K)
    world_pos = lift(ag[:, :, None].astype(np.float64), hd[:, :, None].astype(np.float64),
                     pos[..., 0], distance_of(np.log(mass+1.))).astype(np.float32)
    w = objectness_weights(c['vectors'], c['masses'], head_path, cfg['obj_lo'], cfg['obj_span'], cfg['obj_floor'], device)
    return (torch.from_numpy(c['vectors'].astype(np.float32)).to(device),
            torch.from_numpy(world_pos).to(device),
            torch.from_numpy(w).to(device),
            torch.from_numpy(ag).to(device),
            torch.from_numpy(hd).to(device))


def load_lifted_branches(branches_path, head_path, cfg, device):
    """Load paired branch cache and pre-transform every moment into its moment-local ground frame."""
    b = np.load(branches_path)
    ep, t0 = b['episodes'], b['t0'].astype(int)
    _, lab, br = data.load(str(b['data']), str(b['policy']), str(b['split']), 't2', mmap=True)
    e_n, m_n, hist_n, k_n, _ = b['hist_vectors'].shape
    tapes_n, steps_n = b['branch_actions'].shape[2:4]
    ag_ep = np.asarray(lab['agent_world'][ep], np.float64)               # (E, T, 2)
    hd_ep = np.asarray(lab['heading'][ep], np.float64)                   # (E, T)
    idx = np.clip(t0[:, :, None]-hist_n+1+np.arange(hist_n), 0, None)    # (E, M, H)
    ei = np.arange(e_n)[:, None, None]
    hag, hhd = ag_ep[ei, idx], hd_ep[ei, idx]                            # (E, M, H, ...)
    hp_w = lift(hag[..., None, :], hhd[..., None], b['hist_positions'].astype(np.float64)[..., 0],
                distance_of(np.log(b['hist_masses'].astype(np.float64)+1.)))
    bag = np.asarray(br['agent'][ep], np.float64)                        # (E, M, A, S, 2)
    bhd = np.asarray(br['heading'][ep][:, :, :, 1:], np.float64)         # (E, M, A, S)
    bp_w = lift(bag[..., None, :], bhd[..., None], b['branch_positions'].astype(np.float64)[..., 0],
                distance_of(np.log(b['branch_masses'].astype(np.float64)+1.)))

    # Moment-local origin = robot pose at history's last frame (moment t0)
    orig = torch.from_numpy(hag[:, :, -1].astype(np.float32))            # (E, M, 2)
    h0 = torch.from_numpy(hhd[:, :, -1].astype(np.float32))              # (E, M)
    hist_p = to_local(torch.from_numpy(hp_w.astype(np.float32)), orig[:, :, None, None], h0[:, :, None, None])
    branch_p = to_local(torch.from_numpy(bp_w.astype(np.float32)), orig[:, :, None, None, None], h0[:, :, None, None, None])
    hist_r = to_local(torch.from_numpy(hag.astype(np.float32)), orig[:, :, None], h0[:, :, None])          # (E, M, H, 2)
    branch_r = to_local(torch.from_numpy(bag.astype(np.float32)), orig[:, :, None, None], h0[:, :, None, None])
    robot_poses = torch.cat((hist_r[:, :, None].expand(-1, -1, tapes_n, -1, -1), branch_r), 3)             # (E, M, A, H+S, 2)
    bw = objectness_weights(b['branch_vectors'], b['branch_masses'], head_path, cfg['obj_lo'], cfg['obj_span'],
                            cfg['obj_floor'], device)
    return dict(
        hist_v=torch.from_numpy(b['hist_vectors']).to(device),           # float16 on GPU
        hist_p=hist_p.to(device),
        branch_v=torch.from_numpy(b['branch_vectors']).to(device),       # float16 on GPU
        branch_p=branch_p.to(device),
        branch_w=torch.from_numpy(bw).to(device),
        robot_poses=robot_poses.to(device),
    )


def local_window(v, wp, w, ag, hd, e, t, ref):
    """Gather windows `(e, t)` and convert positions and robot poses into the moment-local ground frame at frame `ref`."""
    wv = v[e[:, None], t]
    pos = wp[e[:, None], t]
    ww = w[e[:, None], t]
    r_ag = ag[e[:, None], t]
    r_hd = hd[e[:, None], t]
    orig = r_ag[:, ref]                                                  # (B, 2)
    h0 = r_hd[:, ref]                                                    # (B,)
    pos_loc = to_local(pos, orig[:, None, None], h0[:, None, None])
    r_loc = to_local(r_ag, orig[:, None], h0[:, None])
    return wv, pos_loc, ww, r_loc


def train(cache_path, branches_path, out, objectness_path=None, overrides=None):
    cfg = DEFAULTS | (overrides or {})
    if 'world' in (overrides or {}):
        cfg['world'] = DEFAULTS['world'] | overrides['world']
    device = torch.device('cuda')
    torch.cuda.set_per_process_memory_fraction(cfg['memory_fraction'])
    torch.manual_seed(2026112800+cfg['seed'])
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    v, wp, w, ag, hd = load_lifted_episodes(cache_path, objectness_path, cfg, device)
    episodes, length = v.shape[:2]
    b = load_lifted_branches(branches_path, objectness_path, cfg, device) if branches_path else None
    config = LiftedWorldConfig(**(cfg['world'] | dict(slot_dim=v.shape[-1], slots=v.shape[2])))
    model = LiftedWorldModel(config).to(device)
    optimiser = torch.optim.Adam(model.parameters(), lr=cfg['lr'])
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimiser, schedule(cfg['warmup'], cfg['steps']))
    window = config.history+max(cfg['rollout'], 1)
    ref = config.history-1
    g = torch.Generator(device=device).manual_seed(cfg['seed'])
    (out/'config.json').write_text(json.dumps(cfg | dict(cache=str(cache_path), branches=str(branches_path),
                                                         objectness=str(objectness_path)), indent=1))

    vp = val_path(cache_path)
    validation = None
    if cfg['val_every'] and vp is not None:
        vv, vwp, vw, vag, vhd = load_lifted_episodes(vp, objectness_path, cfg, device)
        vr = cfg['rollout'] or 8
        ve, vt = (x.to(device) for x in fixed_windows(vv.shape[0], vv.shape[1], config.history+vr, cfg['val_windows']))
        validation = (vv, vwp, vw, vag, vhd, ve, vt, vr)

    @torch.no_grad()
    def validate():
        model.eval()
        vv, vwp, vw, vag, vhd, ve, vt, vr = validation
        sums, count = {}, 0
        for j in range(0, len(ve), cfg['batch']):
            ej, tj = ve[j:j+cfg['batch']], vt[j:j+cfg['batch']]
            wv, pl, ww, rl = local_window(vv, vwp, vw, vag, vhd, ej, tj, ref)
            got = lifted_world_losses(model, wv, pl, ww, rl, vr)
            for k, x in got.items():
                sums[k] = sums.get(k, 0.)+float(x)*len(ej)
            count += len(ej)
        model.train()
        return {f'val_{k}': round(x/count, 5) for k, x in sums.items()}

    first, ckpt = 1, out/'checkpoint.pt'
    if ckpt.exists():
        c = torch.load(ckpt, map_location='cpu', weights_only=False)
        model.load_state_dict(c['model']), optimiser.load_state_dict(c['optimiser']), scheduler.load_state_dict(c['scheduler'])
        g.set_state(c['generator'].to(g.get_state().device) if hasattr(c['generator'], 'to') else c['generator'])
        first = c['step']+1
        print(f'resumed from step {c["step"]}', flush=True)

    b_e, b_m = (b['hist_p'].shape[:2] if b is not None else (0, 0))
    model.train()
    with RunLog(out/'metrics.jsonl', episodes*(length-window+1), cfg['batch'], first) as log:
        for step in range(first, cfg['steps']+1):
            e = torch.randint(0, episodes, (cfg['batch'],), generator=g, device=device)
            s = torch.randint(0, length-window+1, (cfg['batch'],), generator=g, device=device)
            t = s[:, None]+torch.arange(window, device=device)
            wv, pl, ww, rl = local_window(v, wp, w, ag, hd, e, t, ref)
            terms = lifted_world_losses(model, wv, pl, ww, rl, cfg['rollout'])
            if b is not None and cfg['branch_weight']:
                be = torch.randint(0, b_e, (cfg['branch_batch'],), generator=g, device=device)
                bm = torch.randint(0, b_m, (cfg['branch_batch'],), generator=g, device=device)
                terms['branch'] = lifted_branch_losses(
                    model, b['hist_v'][be, bm].float(), b['hist_p'][be, bm], b['branch_v'][be, bm].float(),
                    b['branch_p'][be, bm], b['branch_w'][be, bm], b['robot_poses'][be, bm], cfg['rollout'])
                terms['world'] = terms['world']+cfg['branch_weight']*terms['branch']
            optimiser.zero_grad(set_to_none=True)
            terms['world'].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg['clip'])
            optimiser.step()
            scheduler.step()
            extra = validate() if validation is not None and step % cfg['val_every'] == 0 else None
            if step % cfg['log_every'] == 0 or step == cfg['steps'] or extra:
                log.write(step, terms, scheduler.get_last_lr()[0], extra)
            if cfg['snapshot_every'] and step % cfg['snapshot_every'] == 0 and step < cfg['steps']:
                snapshot(out, step, config.to_dict(), model)
            if cfg['checkpoint_every'] and step % cfg['checkpoint_every'] == 0 and step < cfg['steps']:
                torch.save(dict(model=model.state_dict(), optimiser=optimiser.state_dict(),
                                scheduler=scheduler.state_dict(), generator=g.get_state(), step=step), ckpt.with_suffix('.tmp'))
                ckpt.with_suffix('.tmp').replace(ckpt)
    torch.save(dict(config=config.to_dict(), model=model.state_dict(), step=cfg['steps']), out/'world.pt')
    print(f'trained {cfg["steps"]} steps: {out}/world.pt', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)
    t = sub.add_parser('train')
    t.add_argument('--cache', required=True)
    t.add_argument('--branches', default=None)
    t.add_argument('--objectness', default=None)
    t.add_argument('--out', required=True)
    t.add_argument('--set', action='append', default=[])
    args = parser.parse_args()
    overrides = {k: json.loads(v) for k, v in (x.split('=', 1) for x in args.set)}
    train(args.cache, args.branches, args.out, args.objectness, overrides)


if __name__ == '__main__':
    main()

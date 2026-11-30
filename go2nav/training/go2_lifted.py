"""P117 (Milestone M4, docs/dynamic/PLAN.md): train `LiftedWorldModel` on Go2 Genesis camera slots + range lifting.

    python -m go2nav.training.go2_lifted train --cache-dir outputs/go2_lifted/cache --out RUN_DIR \
        [--seed 0] [--steps 8000] [--no-vectors] [--branch-weight 0.5]

**Zero privileged inputs at deployment:** episode loss is 100% self-supervised on carried `s2` VideoSAUR slots lifted
with onboard range scans and odometry, weighted by a label-free moving-slot cue (moving valid slots = 1.0, static valid
slots = 0.15 so corridor wall context stays alive in the slot latents).
**Sim-time counterfactual branches (explicitly disclosed):** `lifted_branch_losses` supervises the between-tape
position contrast about the 4-tape mean (`hold`, `advance`, `retreat`, `random_safe`) using deterministic kinematic
walker replay from shared `train` moments; zero simulator states or branches are ever used at inference.
"""
import argparse
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch

from go2nav.data.go2_lifted import HISTORY_STEPS, ROLLOUT_STEPS, STEP_FRAMES
from go2nav.models.lifted_world import (LiftedWorldConfig, LiftedWorldModel, lifted_branch_losses, lifted_world_losses,
                                        to_local)
from go2nav.training.run_log import RunLog, snapshot

MEMORY_FRACTION = float(os.environ.get('GO2_LIFTED_MEM_FRAC', '.82'))
DEFAULTS = dict(
    seed=0,
    steps=8000,
    batch=128,
    branch_batch=32,
    lr=3e-4,
    warmup=400,
    grad_clip=1.,
    branch_weight=.5,
    rollout_steps=ROLLOUT_STEPS,
    static_weight=.15,
    move_min_m=.04,
    move_max_m=.25,
    max_step_m=.25,
    range_noise_frac=0.,
    log_every=250,
    val_every=500,
    checkpoint_every=2000,
    snapshot_every=4000,
    model=dict(
        slot_dim=128,
        use_vectors=True,
        slots=6,
        history=HISTORY_STEPS,
        latent=128,
        depth=4,
        heads=4,
        head_dim=16,
        mlp=256,
        scale_px=4.,
        step_px=.15,
        reach_px=1.2,
        cutoff_near=1.6,
        cutoff_far=2.2,
        interaction_hidden=128,
        rollout_detach=True,
        passive_weight=.25,
    ),
)


def causal_history_valid(pos_w, valid, max_step_m=.25):
    """Purely causal, label-free track continuity over an observed history (B, H, K, 2) and (B, H, K) bool:
    walking backward from the present frame `H - 1`, any slot step exceeding `max_step_m` (a wall-edge range glitch or
    slot rebinding from another object) breaks the history so earlier frames are marked invalid."""
    h = valid.shape[1]
    out = torch.zeros_like(valid, dtype=torch.bool)
    out[:, -1] = valid[:, -1]
    for s in range(h-2, -1, -1):
        step = (pos_w[:, s+1]-pos_w[:, s]).norm(dim=-1)
        out[:, s] = out[:, s+1] & valid[:, s] & (step <= max_step_m)
    return out


def forward_continuity(pos_w, valid, t0, max_step_m=.25):
    """Label-free forward continuity from anchor frame `t0` across a full window (B, T, K, 2): marks future targets
    `t0 + 1 .. T - 1` continuous only while every consecutive 0.4 s step stays valid and within `max_step_m`."""
    t_len = valid.shape[1]
    out = torch.zeros_like(valid, dtype=torch.bool)
    out[:, t0] = valid[:, t0]
    for s in range(t0+1, t_len):
        step = (pos_w[:, s]-pos_w[:, s-1]).norm(dim=-1)
        out[:, s] = out[:, s-1] & valid[:, s] & (step <= max_step_m)
    return out


def label_free_slot_weights(starts, pos_w, valid, static_weight=.15, move_min=.04, move_max=.25):
    """Label-free per-frame slot weights (N, K): valid slots moving cleanly over 0.4 s (STEP_FRAMES) get 1.0,
    valid static slots get `static_weight` (keeping wall/corridor context in the transformer), invalid slots get 0.0."""
    n, k = valid.shape
    w = np.where(valid, static_weight, 0.).astype(np.float32)
    for a, b in zip(starts[:-1], starts[1:]):
        if b-a <= STEP_FRAMES:
            continue
        p = pos_w[a:b]
        v = valid[a:b]
        disp = np.linalg.norm(np.nan_to_num(p[STEP_FRAMES:])-np.nan_to_num(p[:-STEP_FRAMES]), axis=-1)
        moving = v[STEP_FRAMES:] & v[:-STEP_FRAMES] & (disp >= move_min) & (disp <= move_max)
        # Mark both endpoints of a clean moving step
        w[a+STEP_FRAMES:b][moving] = 1.
        w[a:b-STEP_FRAMES][moving] = 1.
    return w


def add_radial_range_noise(pos_w, pose, valid, noise_frac, seed=0):
    """P119 controlled depth-noise intervention: perturb every valid lifted slot's radial range from the robot camera
    by multiplicative Gaussian noise N(0, noise_frac^2) while preserving exact bearing (matching monocular apparent-size
    depth noise)."""
    if not noise_frac or noise_frac <= 0.:
        return pos_w
    rng = np.random.default_rng(seed)
    scale = np.clip(1.+rng.normal(0., float(noise_frac), size=valid.shape), .25, 2.5).astype(np.float32)
    origin = pose[:, None, :2].astype(np.float32)
    d = np.nan_to_num(pos_w, nan=0.).astype(np.float32)-origin
    noisy = origin+d*scale[..., None]
    return np.where(valid[..., None], noisy, pos_w).astype(np.float32)


def noise_max_step(noise_frac, base=.25):
    """Noise-aware label-free continuity threshold: admits noisy radial steps while still dropping >1 m wall jumps."""
    return float(base+4.*max(0., float(noise_frac)))


class Go2Split:
    """One Go2 split's lifted camera slots and counterfactual branches held on the GPU for zero-stall training."""

    def __init__(self, slots_path, branches_path, device, static_weight=.15, move_min=.04, move_max=.25,
                 max_step_m=.25, range_noise_frac=0., noise_seed=0):
        d = np.load(slots_path, allow_pickle=False)
        starts = d['starts']
        valid = d['valid']
        pose = d['pose']
        pos_w = add_radial_range_noise(d['pos_w'], pose, valid, range_noise_frac, seed=noise_seed)
        eff_max_step = noise_max_step(range_noise_frac, max_step_m)
        eff_move_max = noise_max_step(range_noise_frac, move_max)
        weights = label_free_slot_weights(starts, pos_w, valid, static_weight, move_min, eff_move_max)
        self.max_step_m = eff_max_step

        self.starts = starts
        self.vectors = torch.from_numpy(d['vectors']).to(device)                    # (N, 6, 128) float16
        self.pos_w = torch.from_numpy(np.nan_to_num(pos_w, nan=0.)).to(device)      # (N, 6, 2) float32
        self.valid = torch.from_numpy(valid).to(device)                             # (N, 6) bool
        self.weights = torch.from_numpy(weights).to(device)                         # (N, 6) float32
        self.pose = torch.from_numpy(pose).to(device)                               # (N, 3) float32

        # Valid episode window starts (indices into flat N array)
        span = (HISTORY_STEPS+ROLLOUT_STEPS-1)*STEP_FRAMES
        win_starts = []
        for a, b in zip(starts[:-1], starts[1:]):
            if b-a > span:
                win_starts.append(np.arange(a, b-span, dtype=np.int64))
        self.win_starts = torch.from_numpy(np.concatenate(win_starts)).to(device)
        self.device = device

        # Counterfactual branches (optional)
        self.has_branches = branches_path is not None and Path(branches_path).exists()
        if self.has_branches:
            br = np.load(branches_path, allow_pickle=False)
            u_idx = br['unit_idx'].astype(np.int64)
            t0_local = br['t0'].astype(np.int64)
            t0_abs = starts[u_idx]+t0_local
            self.br_t0 = torch.from_numpy(t0_abs).to(device)                        # (M,)
            self.br_rp = torch.from_numpy(br['robot_poses']).to(device)             # (M, 4, H+S, 2)
            # Assemble per-slot sim-time branch position targets in world coordinates:
            # walker-bound slots receive their walker's exact counterfactual delta; static slots stay fixed (delta = 0).
            m_n = len(t0_abs)
            k_s = valid.shape[1]
            wb = br['walkers_branch']                                               # (M, 4, S, 4, 2)
            wt0 = br['walkers_t0']                                                  # (M, 4, 2)
            match = br['slot_match']                                                # (M, 6) int8
            bp = np.zeros((m_n, 4, ROLLOUT_STEPS, k_s, 2), np.float32)
            bw = np.zeros((m_n, 4, ROLLOUT_STEPS, k_s), np.float32)
            for i in range(m_n):
                p0 = np.nan_to_num(pos_w[t0_abs[i]], nan=0.)                        # (6, 2)
                v0 = valid[t0_abs[i]]
                for k in range(k_s):
                    if not v0[k]:
                        continue
                    wk = int(match[i, k])
                    if wk >= 0 and np.isfinite(wb[i, :, :, wk]).all() and np.isfinite(wt0[i, wk]).all():
                        bp[i, :, :, k] = p0[k][None, None]+(wb[i, :, :, wk]-wt0[i, wk][None, None])
                        bw[i, :, :, k] = 1.
                    else:
                        bp[i, :, :, k] = p0[k][None, None]
                        bw[i, :, :, k] = static_weight
            self.br_pos_w = torch.from_numpy(bp).to(device)
            self.br_w = torch.from_numpy(bw).to(device)

    def sample_episodes(self, idx):
        """Build moment-local episode windows for flat start indices `idx` (B,), with label-free track continuity:
        - history frames (0..H-1) use causal backward continuity from t0 so pre-rebinding jumps are masked;
        - teacher-forced targets (1..H) require a continuous single step <= max_step_m;
        - rollout targets (H..H+S-1) require uninterrupted forward continuity from t0 so wall-rebinding jumps are not
          learned as object motion."""
        total_steps = HISTORY_STEPS+ROLLOUT_STEPS
        offsets = torch.arange(total_steps, device=self.device)*STEP_FRAMES         # (T,)
        frames = idx[:, None]+offsets[None]                                         # (B, T)
        t0_frame = frames[:, HISTORY_STEPS-1]
        orig = self.pose[t0_frame, :2]                                              # (B, 2)
        h0 = self.pose[t0_frame, 2]                                                 # (B,)
        v = self.vectors[frames].float()                                            # (B, T, K, 128)
        pw = self.pos_w[frames]
        p_loc = to_local(pw, orig[:, None, None], h0[:, None, None])
        raw_val = self.valid[frames]                                                # (B, T, K)
        # Causal history validity + forward continuity for rollout targets (100% label-free)
        hist_val = causal_history_valid(pw[:, :HISTORY_STEPS], raw_val[:, :HISTORY_STEPS], self.max_step_m)
        val = raw_val.clone()
        val[:, :HISTORY_STEPS] = hist_val
        w = self.weights[frames].clone()
        # Teacher-forced target s (1..H) must be a continuous 0.4 s step from s-1
        tf_step = (pw[:, 1:HISTORY_STEPS+1]-pw[:, :HISTORY_STEPS]).norm(dim=-1)
        tf_cont = raw_val[:, 1:HISTORY_STEPS+1] & raw_val[:, :HISTORY_STEPS] & (tf_step <= self.max_step_m)
        w[:, 1:HISTORY_STEPS+1] = w[:, 1:HISTORY_STEPS+1]*tf_cont.float()
        # Rollout targets (H..T-1) must stay continuously tracked from t0 = H - 1
        fwd_cont = forward_continuity(pw, raw_val, HISTORY_STEPS-1, self.max_step_m)
        w[:, HISTORY_STEPS:] = w[:, HISTORY_STEPS:]*fwd_cont[:, HISTORY_STEPS:].float()
        rp_loc = to_local(self.pose[frames, :2], orig[:, None], h0[:, None])        # (B, T, 2)
        return v, p_loc, w, rp_loc, val

    def sample_branches(self, idx):
        """Build moment-local counterfactual branch batches for branch indices `idx` (B,)."""
        t0 = self.br_t0[idx]                                                        # (B,)
        hist_off = torch.arange(-(HISTORY_STEPS-1), 1, device=self.device)*STEP_FRAMES
        h_frames = t0[:, None]+hist_off[None]                                       # (B, H)
        orig = self.pose[t0, :2]                                                    # (B, 2)
        h0 = self.pose[t0, 2]                                                       # (B,)
        hv = self.vectors[h_frames].float()
        hpw = self.pos_w[h_frames]
        hp_loc = to_local(hpw, orig[:, None, None], h0[:, None, None])
        hval = causal_history_valid(hpw, self.valid[h_frames], self.max_step_m)
        bp_loc = to_local(self.br_pos_w[idx], orig[:, None, None, None], h0[:, None, None, None])
        bw = self.br_w[idx]
        rp_loc = to_local(self.br_rp[idx], orig[:, None, None], h0[:, None, None])
        return hv, hp_loc, bp_loc, bw, rp_loc, hval


def schedule(warmup, total):
    def f(step):
        if step < warmup:
            return (step+1)/max(1, warmup)
        return .5*(1.+math.cos(math.pi*min(1., (step-warmup)/max(1, total-warmup))))
    return f


def train(cache_dir, out, cfg):
    cache_dir, out = Path(cache_dir), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    if device.type == 'cuda':
        torch.cuda.set_per_process_memory_fraction(MEMORY_FRACTION, device)
    torch.manual_seed(cfg['seed'])
    np.random.seed(cfg['seed'])

    rn = float(cfg.get('range_noise_frac', 0.))
    tr = Go2Split(cache_dir/'train_slots.npz', cache_dir/'train_branches.npz', device,
                  cfg['static_weight'], cfg['move_min_m'], cfg['move_max_m'], cfg['max_step_m'],
                  range_noise_frac=rn, noise_seed=101)
    va = Go2Split(cache_dir/'val_slots.npz', cache_dir/'val_branches.npz', device,
                  cfg['static_weight'], cfg['move_min_m'], cfg['move_max_m'], cfg['max_step_m'],
                  range_noise_frac=rn, noise_seed=202)
    print(f'Loaded Go2 splits on {device}: train_win={len(tr.win_starts)}, train_br={len(tr.br_t0)}, '
          f'val_win={len(va.win_starts)}, val_br={len(va.br_t0)}', flush=True)

    mcfg = LiftedWorldConfig(**cfg['model'])
    model = LiftedWorldModel(mcfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg['lr'], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, schedule(cfg['warmup'], cfg['steps']))
    (out/'config.json').write_text(json.dumps(cfg, indent=1)+'\n')

    step = 0
    ckpt = out/'checkpoint.pt'
    if ckpt.exists():
        st = torch.load(ckpt, map_location=device, weights_only=False)
        model.load_state_dict(st['model'])
        opt.load_state_dict(st['opt'])
        sched.load_state_dict(st['sched'])
        step = int(st['step'])
        print(f'Resumed from {ckpt} at step {step}', flush=True)

    gen = torch.Generator(device=device).manual_seed(cfg['seed']+1+step)
    val_gen = torch.Generator(device=device).manual_seed(0)
    val_ep_idx = va.win_starts[torch.randint(len(va.win_starts), (256,), generator=val_gen, device=device)]
    val_br_idx = torch.randint(len(va.br_t0), (min(128, len(va.br_t0)),), generator=val_gen, device=device)
    run_log = RunLog(out/'metrics.jsonl', len(tr.win_starts), cfg['batch'], step+1)

    t0 = time.time()
    sums, n_acc = {}, 0
    while step < cfg['steps']:
        model.train()
        ep_idx = tr.win_starts[torch.randint(len(tr.win_starts), (cfg['batch'],), generator=gen, device=device)]
        v, p_loc, w, rp_loc, val = tr.sample_episodes(ep_idx)
        terms = lifted_world_losses(model, v, p_loc, w, rp_loc, cfg['rollout_steps'], valid=val)
        loss = terms['world']
        if cfg['branch_weight'] > 0 and tr.has_branches:
            br_idx = torch.randint(len(tr.br_t0), (cfg['branch_batch'],), generator=gen, device=device)
            hv, hp, bp, bw, brp, hval = tr.sample_branches(br_idx)
            bl = lifted_branch_losses(model, hv, hp, None, bp, bw, brp, cfg['rollout_steps'],
                                      hist_valid=hval, use_branch_vectors=False)
            loss = loss+cfg['branch_weight']*bl
            terms['branch'] = bl
        else:
            terms['branch'] = loss*0.

        opt.zero_grad(set_to_none=True)
        loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg['grad_clip'])
        opt.step(), sched.step()
        step, n_acc = step+1, n_acc+1

        for k, val_t in (*terms.items(), ('total', loss), ('grad', gnorm)):
            sums[k] = sums.get(k, 0.)+float(val_t.detach() if torch.is_tensor(val_t) else val_t)

        val_extra = None
        if cfg['val_every'] and (step % cfg['val_every'] == 0 or step == cfg['steps']):
            model.eval()
            with torch.no_grad():
                vv, vp, vw, vrp, vval = va.sample_episodes(val_ep_idx)
                vt = lifted_world_losses(model, vv, vp, vw, vrp, cfg['rollout_steps'], valid=vval)
                val_extra = {f'val_{k}': round(float(val_t), 5) for k, val_t in vt.items()}
                if va.has_branches:
                    bhv, bhp, bbp, bbw, bbrp, bhval = va.sample_branches(val_br_idx)
                    vbl = lifted_branch_losses(model, bhv, bhp, None, bbp, bbw, bbrp, cfg['rollout_steps'],
                                               hist_valid=bhval, use_branch_vectors=False)
                    val_extra['val_branch'] = round(float(vbl), 5)
            print(f'  [val {step}] ' + ' '.join(f'{k}={v_d:.4f}' for k, v_d in val_extra.items()), flush=True)

        if step % cfg['log_every'] == 0 or step == cfg['steps'] or val_extra is not None:
            avg = {k: round(v_s/n_acc, 5) for k, v_s in sums.items()}
            run_log.write(step, avg, sched.get_last_lr()[0], extra=val_extra)
            print(f'step {step}/{cfg["steps"]} ({(time.time()-t0):.1f}s) '
                  f'world={avg["world"]:.4f} pred={avg["pred"]:.4f} ro={avg["rollout"]:.4f} '
                  f'pass={avg.get("passive", 0.):.4f} br={avg["branch"]:.4f}', flush=True)
            sums, n_acc = {}, 0

        if cfg['checkpoint_every'] and step % cfg['checkpoint_every'] == 0:
            tmp = ckpt.with_suffix('.tmp')
            torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                            step=step, config=mcfg.to_dict()), tmp)
            tmp.rename(ckpt)

        if cfg['snapshot_every'] and step % cfg['snapshot_every'] == 0:
            snapshot(out, step, mcfg.to_dict(), model)

    run_log.close()
    torch.save(dict(model=model.state_dict(), config=mcfg.to_dict(), step=step), out/'world.pt')
    return out/'world.pt'


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)
    t = sub.add_parser('train')
    t.add_argument('--cache-dir', required=True, type=Path)
    t.add_argument('--out', required=True, type=Path)
    t.add_argument('--seed', type=int, default=0)
    t.add_argument('--steps', type=int, default=DEFAULTS['steps'])
    t.add_argument('--batch', type=int, default=DEFAULTS['batch'])
    t.add_argument('--branch-batch', type=int, default=DEFAULTS['branch_batch'])
    t.add_argument('--branch-weight', type=float, default=DEFAULTS['branch_weight'])
    t.add_argument('--no-vectors', action='store_true')
    t.add_argument('--interaction-geom-only', action='store_true')
    t.add_argument('--range-noise-frac', type=float, default=0.)
    t.add_argument('--passive-weight', type=float, default=DEFAULTS['model']['passive_weight'])
    t.add_argument('--lr', type=float, default=DEFAULTS['lr'])
    a = p.parse_args()

    cfg = json.loads(json.dumps(DEFAULTS))
    cfg['seed'] = a.seed
    cfg['steps'] = a.steps
    cfg['batch'] = a.batch
    cfg['branch_batch'] = a.branch_batch
    cfg['branch_weight'] = a.branch_weight
    cfg['lr'] = a.lr
    cfg['range_noise_frac'] = float(a.range_noise_frac)
    cfg['model']['use_vectors'] = not a.no_vectors
    cfg['model']['interaction_geom_only'] = bool(a.interaction_geom_only)
    cfg['model']['passive_weight'] = a.passive_weight
    train(a.cache_dir, a.out, cfg)


if __name__ == '__main__':
    main()

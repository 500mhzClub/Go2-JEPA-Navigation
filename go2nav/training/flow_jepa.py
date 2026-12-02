"""Training, branch-token caching, and frozen-latent evaluation for `FlowJEPA`.

Commands:
  train:         Train any rung of the FlowJEPA ablation ladder on cached DINOv2 patch tokens
                 (and optionally paired counterfactual branch DINOv2 patch tokens).
  cache_branches: Render & encode paired 4-way counterfactual branch DINOv2 patch tokens
                 (pure visual targets, ZERO `(x, y)` coordinates used in training!).
  eval:          Run Paper 1's exact `patch_view_shift.score` (episode motion, quiet view-shift,
                 counterfactual branch response R^2) PLUS self-supervised ego-surprise AUROC
                 for detecting small moving obstacles!
"""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from go2nav.data import reactive_balls as data
from go2nav.models.flow_jepa import FlowJEPA, FlowJEPAConfig, cf_branch_losses, episode_losses
from go2nav.models.patch_world import pool
from go2nav.training.balls import schedule
from go2nav.training.run_log import RunLog, fixed_windows


def load_flow_jepa(path, device):
    st = torch.load(path, map_location='cpu', weights_only=False)
    cfg = FlowJEPAConfig(**st['config'])
    model = FlowJEPA(cfg).to(device).eval()
    model.load_state_dict(st['model'])
    return model, cfg


@torch.no_grad()
def cache_branches(features_dir, stats_cache, split, out, grid=8, steps=8, limit=None):
    """Render & encode paired 4-way counterfactual branches into standardised DINOv2 patch grids.

    Stores pure visual patch tokens `(E, M, 4, steps, grid*grid, 384)` (float16) and actions —
    zero `(x, y)` supervision is stored or read by the JEPA trainer.
    """
    from go2nav.data.first_person_features import IMAGE, encode, load_encoder
    from go2nav.sim import first_person as fp

    device = torch.device('cuda')
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.cuda.set_per_process_memory_fraction(0.45)

    st = np.load(stats_cache)
    mean = st['mean'].astype(np.float32)
    spread = st['spread'].astype(np.float32)

    root = Path(features_dir)
    index = json.loads((root / 'index.json').read_text())
    units = index['units'][f'lewm_{split}'][:limit]
    episodes = np.array([int(u[2:]) for u in units], dtype=np.int64)
    policy = index.get('policy', 'interactive')
    _, lab, br = data.load(index['corpus'], policy, split, 't2', mmap=True)
    t0 = br['t0'][episodes].astype(np.int64)
    n_e, n_m = t0.shape
    tapes = br['commands'].shape[2]
    n_tok = grid * grid

    encoder = load_encoder(device)
    out_br = np.empty((n_e, n_m, tapes, steps, n_tok, 384), dtype=np.float16)
    t_start = time.time()

    for i, ep in enumerate(episodes):
        ag = np.asarray(br['agent'][ep][:, :, :steps]).reshape(-1, 2)
        hd = np.asarray(br['heading'][ep][:, :, 1:1 + steps]).reshape(-1)
        ob = np.asarray(br['obstacle'][ep][:, :, :steps]).reshape(-1, br['obstacle'].shape[-2], 2)
        n_fr = len(ag)
        act = np.repeat(np.asarray(lab['active'][ep])[None], n_fr, axis=0)
        bars = np.repeat(np.asarray(lab['bars'][ep])[None], n_fr, axis=0)
        specks = np.repeat(np.asarray(lab['specks'][ep])[None], n_fr, axis=0)
        toks = np.concatenate([
            encode(encoder, fp.render(ag[j:j + 96], hd[j:j + 96], ob[j:j + 96],
                                      act[j:j + 96], bars[j:j + 96], specks[j:j + 96],
                                      device, image=IMAGE, supersample=(2, 2)), device)
            for j in range(0, n_fr, 96)
        ], axis=0)                                                      # (M*A*steps, 256, 384)
        p_toks = pool(toks.astype(np.float32), grid) if grid != 16 else toks.astype(np.float32)
        p_toks = ((p_toks - mean) / spread).astype(np.float16)
        out_br[i] = p_toks.reshape(n_m, tapes, steps, n_tok, 384)
        if (i + 1) % 100 == 0 or (i + 1) == n_e:
            print(f'cached {i + 1}/{n_e} episodes ({time.time() - t_start:.1f}s)', flush=True)

    out_path = Path(out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_path,
        branch_features=out_br,
        branch_actions=np.asarray(br['commands'][episodes][:, :, :, :steps], dtype=np.float32),
        t0=t0,
        episodes=episodes,
        grid=np.int64(grid),
        steps=np.int64(steps),
    )
    print(f'saved {out_path} shape={out_br.shape}', flush=True)


@torch.no_grad()
def eval_ego_surprise_auroc(world: FlowJEPA, val_cache: str, slots_cache: str, device: torch.device) -> dict:
    """Measure self-supervised ego-surprise AUROC for detecting small moving obstacles (labels for eval only!)."""
    c = np.load(val_cache)
    feats, acts = c['features'], c['actions']
    side = int(c['grid'])
    sc = np.load(slots_cache)
    cover = np.load(Path(str(sc['features'])) / 'lewm_val_cover.npy', mmap_mode='r')

    scores_all, labels_all = [], []
    # Sample every 5th frame across all 200 val episodes
    for i in range(len(feats)):
        ts = np.arange(4, feats.shape[1] - 1, 5)
        zp = torch.from_numpy(feats[i, ts].astype(np.float32)).to(device)
        zn = torch.from_numpy(feats[i, ts + 1].astype(np.float32)).to(device)
        ap = torch.from_numpy(acts[i, ts].astype(np.float32)).to(device)
        s_map = world.ego_surprise_map(zp, ap, zn).cpu().numpy()        # (T_s, N)
        # Ground-truth obstacle patch coverage at frame t+1 (pooled to side x side)
        cov = np.asarray(cover[i, ts + 1], dtype=np.float32).sum(axis=1)  # (T_s, 16, 16)
        cov_flat = cov.reshape(len(ts), 256, 1)
        if side != 16:
            cov_p = pool(cov_flat, side)[..., 0]
        else:
            cov_p = cov_flat[..., 0]
        scores_all.append(s_map.ravel())
        labels_all.append((cov_p.ravel() > 0.05).astype(np.int32))

    y_score = np.concatenate(scores_all)
    y_true = np.concatenate(labels_all)
    # Exact Mann-Whitney U ROC AUC via rank statistics
    order = np.argsort(y_score)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(y_score) + 1, dtype=np.float64)
    pos = y_true == 1
    n_pos = int(pos.sum())
    n_neg = int((~pos).sum())
    auroc = float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2.0) / max(n_pos * n_neg, 1))
    pos_mean = float(y_score[pos].mean())
    neg_mean = float(y_score[~pos].mean())
    return dict(
        ego_surprise_auroc=round(auroc, 4),
        obstacle_patch_frac=round(n_pos / len(y_true), 4),
        surprise_ratio_pos_over_neg=round(pos_mean / max(neg_mean, 1e-6), 2),
    )


@torch.no_grad()
def evaluate_flow_jepa(world_path, val_cache, slots_cache, branches_cache, device='cuda', out_json=None):
    """Run Paper 1's exact `patch_view_shift` benchmark + self-supervised ego-surprise AUROC."""
    from go2nav.eval import patch_view_shift as pvs
    dev = torch.device(device)
    if dev.type == 'cuda':
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
    world, _ = load_flow_jepa(world_path, dev)

    # Temporarily plug our loader into patch_view_shift.score (zero changes to Paper 1's scoring logic!)
    orig_load = pvs.load
    pvs.load = lambda p, d: load_flow_jepa(p, d)[0]
    try:
        res = pvs.score(val_cache, slots_cache, branches_cache, world_path, device=device)
    finally:
        pvs.load = orig_load

    res['ego_surprise'] = eval_ego_surprise_auroc(world, val_cache, slots_cache, dev)
    if out_json:
        Path(out_json).write_text(json.dumps(res, indent=1) + '\n')
    return res


def train(cache_path, out, val_cache=None, branch_cache=None, steps=8000, batch=16, branch_batch=8,
          lr=3e-4, warmup=800, clip=1.0, rollout=8, seed=0, mem_frac=0.45, cfg_overrides=None):
    device = torch.device('cuda')
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.cuda.set_per_process_memory_fraction(mem_frac)
    torch.manual_seed(2026120200 + seed)
    np.random.seed(2026120200 + seed)

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    c = np.load(cache_path)
    z = torch.from_numpy(c['features']).to(device)                    # (E, T, N, D) float16
    a = torch.from_numpy(c['actions']).to(device)                     # (E, T-1, A) float32
    episodes, length, tokens, dim = z.shape
    side = int(c['grid'])
    base_cfg = dict(feature_dim=dim, grid=side, action_dim=a.shape[-1])
    if cfg_overrides:
        base_cfg.update(cfg_overrides)
    config = FlowJEPAConfig(**base_cfg)
    world = FlowJEPA(config).to(device)

    # Optional paired counterfactual branch patch tokens (kept in CPU RAM / pinned if large, indexed per step)
    br_data = None
    if branch_cache is not None and config.cf_loss_weight > 0.0:
        bc = np.load(branch_cache)
        ep_to_row = {int(ep): idx for idx, ep in enumerate(c['episodes'])}
        br_rows = np.array([ep_to_row[int(ep)] for ep in bc['episodes']], dtype=np.int64)
        br_data = dict(
            feats=bc['branch_features'],                              # (E_b, M, 4, S, N, D) float16 on CPU
            acts=bc['branch_actions'],                                # (E_b, M, 4, S, A) float32 on CPU
            t0=bc['t0'],                                              # (E_b, M)
            ep_rows=br_rows,
            n_e=len(br_rows),
            n_m=bc['t0'].shape[1],
            tapes=bc['branch_actions'].shape[2],
            steps=int(bc['steps']),
        )
        print(f'loaded branch cache: {br_data["n_e"]} eps x {br_data["n_m"]} moments x {br_data["tapes"]} tapes x {br_data["steps"]} steps', flush=True)

    optimiser = torch.optim.AdamW(world.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimiser, schedule(warmup, steps))
    window = config.history + rollout
    g = torch.Generator(device=device).manual_seed(seed)
    np_rng = np.random.default_rng(seed)
    (out / 'config.json').write_text(json.dumps(dict(
        cache=str(cache_path), branch_cache=str(branch_cache) if branch_cache else None,
        steps=steps, batch=batch, branch_batch=branch_batch, lr=lr, warmup=warmup,
        rollout=rollout, seed=seed, model=config.to_dict(),
    ), indent=1) + '\n')

    validation = None
    if val_cache is not None:
        cv = np.load(val_cache)
        vz = torch.from_numpy(cv['features']).to(device)
        va = torch.from_numpy(cv['actions']).to(device)
        ve, vt = (x.to(device) for x in fixed_windows(vz.shape[0], vz.shape[1], window, 256))
        validation = (vz, va, ve, vt)

    @torch.no_grad()
    def validate():
        world.eval()
        vz, va, ve, vt = validation
        sums, count = {}, 0
        for j in range(0, len(ve), batch):
            ej, tj = ve[j:j + batch], vt[j:j + batch]
            with torch.autocast('cuda', dtype=torch.bfloat16):
                res = episode_losses(world, vz[ej[:, None], tj].float(), va[ej[:, None], tj[:, :-1]], rollout)
            for k, x in res.items():
                sums[k] = sums.get(k, 0.0) + float(x) * len(ej)
            count += len(ej)
        world.train()
        return {f'val_{k}': round(x / count, 5) for k, x in sums.items()}

    n_params = sum(p.numel() for p in world.parameters())
    print(f'FlowJEPA params={n_params / 1e6:.2f}M steps={steps} cfg={config.to_dict()}', flush=True)
    t_start = time.time()
    with RunLog(out / 'metrics.jsonl', episodes * (length - window + 1), batch, 1) as log:
        for step in range(1, steps + 1):
            e = torch.randint(0, episodes, (batch,), generator=g, device=device)
            s = torch.randint(0, length - window + 1, (batch,), generator=g, device=device)
            t = s[:, None] + torch.arange(window, device=device)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                terms = episode_losses(world, z[e[:, None], t].float(), a[e[:, None], t[:, :-1]], rollout)
                loss = terms['world']
                if br_data is not None:
                    bi = np_rng.integers(0, br_data['n_e'], size=branch_batch)
                    bm = np_rng.integers(0, br_data['n_m'], size=branch_batch)
                    # Sample 2 distinct tapes per moment
                    t_a = np_rng.integers(0, br_data['tapes'], size=branch_batch)
                    t_b = (t_a + np_rng.integers(1, br_data['tapes'], size=branch_batch)) % br_data['tapes']
                    er = torch.from_numpy(br_data['ep_rows'][bi]).to(device)
                    t0_b = br_data['t0'][bi, bm]
                    h_idx = np.clip(t0_b[:, None] - config.history + 1 + np.arange(config.history), 0, length - 1)
                    ha_idx = np.clip(t0_b[:, None] - config.history + 1 + np.arange(config.history - 1), 0, length - 2)
                    h_idx_t = torch.from_numpy(h_idx).to(device)
                    ha_idx_t = torch.from_numpy(ha_idx).to(device)
                    hz = z[er[:, None], h_idx_t].float()
                    ha = a[er[:, None], ha_idx_t]
                    bz_np = np.stack([br_data['feats'][bi, bm, t_a], br_data['feats'][bi, bm, t_b]], axis=1)
                    ba_np = np.stack([br_data['acts'][bi, bm, t_a], br_data['acts'][bi, bm, t_b]], axis=1)
                    bz = torch.from_numpy(bz_np).to(device=device, dtype=torch.float32)
                    ba = torch.from_numpy(ba_np).to(device=device, dtype=torch.float32)
                    b_terms = cf_branch_losses(world, hz, ha, bz, ba, min(rollout, br_data['steps']))
                    loss = loss + b_terms['branch_total']
                    terms.update(b_terms)
                    terms['total'] = loss

            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(world.parameters(), clip)
            optimiser.step()
            scheduler.step()

            extra = validate() if validation is not None and (step % 500 == 0 or step == steps) else None
            if step % 250 == 0 or step == steps or extra:
                log.write(step, terms, scheduler.get_last_lr()[0], extra)
            if step % 1000 == 0 or step == steps:
                msg = f'step {step:5d}/{steps} ({time.time() - t_start:.0f}s) ' + ' '.join(
                    f'{k}={float(v):.4f}' for k, v in terms.items())
                if extra:
                    msg += ' | ' + ' '.join(f'{k}={v:.4f}' for k, v in extra.items())
                print(msg, flush=True)

    torch.save(dict(config=config.to_dict(), model=world.state_dict(), step=steps), out / 'world.pt')
    print(f'saved {out / "world.pt"}', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='cmd', required=True)

    cb = sub.add_parser('cache_branches')
    cb.add_argument('--features', required=True)
    cb.add_argument('--stats', required=True)
    cb.add_argument('--split', required=True, choices=('train', 'val'))
    cb.add_argument('--out', required=True)
    cb.add_argument('--grid', type=int, default=8)
    cb.add_argument('--steps', type=int, default=8)
    cb.add_argument('--limit', type=int, default=None)

    tr = sub.add_parser('train')
    tr.add_argument('--cache', required=True)
    tr.add_argument('--val-cache', default=None)
    tr.add_argument('--branch-cache', default=None)
    tr.add_argument('--out', required=True)
    tr.add_argument('--steps', type=int, default=8000)
    tr.add_argument('--batch', type=int, default=16)
    tr.add_argument('--branch-batch', type=int, default=8)
    tr.add_argument('--lr', type=float, default=3e-4)
    tr.add_argument('--warmup', type=int, default=800)
    tr.add_argument('--rollout', type=int, default=8)
    tr.add_argument('--seed', type=int, default=0)
    tr.add_argument('--set', action='append', default=[])

    ev = sub.add_parser('eval')
    ev.add_argument('--world', required=True)
    ev.add_argument('--val-cache', required=True)
    ev.add_argument('--slots-cache', required=True)
    ev.add_argument('--branches-cache', required=True)
    ev.add_argument('--out', default=None)

    a = p.parse_args()
    if a.cmd == 'cache_branches':
        cache_branches(a.features, a.stats, a.split, a.out, grid=a.grid, steps=a.steps, limit=a.limit)
    elif a.cmd == 'train':
        ov = {}
        for kv in a.set:
            k, v = kv.split('=', 1)
            try:
                ov[k] = json.loads(v)
            except json.JSONDecodeError:
                ov[k] = v
        train(a.cache, a.out, val_cache=a.val_cache, branch_cache=a.branch_cache,
              steps=a.steps, batch=a.batch, branch_batch=a.branch_batch, lr=a.lr,
              warmup=a.warmup, rollout=a.rollout, seed=a.seed, cfg_overrides=ov)
    elif a.cmd == 'eval':
        res = evaluate_flow_jepa(a.world, a.val_cache, a.slots_cache, a.branches_cache, out_json=a.out)
        print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()

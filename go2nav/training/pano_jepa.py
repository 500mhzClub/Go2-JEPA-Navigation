"""Training & Dual Frozen-Latent Evaluation CLI for `PanoJEPA` (SO(2)-Equivariant Panoramic JEPA)."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from go2nav.models.pano_jepa import PanoJEPA, PanoJEPAConfig, cf_branch_losses, episode_losses
from go2nav.training.balls import schedule
from go2nav.training.run_log import RunLog, fixed_windows
from go2nav.training.spatial_jepa import eval_frozen_probe, eval_latent_view_shift


def load_pano_jepa(path, device):
    st = torch.load(path, map_location='cpu', weights_only=False)
    cfg = PanoJEPAConfig(**st['config'])
    model = PanoJEPA(cfg).to(device).eval()
    model.load_state_dict(st['model'])
    return model, cfg


def train(cache_path, out, val_cache=None, branch_cache=None, steps=6000, batch=16, branch_batch=4,
          lr=3e-4, warmup=600, clip=1.0, rollout=8, seed=0, mem_frac=0.45, cfg_overrides=None):
    device = torch.device('cuda')
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.cuda.set_per_process_memory_fraction(mem_frac)
    torch.manual_seed(2026120220 + seed)
    np.random.seed(2026120220 + seed)

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    c = np.load(cache_path)
    x_cpu = c['features']
    a_cpu = c['actions'].astype(np.float32)
    episodes, length, tokens, dim = x_cpu.shape
    side = int(c['grid'])
    base_cfg = dict(feature_dim=dim, cam_h=side, cam_w=side, action_dim=a_cpu.shape[-1])
    if cfg_overrides:
        base_cfg.update(cfg_overrides)
    config = PanoJEPAConfig(**base_cfg)
    world = PanoJEPA(config).to(device)
    world.set_action_stats(a_cpu[..., :2].reshape(-1, 2).std(axis=0))

    br_data = None
    if branch_cache is not None and config.branch_weight > 0.0:
        bc = np.load(branch_cache)
        ep_to_row = {int(ep): idx for idx, ep in enumerate(c['episodes'])}
        br_rows = np.array([ep_to_row[int(ep)] for ep in bc['episodes']], dtype=np.int64)
        br_data = dict(
            feats=bc['branch_features'],
            acts=bc['branch_actions'],
            t0=bc['t0'],
            ep_rows=br_rows,
            n_e=len(br_rows),
            n_m=bc['t0'].shape[1],
            tapes=bc['branch_actions'].shape[2],
            steps=int(bc['steps']),
        )
        print(f'loaded branch cache: {br_data["n_e"]} eps x {br_data["n_m"]} moments x {br_data["tapes"]} tapes', flush=True)

    optimiser = torch.optim.AdamW([p for p in world.parameters() if p.requires_grad], lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimiser, schedule(warmup, steps))
    window = config.history + rollout
    np_rng = np.random.default_rng(seed)
    (out / 'config.json').write_text(json.dumps(dict(
        cache=str(cache_path), branch_cache=str(branch_cache) if branch_cache else None,
        steps=steps, batch=batch, branch_batch=branch_batch, lr=lr, warmup=warmup,
        rollout=rollout, seed=seed, model=config.to_dict(),
    ), indent=1) + '\n')

    validation = None
    if val_cache is not None:
        cv = np.load(val_cache)
        vx_cpu = cv['features']
        va_cpu = cv['actions'].astype(np.float32)
        ve, vt = fixed_windows(vx_cpu.shape[0], vx_cpu.shape[1], window, 256)
        validation = (vx_cpu, va_cpu, ve.numpy(), vt.numpy())

    @torch.no_grad()
    def validate():
        world.eval()
        vx_c, va_c, ve_n, vt_n = validation
        sums, count = {}, 0
        for j in range(0, len(ve_n), batch):
            ej, tj = ve_n[j:j + batch], vt_n[j:j + batch]
            xb = torch.from_numpy(vx_c[ej[:, None], tj].astype(np.float32)).to(device)
            ab = torch.from_numpy(va_c[ej[:, None], tj[:, :-1]]).to(device)
            res = episode_losses(world, xb, ab, rollout)
            for k, v_t in res.items():
                sums[k] = sums.get(k, 0.0) + float(v_t.detach()) * len(ej)
            count += len(ej)
        world.train()
        return {f'val_{k}': round(v / count, 5) for k, v in sums.items()}

    n_params = sum(p.numel() for p in world.parameters() if p.requires_grad)
    print(f'PanoJEPA params={n_params / 1e6:.2f}M steps={steps} pano={config.cam_h}x{config.pano_w} '
          f'z_dim={config.z_dim} enc={config.use_learned_encoder} ema={config.use_ema} '
          f'sig={config.sigreg_weight} norm={config.on_manifold_norm} cf={config.cf_loss_weight}', flush=True)
    t_start = time.time()
    with RunLog(out / 'metrics.jsonl', episodes * (length - window + 1), batch, 1) as log:
        for step in range(1, steps + 1):
            e = np_rng.integers(0, episodes, size=batch)
            s = np_rng.integers(0, length - window + 1, size=batch)
            t = s[:, None] + np.arange(window)[None]
            xb = torch.from_numpy(x_cpu[e[:, None], t].astype(np.float32)).to(device)
            ab = torch.from_numpy(a_cpu[e[:, None], t[:, :-1]]).to(device)

            optimiser.zero_grad(set_to_none=True)
            terms = episode_losses(world, xb, ab, rollout)
            loss_ep = terms['world']
            loss_ep.backward()
            tot_val = float(loss_ep.detach())

            if br_data is not None:
                bi = np_rng.integers(0, br_data['n_e'], size=branch_batch)
                bm = np_rng.integers(0, br_data['n_m'], size=branch_batch)
                t_a = np_rng.integers(0, br_data['tapes'], size=branch_batch)
                t_b = (t_a + np_rng.integers(1, br_data['tapes'], size=branch_batch)) % br_data['tapes']
                er = br_data['ep_rows'][bi]
                t0_b = br_data['t0'][bi, bm]
                h_idx = np.clip(t0_b[:, None] - config.history + 1 + np.arange(config.history), 0, length - 1)
                ha_idx = np.clip(t0_b[:, None] - config.history + 1 + np.arange(config.history - 1), 0, length - 2)
                hx = torch.from_numpy(x_cpu[er[:, None], h_idx].astype(np.float32)).to(device)
                ha = torch.from_numpy(a_cpu[er[:, None], ha_idx]).to(device)
                bx = torch.from_numpy(np.stack([br_data['feats'][bi, bm, t_a], br_data['feats'][bi, bm, t_b]], axis=1).astype(np.float32)).to(device)
                ba = torch.from_numpy(np.stack([br_data['acts'][bi, bm, t_a], br_data['acts'][bi, bm, t_b]], axis=1).astype(np.float32)).to(device)
                bt = cf_branch_losses(world, hx, ha, bx, ba, min(rollout, br_data['steps']))
                loss_br = bt['branch_total']
                loss_br.backward()
                tot_val += float(loss_br.detach())
                terms.update(bt)
                terms['total'] = torch.tensor(tot_val, device=device)

            torch.nn.utils.clip_grad_norm_(world.parameters(), clip)
            optimiser.step()
            world.update_ema()
            scheduler.step()

            extra = validate() if validation is not None and (step % 500 == 0 or step == steps) else None
            if step % 250 == 0 or step == steps or extra:
                log.write(step, terms, scheduler.get_last_lr()[0], extra)
            if step % 500 == 0 or step == steps:
                msg = f'step {step:5d}/{steps} ({time.time() - t_start:.0f}s) ' + ' '.join(
                    f'{k}={float(v.detach()):.4f}' for k, v in terms.items())
                if extra:
                    msg += ' | ' + ' '.join(f'{k}={v:.4f}' for k, v in extra.items())
                print(msg, flush=True)

    torch.save(dict(config=config.to_dict(), model=world.state_dict(), step=steps), out / 'world.pt')
    print(f'saved {out / "world.pt"}', flush=True)


def evaluate(world_path, train_cache, val_cache, slots_cache, branches_cache, out_json=None):
    dev = torch.device('cuda')
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    world, cfg = load_pano_jepa(world_path, dev)
    # Expose `.tokens` and `.global_pool` attributes expected by `eval_latent_view_shift`
    cfg.tokens = cfg.cam_h * cfg.cam_w
    cfg.global_pool = False
    res = eval_latent_view_shift(world, val_cache, slots_cache, branches_cache, dev)
    res['frozen_probe'] = eval_frozen_probe(world, train_cache, val_cache, dev)
    if out_json:
        Path(out_json).write_text(json.dumps(res, indent=1) + '\n')
    return res


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='cmd', required=True)

    tr = sub.add_parser('train')
    tr.add_argument('--cache', required=True)
    tr.add_argument('--val-cache', default=None)
    tr.add_argument('--branch-cache', default=None)
    tr.add_argument('--out', required=True)
    tr.add_argument('--steps', type=int, default=6000)
    tr.add_argument('--batch', type=int, default=16)
    tr.add_argument('--branch-batch', type=int, default=4)
    tr.add_argument('--lr', type=float, default=3e-4)
    tr.add_argument('--warmup', type=int, default=600)
    tr.add_argument('--rollout', type=int, default=8)
    tr.add_argument('--seed', type=int, default=0)
    tr.add_argument('--set', action='append', default=[])

    ev = sub.add_parser('eval')
    ev.add_argument('--world', required=True)
    ev.add_argument('--train-cache', required=True)
    ev.add_argument('--val-cache', required=True)
    ev.add_argument('--slots-cache', required=True)
    ev.add_argument('--branches-cache', required=True)
    ev.add_argument('--out', default=None)

    a = p.parse_args()
    if a.cmd == 'train':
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
        res = evaluate(a.world, a.train_cache, a.val_cache, a.slots_cache, a.branches_cache, out_json=a.out)
        print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()

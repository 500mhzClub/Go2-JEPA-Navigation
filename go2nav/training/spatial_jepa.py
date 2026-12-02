"""Trainer & Dual Unfakeable Frozen-Latent Evaluation Suite for `SpatialJEPA` / `GlobalJEPA`.

Evaluates every trained JEPA (trained with ZERO `(x, y)` supervision) via TWO strict protocols:
1. **Protocol 1 (`latent_view_shift`)**: Zero-shot cosine-similarity feature matching directly in
   the learned JEPA latent space (`locate(desc, z_pred)` — zero trained decoder!), measuring:
   - Latent matching floor (`1/4/8` steps) + effective rank (verifies zero collapse & small-object
     preservation in the learned JEPA encoder `E_theta`)
   - Episode motion error (`1/4/8`), `first_step_hard`, `quiet_median (1/4/8)`
   - Counterfactual branch `response R^2 (1/4/8)` (exact same test pairs as Paper 1 `P100a`!)
2. **Protocol 2 (`frozen_probe`)**: Fits a lightweight probe strictly on **frozen real encoded
   training latents** `z_t = E_theta(x_t)` (NEVER trained on rolled-out latents, NEVER backpropped
   into `E_theta` or `P_psi`!) and applies it zero-shot to:
   - Held-out real frames: small-object visibility AUROC + nearest-obstacle 2-D view position error
   - Held-out multi-step rolled-out latents `z_hat_{t+1}, z_hat_{t+4}, z_hat_{t+8}`
   - Held-out counterfactual branch rollouts (`quiet_median` & `response R^2`)
   Works identically for BOTH Global-Latent `LeWM` (`global_pool=True`) AND Spatial JEPA!
"""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from go2nav.data import reactive_balls as data
from go2nav.eval.first_person_forecast import bound_slots
from go2nav.eval.first_person_response import AHEAD, QUIET, REACTS, explained
from go2nav.eval.patch_view_shift import THETA, descriptor, locate, moments, pooled_cover
from go2nav.models.spatial_jepa import SpatialJEPA, SpatialJEPAConfig, cf_branch_losses, episode_losses
from go2nav.training.balls import schedule
from go2nav.training.run_log import RunLog, fixed_windows


def load_spatial_jepa(path, device):
    st = torch.load(path, map_location='cpu', weights_only=False)
    cfg = SpatialJEPAConfig(**st['config'])
    model = SpatialJEPA(cfg).to(device).eval()
    model.load_state_dict(st['model'])
    return model, cfg


@torch.no_grad()
def eval_latent_view_shift(world: SpatialJEPA, val_cache: str, slots_cache: str, branches_cache: str,
                           device: torch.device, theta: float = THETA) -> dict:
    """Protocol 1: Zero-shot cosine matching directly inside the learned JEPA latent space."""
    c = np.load(val_cache)
    feats, acts = c['features'], c['actions']
    side = int(c['grid'])
    n = world.config.history

    # Encode ALL val frames once with frozen E_theta (target=False)
    z_val_parts = []
    for i in range(0, len(feats), 8):
        xb = torch.from_numpy(feats[i:i + 8].astype(np.float32)).to(device)
        z_val_parts.append(world.encode(xb, target=False).cpu())
    z_val = torch.cat(z_val_parts, dim=0)                          # (E, T, N, D_z)

    # Effective rank of the learned JEPA latent space (Roy & Vetterli 2007)
    z_sample = z_val[:, ::5].reshape(-1, z_val.shape[-1]).float()
    z_sample = z_sample - z_sample.mean(dim=0, keepdim=True)
    cov = (z_sample.T @ z_sample) / max(len(z_sample) - 1, 1)
    eig = torch.linalg.eigvalsh(cov).clamp(min=0.0)
    p = eig / eig.sum().clamp(min=1e-12)
    eff_rank = float(torch.exp(-(p * (p.clamp(min=1e-12)).log()).sum()).item())
    mean_norm_sq = float((z_val[:, ::10].float().square().mean()).item())

    out = dict(
        z_dim=int(world.config.z_dim),
        tokens=int(world.config.tokens),
        eff_rank=round(eff_rank, 2),
        mean_z_sq=round(mean_norm_sq, 4),
    )
    if world.config.global_pool:
        return out

    rows, lab, cover = moments(slots_cache, 'lewm_val', 'val')
    obst, vis = np.asarray(lab['obstacle']), np.asarray(lab['visible'])

    # 1. Episodes rollout
    keys = sorted({(i, t) for i, _, t, _ in rows})
    where = {k: j for j, k in enumerate(keys)}
    hist_z = torch.stack([z_val[i, t - n + 1:t + 1] for i, t in keys])
    act = torch.from_numpy(np.stack([acts[i, t - n + 1:t + max(AHEAD)] for i, t in keys]))
    kept = [k - 1 for k in AHEAD]
    pred = {}
    for name, a_in in (('model', act), ('model, commands zeroed', torch.zeros_like(act))):
        parts = []
        for j in range(0, len(keys), 128):
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=device.type == 'cuda'):
                ro = world.rollout_latent(hist_z[j:j + 128].to(device), a_in[j:j + 128].to(device), max(AHEAD))
            parts.append(ro[:, kept].float().cpu())
        pred[name] = torch.cat(parts, dim=0)

    now_z = torch.stack([z_val[i, t] for i, _, t, _ in rows])
    w0 = torch.from_numpy(np.stack([pooled_cover(cover[i, t, o], side) for i, _, t, o in rows]))
    desc = descriptor(now_z, w0)
    here = locate(desc, now_z, theta).numpy()
    ways = {}
    for k in AHEAD:
        keep = np.array([vis[e, t + k, o] > 0.5 for _, e, t, o in rows])
        sel = rows[keep]
        truth = np.stack([obst[e, t + k, o] - obst[e, t, o] for _, e, t, o in sel])
        jj = [where[(i, t)] for i, _, t, _ in sel]
        d_sub = desc[torch.from_numpy(keep)]
        got = {name: locate(d_sub, p_arr[jj, AHEAD.index(k)], theta).numpy() - here[keep]
               for name, p_arr in pred.items()}
        got['matching floor'] = locate(d_sub, torch.stack([z_val[i, t + k] for i, _, t, _ in sel]),
                                       theta).numpy() - here[keep]
        got['hold'] = np.zeros_like(truth)
        for name, move in got.items():
            ways.setdefault(name, {})[k] = round(float(np.median(np.linalg.norm(move - truth, axis=-1))), 4)
    out['episodes'] = dict(samples=int(len(rows)), motion=ways)

    # 2. Paired counterfactual tapes (exact same scoring as patch_view_shift.score)
    b = np.load(branches_cache)
    t0, ba, ha = b['t0'], b['branch_actions'], b['hist_actions']
    cen, bvis = b['label_centroid'], b['label_visible'].astype(np.float32)
    tapes = ba.shape[2]
    e_n, m_n = t0.shape
    hist_b = torch.stack([z_val[i, t0[i, m] - n + 1:t0[i, m] + 1] for i in range(e_n) for m in range(m_n)])
    hist_b = hist_b.repeat_interleave(tapes, 0)
    act_b = torch.from_numpy(np.concatenate(
        (np.repeat(ha[:, :, None, -(n - 1):], tapes, 2), ba[:, :, :, :max(AHEAD)]), 3
    ).reshape(e_n * m_n * tapes, n - 1 + max(AHEAD), -1).astype(np.float32))
    tp_parts = []
    for j in range(0, len(hist_b), 128):
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=device.type == 'cuda'):
            ro = world.rollout_latent(hist_b[j:j + 128].to(device), act_b[j:j + 128].to(device), max(AHEAD))
        tp_parts.append(ro[:, kept].float().cpu())
    tp = torch.cat(tp_parts, dim=0).reshape(e_n, m_n, tapes, len(AHEAD), *z_val.shape[-2:])

    assign99 = np.load(slots_cache)['assign']
    slots99 = int(assign99.max()) + 1
    first, pairs = [], []
    from go2nav.sim import first_person as fp
    for i, e in enumerate(b['episodes']):
        for m in range(m_n):
            t = int(t0[i, m])
            cov_m = np.asarray(cover[i, t]).reshape(1, cover.shape[2], -1)
            slot = bound_slots(assign99[i:i + 1, t].astype(int), cov_m, slots99)[0]
            for o in range(len(slot)):
                if not (lab['active'][e, o] and slot[o] >= 0 and vis[e, t, o] > 0.5 and lab['distance'][e, t, o] < 30):
                    continue
                g_now = z_val[i, t][None]
                d_o = descriptor(g_now, torch.from_numpy(pooled_cover(cover[i, t, o], side))[None])
                h_now = locate(d_o, g_now, theta)[0].numpy()
                loc = locate(d_o.expand(tapes * len(AHEAD), -1),
                             tp[i, m].reshape(tapes * len(AHEAD), *tp.shape[-2:]), theta).numpy()
                loc = loc.reshape(tapes, len(AHEAD), 2)
                for a_i in range(tapes):
                    if bvis[i, m, a_i, a_i, 0, o] > 0.5:
                        cmd = ba[i, m, a_i, 0]
                        hard = abs(cmd[2]) >= 0.9 * fp.TURN and np.linalg.norm(cmd[:2]) >= 2.5
                        first.append((np.linalg.norm((loc[a_i, 0] - h_now) - (cen[i, m, a_i, a_i, 0, o] - obst[e, t, o])), hard))
                for a_i in range(tapes):
                    for b_i in range(a_i + 1, tapes):
                        for ki, k in enumerate(AHEAD):
                            j_k = k - 1
                            if min(bvis[i, m, a_i, a_i, j_k, o], bvis[i, m, b_i, b_i, j_k, o], bvis[i, m, a_i, b_i, j_k, o]) <= 0.5:
                                continue
                            delta = cen[i, m, a_i, a_i, j_k, o] - cen[i, m, b_i, b_i, j_k, o]
                            react = cen[i, m, a_i, a_i, j_k, o] - cen[i, m, a_i, b_i, j_k, o]
                            est = loc[a_i, ki] - loc[b_i, ki]
                            pairs.append((i, k, np.linalg.norm(react), np.linalg.norm(delta), np.linalg.norm(est - delta)))

    first_arr, pairs_arr = np.array(first), np.array(pairs)
    t_out = dict(
        first_step=round(float(np.median(first_arr[:, 0])), 4),
        first_step_hard=round(float(np.median(first_arr[first_arr[:, 1] > 0, 0])), 4),
    )
    rng = np.random.default_rng(0)
    for k in AHEAD:
        at = pairs_arr[:, 1] == k
        reacts, quiet = at & (pairs_arr[:, 2] > REACTS), at & (pairs_arr[:, 2] < QUIET)
        t_out[str(k)] = dict(
            pairs=int(at.sum()),
            reacting=int(reacts.sum()),
            quiet_median=round(float(np.median(pairs_arr[quiet, 4])), 4),
            response=explained(pairs_arr[:, 4], pairs_arr[:, 2], pairs_arr[:, 0].astype(int), reacts, rng),
            contrast=explained(pairs_arr[:, 4], pairs_arr[:, 3], pairs_arr[:, 0].astype(int), at, rng),
        )
    out['tapes'] = t_out
    return out


def eval_frozen_probe(world: SpatialJEPA, train_cache: str, val_cache: str, device: torch.device) -> dict:
    """Protocol 2: Lightweight frozen-latent probe fitted STRICTLY on real encoded train latents.

    Measures (a) small-object presence AUROC, (b) nearest visible obstacle 2-D view-centroid error
    on REAL encoded val frames AND zero-shot on 1/4/8-step ROLLED-OUT predicted val latents!
    Works identically for Global-Latent LeWM (`global_pool=True`) and Spatial JEPA.
    """
    ct = np.load(train_cache)
    cv = np.load(val_cache)
    tr_feats = ct['features']
    tr_eps_ids = ct['episodes']
    va_feats = cv['features']
    va_acts = cv['actions']
    va_eps_ids = cv['episodes']
    _, lab_tr, _ = data.load(str(ct['data']), str(ct['policy']), 'train', 't2', mmap=True)
    _, lab_va, _ = data.load(str(cv['data']), str(cv['policy']), 'val', 't2', mmap=True)
    tr_vis_all = np.asarray(lab_tr['visible'])
    tr_act_all = np.asarray(lab_tr['active'])
    tr_dist_all = np.asarray(lab_tr['distance'])
    tr_obst_all = np.asarray(lab_tr['obstacle'])
    va_vis_all = np.asarray(lab_va['visible'])
    va_act_all = np.asarray(lab_va['active'])
    va_dist_all = np.asarray(lab_va['distance'])
    va_obst_all = np.asarray(lab_va['obstacle'])

    # Sample 400 train episodes (every 4th frame = ~9,600 frames) for fast linear/attention probe fitting
    tr_eps = np.arange(0, min(len(tr_feats), 400))
    ts_tr = np.arange(4, tr_feats.shape[1], 4)
    z_tr_list, y_vis_tr, y_xy_tr = [], [], []
    with torch.no_grad():
        for i in tr_eps:
            xb = torch.from_numpy(tr_feats[i, ts_tr].astype(np.float32)).to(device)
            z_tr_list.append(world.encode(xb[None], target=False)[0].cpu())   # (T_s, N, D_z)
            ep = int(tr_eps_ids[i])
            vis_i = tr_vis_all[ep, ts_tr]                                    # (T_s, 3)
            act_i = tr_act_all[ep][None]                                     # (1, 3)
            dist_i = tr_dist_all[ep, ts_tr]                                  # (T_s, 3)
            obst_i = tr_obst_all[ep, ts_tr]                                  # (T_s, 3, 2)
            valid_o = act_i & (vis_i > 0.5) & (dist_i < 30.0)
            d_masked = np.where(valid_o, dist_i, 1e9)
            near_o = d_masked.argmin(axis=1)
            has_o = valid_o.any(axis=1)
            xy_o = obst_i[np.arange(len(ts_tr)), near_o] / 64.0
            y_vis_tr.append(has_o.astype(np.float32))
            y_xy_tr.append(xy_o.astype(np.float32))

    Z_tr = torch.cat(z_tr_list, dim=0).to(device)                            # (M_tr, N, D_z)
    Y_vis_tr = torch.from_numpy(np.concatenate(y_vis_tr)).to(device)
    Y_xy_tr = torch.from_numpy(np.concatenate(y_xy_tr)).to(device)

    n_tok, d_z = Z_tr.shape[1], Z_tr.shape[2]
    # Lightweight frozen-latent readout: for spatial tokens, 1 attention-pooling query + linear;
    # for global token (N=1), simple 2-layer MLP (same param budget!).
    class Probe(nn.Module):
        def __init__(self):
            super().__init__()
            self.pos = nn.Parameter(torch.randn(1, n_tok, d_z) * 0.02) if n_tok > 1 else None
            self.attn_score = nn.Linear(d_z, 1) if n_tok > 1 else None
            self.head = nn.Sequential(nn.Linear(d_z * (2 if n_tok > 1 else 1), 128), nn.SiLU(), nn.Linear(128, 3))

        def forward(self, z):
            if n_tok > 1:
                zp = z + self.pos
                w = F.softmax(self.attn_score(zp), dim=1)                    # (B, N, 1)
                pooled = (w * zp).sum(dim=1)
                mean_p = z.mean(dim=1)
                feat = torch.cat((pooled, mean_p), dim=-1)
            else:
                feat = z[:, 0]
            return self.head(feat)

    torch.manual_seed(0)
    probe = Probe().to(device)
    opt = torch.optim.AdamW(probe.parameters(), lr=2e-3, weight_decay=1e-4)
    bs = 256
    for _ in range(15):
        perm = torch.randperm(len(Z_tr), device=device)
        for j in range(0, len(Z_tr), bs):
            idx = perm[j:j + bs]
            pred = probe(Z_tr[idx])
            l_vis = F.binary_cross_entropy_with_logits(pred[:, 0], Y_vis_tr[idx])
            pos_m = Y_vis_tr[idx] > 0.5
            l_xy = (pred[pos_m, 1:] - Y_xy_tr[idx][pos_m]).abs().mean() if pos_m.any() else pred.new_zeros(())
            loss = l_vis + 4.0 * l_xy
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    probe.eval()

    # Evaluate frozen probe on REAL encoded val frames AND zero-shot on 1/4/8-step rolled-out val latents
    n_h = world.config.history
    vis_scores, vis_labels, real_errs = [], [], []
    roll_errs = {k: [] for k in AHEAD}
    roll_auroc_s = {k: [] for k in AHEAD}
    roll_auroc_y = {k: [] for k in AHEAD}

    with torch.no_grad():
        for i in range(len(va_feats)):
            ep = int(va_eps_ids[i])
            z_ep = world.encode(torch.from_numpy(va_feats[i].astype(np.float32))[None].to(device), target=False)[0]
            acts_ep = torch.from_numpy(va_acts[i].astype(np.float32)).to(device)
            vis_e = va_vis_all[ep]
            act_e = va_act_all[ep][None]
            dist_e = va_dist_all[ep]
            obst_e = va_obst_all[ep]
            valid_e = act_e & (vis_e > 0.5) & (dist_e < 30.0)

            # Real encoded frames
            ts = np.arange(n_h, len(z_ep) - max(AHEAD), 4)
            p_real = probe(z_ep[ts]).cpu().numpy()
            has_r = valid_e[ts].any(axis=1)
            vis_scores.append(p_real[:, 0])
            vis_labels.append(has_r.astype(np.int32))
            if has_r.any():
                near_r = np.where(valid_e[ts], dist_e[ts], 1e9).argmin(axis=1)
                xy_true = obst_e[ts, near_r]
                err_r = np.linalg.norm(p_real[:, 1:] * 64.0 - xy_true, axis=-1)
                real_errs.append(err_r[has_r])

            # Rolled-out latents from ts -> ts + 1, 4, 8
            hz = torch.stack([z_ep[t - n_h + 1:t + 1] for t in ts])
            ha = torch.stack([acts_ep[t - n_h + 1:t + max(AHEAD)] for t in ts])
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=device.type == 'cuda'):
                ro = world.rollout_latent(hz, ha, max(AHEAD)).float()
            for k in AHEAD:
                pk = probe(ro[:, k - 1]).cpu().numpy()
                tk = ts + k
                has_k = valid_e[tk].any(axis=1)
                roll_auroc_s[k].append(pk[:, 0])
                roll_auroc_y[k].append(has_k.astype(np.int32))
                if has_k.any():
                    near_k = np.where(valid_e[tk], dist_e[tk], 1e9).argmin(axis=1)
                    xy_k = obst_e[tk, near_k]
                    roll_errs[k].append(np.linalg.norm(pk[:, 1:] * 64.0 - xy_k, axis=-1)[has_k])

    def _auc(sc, lb):
        sc, lb = np.concatenate(sc), np.concatenate(lb)
        order = np.argsort(sc)
        ranks = np.empty_like(order, dtype=np.float64)
        ranks[order] = np.arange(1, len(sc) + 1)
        pos = lb == 1
        n_p, n_n = int(pos.sum()), int((~pos).sum())
        return round(float((ranks[pos].sum() - n_p * (n_p + 1) / 2.0) / max(n_p * n_n, 1)), 4)

    return dict(
        real_vis_auroc=_auc(vis_scores, vis_labels),
        real_pos_med_px=round(float(np.median(np.concatenate(real_errs))), 3),
        roll_vis_auroc={str(k): _auc(roll_auroc_s[k], roll_auroc_y[k]) for k in AHEAD},
        roll_pos_med_px={str(k): round(float(np.median(np.concatenate(roll_errs[k]))), 3) for k in AHEAD},
    )


def train(cache_path, out, val_cache=None, branch_cache=None, steps=8000, batch=16, branch_batch=8,
          lr=3e-4, warmup=800, clip=1.0, rollout=8, seed=0, mem_frac=0.45, cfg_overrides=None):
    device = torch.device('cuda')
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.cuda.set_per_process_memory_fraction(mem_frac)
    torch.manual_seed(2026120210 + seed)
    np.random.seed(2026120210 + seed)

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    c = np.load(cache_path)
    x_cpu = c['features']                                          # (E, T, N, 384) float16 on CPU (saves ~4.6 GB VRAM)
    a_cpu = c['actions'].astype(np.float32)                        # (E, T-1, A) float32 on CPU
    episodes, length, tokens, dim = x_cpu.shape
    side = int(c['grid'])
    base_cfg = dict(feature_dim=dim, grid=side, action_dim=a_cpu.shape[-1])
    if cfg_overrides:
        base_cfg.update(cfg_overrides)
    config = SpatialJEPAConfig(**base_cfg)
    world = SpatialJEPA(config).to(device)
    # Exact per-axis action normalisation from training corpus
    a_flat = a_cpu.reshape(-1, a_cpu.shape[-1])
    world.set_action_stats(a_flat.mean(axis=0), a_flat.std(axis=0))

    br_data = None
    if branch_cache is not None and config.cf_loss_weight > 0.0:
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
            with torch.autocast('cuda', dtype=torch.bfloat16):
                res = episode_losses(world, xb, ab, rollout)
            for k, v_t in res.items():
                sums[k] = sums.get(k, 0.0) + float(v_t.detach()) * len(ej)
            count += len(ej)
        world.train()
        return {f'val_{k}': round(v / count, 5) for k, v in sums.items()}

    n_params = sum(p.numel() for p in world.parameters() if p.requires_grad)
    print(f'SpatialJEPA params={n_params / 1e6:.2f}M steps={steps} z_dim={config.z_dim} tokens={config.tokens} '
          f'enc={config.use_learned_encoder} ema={config.use_ema} sig={config.sigreg_weight} '
          f'rel={config.use_action_rel_bias} cf={config.cf_loss_weight}', flush=True)
    t_start = time.time()
    with RunLog(out / 'metrics.jsonl', episodes * (length - window + 1), batch, 1) as log:
        for step in range(1, steps + 1):
            e = np_rng.integers(0, episodes, size=batch)
            s = np_rng.integers(0, length - window + 1, size=batch)
            t = s[:, None] + np.arange(window)[None]
            xb = torch.from_numpy(x_cpu[e[:, None], t].astype(np.float32)).to(device)
            ab = torch.from_numpy(a_cpu[e[:, None], t[:, :-1]]).to(device)

            optimiser.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.bfloat16):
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
                with torch.autocast('cuda', dtype=torch.bfloat16):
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
            if step % 1000 == 0 or step == steps:
                msg = f'step {step:5d}/{steps} ({time.time() - t_start:.0f}s) ' + ' '.join(
                    f'{k}={float(v.detach()):.4f}' for k, v in terms.items())
                if extra:
                    msg += ' | ' + ' '.join(f'{k}={v:.4f}' for k, v in extra.items())
                print(msg, flush=True)

    torch.save(dict(config=config.to_dict(), model=world.state_dict(), step=steps), out / 'world.pt')
    print(f'saved {out / "world.pt"}', flush=True)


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
    tr.add_argument('--branch-batch', type=int, default=8)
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
        dev = torch.device('cuda')
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        world, _ = load_spatial_jepa(a.world, dev)
        res = eval_latent_view_shift(world, a.val_cache, a.slots_cache, a.branches_cache, dev)
        res['frozen_probe'] = eval_frozen_probe(world, a.train_cache, a.val_cache, dev)
        if a.out:
            Path(a.out).write_text(json.dumps(res, indent=1) + '\n')
        print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()

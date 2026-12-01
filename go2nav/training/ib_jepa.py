"""Train and evaluate IB-JEPA (`go2nav.models.ib_jepa`) on pre-extracted Go2 slot + branch caches.

    python -m go2nav.training.ib_jepa train --cache-dir outputs/go2_lifted/cache --out outputs/paper2/runs/p2_1b \
        [--steps 2000] [--seed 0] [--no-ema] [--no-belief] [--num-modes 3] [--no-vectors]
    python -m go2nav.training.ib_jepa eval --cache-dir outputs/go2_lifted/cache --run outputs/paper2/runs/p2_1b \
        --splits val test

All Paper 2 outputs live strictly under `outputs/paper2/`; `confirm` remains sealed until final verification.
"""
import argparse
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

from go2nav.data.go2_lifted import HISTORY_STEPS, ROLLOUT_STEPS, STEP_FRAMES
from go2nav.eval.go2_lifted import MAX_HIST_STEP_M
from go2nav.eval.p119_controls import _r2, _r2_ci
from go2nav.models.ib_jepa import (
    IBJEPA,
    IBJEPAConfig,
    ib_jepa_branch_losses,
    ib_jepa_episode_losses,
)
from go2nav.models.lifted_world import from_local, to_local
from go2nav.training.go2_lifted import Go2Split, causal_history_valid, schedule
from go2nav.training.run_log import RunLog

MEMORY_FRACTION = float(os.environ.get('GO2_LIFTED_MEM_FRAC', '.85'))
DEFAULTS = dict(
    seed=0,
    steps=2500,
    batch=128,
    branch_batch=32,
    lr=4e-4,
    warmup=250,
    grad_clip=1.0,
    branch_weight=0.5,
    rollout_steps=ROLLOUT_STEPS,
    static_weight=0.15,
    move_min_m=0.04,
    move_max_m=0.25,
    max_step_m=0.25,
    range_noise_frac=0.0,
    use_bf16=True,
    log_every=250,
    val_every=500,
    checkpoint_every=1250,
    model=IBJEPAConfig().to_dict(),
)


def _auroc(y_true, scores):
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    order = np.argsort(s)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(s) + 1)
    return float((ranks[y == 1].sum() - len(pos) * (len(pos) + 1) / 2.0) / (len(pos) * len(neg)))


def _fit_linear_probe(X_tr, y_tr, X_te, l2=1e-2, steps=400):
    mu = X_tr.mean(0, keepdims=True)
    sd = X_tr.std(0, keepdims=True) + 1e-6
    Xt = torch.tensor((X_tr - mu) / sd, dtype=torch.float32)
    yt = torch.tensor(y_tr, dtype=torch.float32)
    Xe = torch.tensor((X_te - mu) / sd, dtype=torch.float32)
    w = torch.zeros(Xt.shape[1], requires_grad=True)
    b = torch.zeros(1, requires_grad=True)
    opt = torch.optim.Adam([w, b], lr=5e-2)
    for _ in range(steps):
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(Xt @ w + b, yt) + l2 * (w @ w)
        loss.backward()
        opt.step()
    with torch.no_grad():
        return torch.sigmoid(Xe @ w + b).numpy()


def load_ib_jepa(world_path: Path, device):
    st = torch.load(world_path, map_location='cpu', weights_only=False)
    cfg = IBJEPAConfig(**st['config'])
    model = IBJEPA(cfg).to(device).eval()
    model.load_state_dict(st['model'])
    return model


def train(cache_dir: Path, out: Path, cfg: dict):
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    if device.type == 'cuda':
        torch.cuda.set_per_process_memory_fraction(MEMORY_FRACTION, device)
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.manual_seed(cfg['seed'])
    np.random.seed(cfg['seed'])

    rn = float(cfg.get('range_noise_frac', 0.0))
    tr = Go2Split(cache_dir / 'train_slots.npz', cache_dir / 'train_branches.npz', device,
                  cfg['static_weight'], cfg['move_min_m'], cfg['move_max_m'], cfg['max_step_m'],
                  range_noise_frac=rn, noise_seed=101)
    va = Go2Split(cache_dir / 'val_slots.npz', cache_dir / 'val_branches.npz', device,
                  cfg['static_weight'], cfg['move_min_m'], cfg['move_max_m'], cfg['max_step_m'],
                  range_noise_frac=rn, noise_seed=202)
    print(f'[IB-JEPA] Loaded splits on {device}: train_win={len(tr.win_starts)}, train_br={len(tr.br_t0)}, '
          f'val_win={len(va.win_starts)}, val_br={len(va.br_t0)}', flush=True)

    mcfg = IBJEPAConfig(**cfg['model'])
    model = IBJEPA(mcfg).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'[IB-JEPA] Params={n_params:,}  ema={mcfg.use_jepa_ema}  belief={mcfg.use_belief}  '
          f'modes={mcfg.num_modes}  vecs={mcfg.use_vectors}  bf16={cfg["use_bf16"]}', flush=True)

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=cfg['lr'], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, schedule(cfg['warmup'], cfg['steps']))
    (out / 'config.json').write_text(json.dumps(cfg, indent=1) + '\n')

    step = 0
    ckpt = out / 'checkpoint.pt'
    if ckpt.exists():
        st = torch.load(ckpt, map_location=device, weights_only=False)
        model.load_state_dict(st['model'])
        opt.load_state_dict(st['opt'])
        sched.load_state_dict(st['sched'])
        step = int(st['step'])
        print(f'Resumed from {ckpt} at step {step}', flush=True)

    gen = torch.Generator(device=device).manual_seed(cfg['seed'] + 1 + step)
    val_gen = torch.Generator(device=device).manual_seed(0)
    val_ep_idx = va.win_starts[torch.randint(len(va.win_starts), (256,), generator=val_gen, device=device)]
    val_br_idx = torch.randint(len(va.br_t0), (min(128, len(va.br_t0)),), generator=val_gen, device=device)
    run_log = RunLog(out / 'metrics.jsonl', len(tr.win_starts), cfg['batch'], step + 1)

    amp_enabled = bool(cfg.get('use_bf16', True) and device.type == 'cuda')
    t0 = time.time()
    sums, n_acc = {}, 0
    while step < cfg['steps']:
        model.train()
        opt.zero_grad(set_to_none=True)
        ep_idx = tr.win_starts[torch.randint(len(tr.win_starts), (cfg['batch'],), generator=gen, device=device)]
        v, p_loc, w, rp_loc, val = tr.sample_episodes(ep_idx)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp_enabled):
            terms = ib_jepa_episode_losses(model, v, p_loc, w, rp_loc, cfg['rollout_steps'], valid=val)
            loss_ep = terms['world']
        loss_ep.backward()
        loss_val = float(loss_ep.detach())
        if cfg['branch_weight'] > 0 and tr.has_branches:
            br_idx = torch.randint(len(tr.br_t0), (cfg['branch_batch'],), generator=gen, device=device)
            hv, hp, bp, bw, brp, hval = tr.sample_branches(br_idx)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp_enabled):
                bl = ib_jepa_branch_losses(model, hv, hp, bp, bw, brp, cfg['rollout_steps'], hist_valid=hval)
                loss_br = cfg['branch_weight'] * bl
            loss_br.backward()
            terms['branch'] = bl.detach()
            loss_val += float(loss_br.detach())
        else:
            terms['branch'] = loss_ep.detach() * 0.0

        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg['grad_clip'])
        opt.step()
        sched.step()
        model.update_ema()
        step, n_acc = step + 1, n_acc + 1

        for k, val_t in (*terms.items(), ('total', loss_val), ('grad', gnorm)):
            sums[k] = sums.get(k, 0.0) + float(val_t.detach() if torch.is_tensor(val_t) else val_t)

        val_extra = None
        if cfg['val_every'] and (step % cfg['val_every'] == 0 or step == cfg['steps']):
            model.eval()
            with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp_enabled):
                vv, vp, vw, vrp, vval = va.sample_episodes(val_ep_idx)
                vt = ib_jepa_episode_losses(model, vv, vp, vw, vrp, cfg['rollout_steps'], valid=vval)
                val_extra = {f'val_{k}': round(float(val_t), 5) for k, val_t in vt.items()}
                if va.has_branches:
                    bhv, bhp, bbp, bbw, bbrp, bhval = va.sample_branches(val_br_idx)
                    vbl = ib_jepa_branch_losses(model, bhv, bhp, bbp, bbw, bbrp, cfg['rollout_steps'], hist_valid=bhval)
                    val_extra['val_branch'] = round(float(vbl), 5)
            print('  [val %d] ' % step + ' '.join(f'{k}={v_d:.4f}' for k, v_d in val_extra.items()), flush=True)

        if step % cfg['log_every'] == 0 or step == cfg['steps'] or val_extra is not None:
            avg = {k: round(v_s / n_acc, 5) for k, v_s in sums.items()}
            run_log.write(step, avg, sched.get_last_lr()[0], extra=val_extra)
            print(f'step {step}/{cfg["steps"]} ({(time.time() - t0):.1f}s) '
                  f'world={avg["world"]:.4f} pred={avg["pred"]:.4f} ro={avg["rollout"]:.4f} '
                  f'jepa={avg.get("jepa", 0.):.4f} nll={avg.get("nll", 0.):.4f} br={avg["branch"]:.4f}', flush=True)
            sums, n_acc = {}, 0

        if cfg['checkpoint_every'] and step % cfg['checkpoint_every'] == 0:
            tmp = ckpt.with_suffix('.tmp')
            torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                            step=step, config=mcfg.to_dict()), tmp)
            tmp.rename(ckpt)

    run_log.close()
    torch.save(dict(model=model.state_dict(), config=mcfg.to_dict(), step=step), out / 'world.pt')
    return out / 'world.pt'


@torch.no_grad()
def eval_split(model: IBJEPA, cache_dir: Path, split: str, device):
    sd = np.load(cache_dir / f'{split}_slots.npz', allow_pickle=False)
    bd = np.load(cache_dir / f'{split}_branches.npz', allow_pickle=False)
    starts, vectors, valid, pose, pos_w = sd['starts'], sd['vectors'], sd['valid'], sd['pose'], sd['pos_w']
    kinds = sd['unit_kinds'].tolist()
    beh = sd['unit_behaviours'].tolist()
    u_idx = bd['unit_idx'].astype(np.int64)
    t0_abs = starts[u_idx] + bd['t0'].astype(np.int64)
    br_rp = bd['robot_poses'].astype(np.float32)
    wb, match = bd['walkers_branch'], bd['slot_match']
    m_n = len(t0_abs)
    k_s = valid.shape[1]
    n_modes = model.num_modes
    hist_off = np.arange(-(HISTORY_STEPS - 1), 1) * STEP_FRAMES

    exp_all = np.zeros((m_n, 4, ROLLOUT_STEPS, k_s, 2), np.float32)
    mode_all = np.zeros((m_n, 4, ROLLOUT_STEPS, k_s, n_modes, 2), np.float32)
    sig_all = np.zeros((m_n, 4, ROLLOUT_STEPS, k_s, n_modes), np.float32)
    probs_all = np.zeros((m_n, k_s, n_modes), np.float32)
    belief_all = np.zeros((m_n, k_s, model.config.belief_dim if model.config.use_belief else model.config.geom_latent), np.float32)

    # 1. Counterfactual branch rollout over all moments
    bs = 16
    for i0 in range(0, m_n, bs):
        sl = slice(i0, min(m_n, i0 + bs))
        b = len(t0_abs[sl])
        t0 = t0_abs[sl]
        h_frames = t0[:, None] + hist_off[None]
        orig = torch.from_numpy(pose[t0, :2]).to(device)
        h0 = torch.from_numpy(pose[t0, 2]).to(device)
        hv = torch.from_numpy(vectors[h_frames]).to(device).float().repeat_interleave(4, 0)
        hp_w = torch.from_numpy(np.nan_to_num(pos_w[h_frames], nan=0.0)).to(device)
        hp_loc = to_local(hp_w, orig[:, None, None], h0[:, None, None]).repeat_interleave(4, 0)
        hval = causal_history_valid(hp_w, torch.from_numpy(valid[h_frames]).to(device), MAX_HIST_STEP_M).repeat_interleave(4, 0)
        rp_loc = to_local(torch.from_numpy(br_rp[sl]).to(device), orig[:, None, None], h0[:, None, None]).flatten(0, 1)
        ro = model.rollout_modes(hv, hp_loc, rp_loc, ROLLOUT_STEPS, hist_valid=hval)
        ep_w = from_local(ro['exp_pos'].unflatten(0, (b, 4)), orig[:, None, None, None], h0[:, None, None, None])
        mp_w = from_local(ro['mode_pos'].unflatten(0, (b, 4)), orig[:, None, None, None, None], h0[:, None, None, None, None])
        exp_all[sl] = ep_w.cpu().numpy()
        mode_all[sl] = mp_w.cpu().numpy()
        sig_all[sl] = ro['mode_sigma'].unflatten(0, (b, 4)).cpu().numpy()
        probs_all[sl] = ro['mode_probs'].unflatten(0, (b, 4))[:, 0].cpu().numpy()
        belief_all[sl] = ro['belief'].unflatten(0, (b, 4))[:, 0].cpu().numpy()

    # 2. Score counterfactual contrasts (unified centred R^2 + per-behaviour + oracle min-of-M R^2)
    def score_contrast(tb, h=4, flt=None):
        p_v, t_v, m_v, u_v, b_v, qn = [], [], [], [], [], []
        for i in range(m_n):
            if flt is not None and not flt(i):
                continue
            for k in range(k_s):
                wk = int(match[i, k])
                if wk < 0 or not valid[t0_abs[i], k]:
                    continue
                wa, wb_p = wb[i, 0, h - 1, wk], wb[i, tb, h - 1, wk]
                if not (np.isfinite(wa).all() and np.isfinite(wb_p).all()):
                    continue
                tv = wb_p - wa
                pv = exp_all[i, tb, h - 1, k] - exp_all[i, 0, h - 1, k]
                mv = mode_all[i, tb, h - 1, k] - mode_all[i, 0, h - 1, k]   # (M, 2)
                p_v.append(pv); t_v.append(tv); m_v.append(mv)
                u_v.append(int(u_idx[i])); b_v.append(beh[int(u_idx[i])])
                if np.linalg.norm(tv) < 0.02:
                    ra = br_rp[i, 0, HISTORY_STEPS:HISTORY_STEPS + h]
                    rb = br_rp[i, tb, HISTORY_STEPS:HISTORY_STEPS + h]
                    md = min(float(np.linalg.norm(wb[i, 0, :h, wk] - ra, axis=-1).min()),
                             float(np.linalg.norm(wb[i, tb, :h, wk] - rb, axis=-1).min()))
                    if md < 2.25:
                        qn.append(float(np.linalg.norm(pv)) * 1000.0)
        pa, ta, ma, ua = np.asarray(p_v), np.asarray(t_v), np.asarray(m_v), np.asarray(u_v)
        ba = np.asarray(b_v)
        out_c = _r2_ci(pa, ta, ua)
        out_c['n'] = int(len(pa))
        out_c['quiet_near_mm'] = round(float(np.median(qn)), 2) if qn else None
        # Oracle best-of-M mode R^2 (measures multi-modal coverage!)
        if n_modes > 1:
            errs = np.sum((ma - ta[:, None, :]) ** 2, axis=-1)              # (N, M)
            best_m = np.argmin(errs, axis=-1)
            best_p = ma[np.arange(len(pa)), best_m]
            out_c['oracle_minM_r2'] = round(_r2(best_p, ta), 4)
        out_c['by_behaviour'] = {}
        for bn in ('polite', 'reactive', 'rude'):
            sel = ba == bn
            if sel.sum() > 10:
                out_c['by_behaviour'][bn] = round(_r2(pa[sel], ta[sel]), 4)
        return out_c

    is_tr = lambda i: kinds[int(u_idx[i])] == 'transfer'
    contrasts = dict(
        ret16=score_contrast(2, 4),
        ret32=score_contrast(2, 8),
        tr_ret16=score_contrast(2, 4, is_tr),
        rnd16=score_contrast(3, 4),
        adv16=score_contrast(1, 4),
    )

    # 3. Passive hold forecast error (0.4 / 1.6 / 3.2 s) & probabilistic mode stats
    ferr = {}
    for h_s, lbl in [(1, '0.4s'), (4, '1.6s'), (8, '3.2s')]:
        es = []
        for i in range(m_n):
            for k in range(k_s):
                wk = int(match[i, k])
                if wk < 0 or not valid[t0_abs[i], k]:
                    continue
                wt = wb[i, 0, h_s - 1, wk]
                if np.isfinite(wt).all():
                    es.append(float(np.linalg.norm(exp_all[i, 0, h_s - 1, k] - wt)))
        ferr[lbl] = round(float(np.median(es)), 4)

    # 4. JEPA EMA target-space cosine similarity on clean episode windows (512 random windows)
    rng = np.random.default_rng(7)
    span = (HISTORY_STEPS + ROLLOUT_STEPS - 1) * STEP_FRAMES
    w_starts = []
    for a, b_e in zip(starts[:-1], starts[1:]):
        if b_e - a > span:
            w_starts.append(np.arange(a, b_e - span, dtype=np.int64))
    w_starts = np.concatenate(w_starts)
    pick = rng.choice(w_starts, size=min(256, len(w_starts)), replace=False)
    offsets = np.arange(HISTORY_STEPS + ROLLOUT_STEPS) * STEP_FRAMES
    fr = pick[:, None] + offsets[None]
    t0_f = fr[:, HISTORY_STEPS - 1]
    orig = torch.from_numpy(pose[t0_f, :2]).to(device)
    h0 = torch.from_numpy(pose[t0_f, 2]).to(device)
    vv = torch.from_numpy(vectors[fr]).to(device).float()
    pw = torch.from_numpy(np.nan_to_num(pos_w[fr], nan=0.0)).to(device)
    ploc = to_local(pw, orig[:, None, None], h0[:, None, None])
    rploc = to_local(torch.from_numpy(pose[fr, :2]).to(device), orig[:, None], h0[:, None])
    rval = torch.from_numpy(valid[fr]).to(device)
    hval = causal_history_valid(pw[:, :HISTORY_STEPS], rval[:, :HISTORY_STEPS], MAX_HIST_STEP_M)
    z_tgt, _, _, _ = model.encode_obs(vv, ploc, valid=rval, target=True)
    ro_ep = model.rollout_modes(vv[:, :HISTORY_STEPS], ploc[:, :HISTORY_STEPS], rploc, ROLLOUT_STEPS, hist_valid=hval)
    jepa_cos = {}
    for h_s, lbl in [(1, '0.4s'), (4, '1.6s'), (8, '3.2s')]:
        m_v = (hval[:, -1] & rval[:, HISTORY_STEPS + h_s - 1]).reshape(-1)
        zp = ro_ep['exp_lat'][:, h_s - 1].reshape(-1, model.config.latent)[m_v]
        zt = z_tgt[:, HISTORY_STEPS + h_s - 1].reshape(-1, model.config.latent)[m_v]
        jepa_cos[lbl] = round(float(F.cosine_similarity(zp, zt, dim=-1).mean()), 4) if len(zp) else None

    # 5. Collect belief vectors + true hidden behaviour for unsupervised intent probe
    bel_X, y_rude, y_polite, pi_list = [], [], [], []
    for i in range(m_n):
        b_s = beh[int(u_idx[i])]
        for k in range(k_s):
            wk = int(match[i, k])
            if wk < 0 or not valid[t0_abs[i], k]:
                continue
            bel_X.append(belief_all[i, k])
            pi_list.append(probs_all[i, k])
            y_rude.append(1 if b_s == 'rude' else 0)
            y_polite.append(1 if b_s == 'polite' else 0)
    pi_arr = np.asarray(pi_list)
    mean_pi = pi_arr.mean(0).tolist()
    # Check if mode probabilities differ across polite vs rude (unsupervised intent separation!)
    y_r_arr = np.asarray(y_rude)
    y_p_arr = np.asarray(y_polite)
    mode_stats = dict(
        mean_probs=[round(x, 4) for x in mean_pi],
        rude_mean_probs=[round(x, 4) for x in pi_arr[y_r_arr == 1].mean(0).tolist()] if (y_r_arr == 1).any() else None,
        polite_mean_probs=[round(x, 4) for x in pi_arr[y_p_arr == 1].mean(0).tolist()] if (y_p_arr == 1).any() else None,
        mean_entropy=round(float(-(pi_arr * np.log(np.clip(pi_arr, 1e-6, 1.0))).sum(-1).mean()), 4),
    )

    return dict(
        contrasts=contrasts,
        hold_med_m=ferr,
        jepa_ema_cos=jepa_cos,
        mode_stats=mode_stats,
    ), (np.asarray(bel_X), y_r_arr, y_p_arr)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='cmd', required=True)

    t = sub.add_parser('train')
    t.add_argument('--cache-dir', type=Path, default=Path('outputs/go2_lifted/cache'))
    t.add_argument('--out', type=Path, required=True)
    t.add_argument('--seed', type=int, default=0)
    t.add_argument('--steps', type=int, default=DEFAULTS['steps'])
    t.add_argument('--batch', type=int, default=DEFAULTS['batch'])
    t.add_argument('--branch-batch', type=int, default=DEFAULTS['branch_batch'])
    t.add_argument('--lr', type=float, default=DEFAULTS['lr'])
    t.add_argument('--branch-weight', type=float, default=DEFAULTS['branch_weight'])
    t.add_argument('--no-vectors', action='store_true')
    t.add_argument('--no-ema', action='store_true')
    t.add_argument('--no-belief', action='store_true')
    t.add_argument('--num-modes', type=int, default=3)
    t.add_argument('--null-mode', action='store_true')
    t.add_argument('--nll-weight', type=float, default=0.35)
    t.add_argument('--branch-mix-weight', type=float, default=0.50)
    t.add_argument('--jepa-weight', type=float, default=0.50)
    t.add_argument('--latent-rollout', action='store_true')
    t.add_argument('--belief-last-only', action='store_true')
    t.add_argument('--no-bf16', action='store_true')

    e = sub.add_parser('eval')
    e.add_argument('--cache-dir', type=Path, default=Path('outputs/go2_lifted/cache'))
    e.add_argument('--run', type=Path, required=True)
    e.add_argument('--splits', nargs='+', default=['val', 'test'])

    a = p.parse_args()
    if a.cmd == 'train':
        cfg = json.loads(json.dumps(DEFAULTS))
        cfg['seed'] = a.seed
        cfg['steps'] = a.steps
        cfg['batch'] = a.batch
        cfg['branch_batch'] = a.branch_batch
        cfg['lr'] = a.lr
        cfg['branch_weight'] = a.branch_weight
        cfg['use_bf16'] = not a.no_bf16
        cfg['model']['use_vectors'] = not a.no_vectors
        cfg['model']['use_jepa_ema'] = not a.no_ema
        cfg['model']['use_belief'] = not a.no_belief
        cfg['model']['num_modes'] = a.num_modes
        cfg['model']['null_mode'] = bool(a.null_mode)
        cfg['model']['nll_weight'] = a.nll_weight if a.num_modes > 1 else 0.0
        cfg['model']['branch_mix_weight'] = a.branch_mix_weight
        cfg['model']['jepa_weight'] = a.jepa_weight
        cfg['model']['latent_rollout'] = bool(a.latent_rollout)
        cfg['model']['belief_last_only'] = bool(a.belief_last_only)
        train(a.cache_dir, a.out, cfg)
    else:
        device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
        if device.type == 'cuda':
            torch.backends.cuda.enable_flash_sdp(False)
            torch.backends.cuda.enable_mem_efficient_sdp(False)
        model = load_ib_jepa(a.run / 'world.pt', device)
        out_res = {}
        probes = {}
        for sp in a.splits:
            res, pr = eval_split(model, a.cache_dir, sp, device)
            out_res[sp] = res
            probes[sp] = pr
        if 'val' in probes and 'test' in probes:
            Xv, yrv, ypv = probes['val']
            Xt, yrt, ypt = probes['test']
            out_res['unsupervised_belief_probe_val_to_test'] = dict(
                rude_auroc=round(_auroc(yrt, _fit_linear_probe(Xv, yrv, Xt)), 4),
                polite_auroc=round(_auroc(ypt, _fit_linear_probe(Xv, ypv, Xt)), 4),
            )
        (a.run / 'eval_summary.json').write_text(json.dumps(out_res, indent=2))
        print(json.dumps(out_res, indent=2))


if __name__ == '__main__':
    main()

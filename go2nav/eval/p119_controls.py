"""P119 controls: (1) clean-input scoring of noise-trained checkpoints to separate training-time noise regularisation
from inference-time visual denoising, and (2) paired unit-cluster 95% bootstrap CIs for `novec - full` and
`hybrid - full` across synthetic radial range noise levels.

    python -m go2nav.eval.p119_controls --cache-dir outputs/go2_lifted/cache --splits test confirm \
        --out outputs/go2_lifted/p119_controls.json --device cuda
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from go2nav.data.go2_lifted import HISTORY_STEPS, ROLLOUT_STEPS, STEP_FRAMES
from go2nav.eval.go2_lifted import BATCH, MAX_HIST_STEP_M, eval_forecast, load_lifted
from go2nav.models.lifted_world import from_local, to_local
from go2nav.training.go2_lifted import add_radial_range_noise, causal_history_valid, noise_max_step

NOISES = (0, 5, 10, 20)
VARIANTS = ('full', 'hybrid', 'novec')


def _ckpt(noise, variant, seed):
    base = Path('outputs/go2_lifted/runs')
    if noise == 0:
        mp = {
            'full': ('p117b_s0', 'p117b_s1'),
            'hybrid': ('p118_s0', 'p118_s1'),
            'novec': ('p117b_novec', 'p117b_novec_s1'),
        }
        return base / mp[variant][seed] / 'world.pt'
    return base / 'p119' / f'n{noise:02d}_{variant}_s{seed}' / 'world.pt'


@torch.no_grad()
def _branch_preds(world_path, sd, bd, device, range_noise_frac=0., noise_seed=202):
    model = load_lifted(world_path, device)
    starts = sd['starts']
    vectors, valid, pose = sd['vectors'], sd['valid'], sd['pose']
    pos_w = add_radial_range_noise(sd['pos_w'], pose, valid, range_noise_frac, seed=noise_seed)
    max_step = noise_max_step(range_noise_frac, MAX_HIST_STEP_M)

    u_idx = bd['unit_idx'].astype(np.int64)
    t0_abs = starts[u_idx] + bd['t0'].astype(np.int64)
    br_rp = bd['robot_poses']
    m_n = len(t0_abs)
    hist_off = np.arange(-(HISTORY_STEPS - 1), 1) * STEP_FRAMES
    pred_all = np.zeros((m_n, 4, ROLLOUT_STEPS, valid.shape[1], 2), np.float32)

    model.interaction_mode = 'normal'
    for i0 in range(0, m_n, BATCH // 4):
        sl = slice(i0, min(m_n, i0 + BATCH // 4))
        b = len(t0_abs[sl])
        t0 = t0_abs[sl]
        h_frames = t0[:, None] + hist_off[None]
        orig = torch.from_numpy(pose[t0, :2]).to(device)
        h0 = torch.from_numpy(pose[t0, 2]).to(device)
        hv = torch.from_numpy(vectors[h_frames]).to(device).float().repeat_interleave(4, 0)
        hp_w = torch.from_numpy(np.nan_to_num(pos_w[h_frames], nan=0.)).to(device)
        hp_loc = to_local(hp_w, orig[:, None, None], h0[:, None, None]).repeat_interleave(4, 0)
        hval = causal_history_valid(hp_w, torch.from_numpy(valid[h_frames]).to(device), max_step).repeat_interleave(4, 0)
        rp_loc = to_local(torch.from_numpy(br_rp[sl]).to(device), orig[:, None, None], h0[:, None, None]).flatten(0, 1)
        _, p_loc = model.rollout(hv, hp_loc, rp_loc, ROLLOUT_STEPS, hist_valid=hval)
        p_w = from_local(p_loc.unflatten(0, (b, 4)), orig[:, None, None, None], h0[:, None, None, None])
        pred_all[sl] = p_w.cpu().numpy()
    return pred_all


def _extract_contrast(pred_all, sd, bd, tape_a=0, tape_b=2, h=4, filter_fn=None):
    starts, valid = sd['starts'], sd['valid']
    u_idx = bd['unit_idx'].astype(np.int64)
    t0_abs = starts[u_idx] + bd['t0'].astype(np.int64)
    wb, match = bd['walkers_branch'], bd['slot_match']
    p_vecs, t_vecs, units = [], [], []
    for i in range(len(t0_abs)):
        if filter_fn is not None and not filter_fn(i):
            continue
        for k in range(match.shape[1]):
            wk = int(match[i, k])
            if wk < 0 or not valid[t0_abs[i], k]:
                continue
            wa, wb_p = wb[i, tape_a, h - 1, wk], wb[i, tape_b, h - 1, wk]
            if not (np.isfinite(wa).all() and np.isfinite(wb_p).all()):
                continue
            t_vecs.append(wb_p - wa)
            p_vecs.append(pred_all[i, tape_b, h - 1, k] - pred_all[i, tape_a, h - 1, k])
            units.append(int(u_idx[i]))
    return np.asarray(p_vecs, float), np.asarray(t_vecs, float), np.asarray(units)


def _r2(p, t):
    err2 = np.sum((p - t) ** 2, axis=-1)
    ref2 = np.sum((t - t.mean(0, keepdims=True)) ** 2, axis=-1)
    return float(1.0 - err2.sum() / (ref2.sum() + 1e-12))


def _paired_diff_ci(p_a, p_b, t, units, n_boot=1000, seed=0):
    """Unit-cluster bootstrap CI for R2(a) - R2(b) on identical paired branch targets."""
    pt = _r2(p_a, t) - _r2(p_b, t)
    uniq = np.unique(units)
    by_u = [np.flatnonzero(units == u) for u in uniq]
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(uniq), len(uniq))
        idx = np.concatenate([by_u[i] for i in pick])
        vals.append(_r2(p_a[idx], t[idx]) - _r2(p_b[idx], t[idx]))
    lo, hi = np.quantile(vals, (0.025, 0.975))
    return dict(value=round(pt, 4), low=round(float(lo), 4), high=round(float(hi), 4))


def _r2_ci(p, t, units, n_boot=500, seed=0):
    pt = _r2(p, t)
    uniq = np.unique(units)
    by_u = [np.flatnonzero(units == u) for u in uniq]
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(uniq), len(uniq))
        idx = np.concatenate([by_u[i] for i in pick])
        vals.append(_r2(p[idx], t[idx]))
    lo, hi = np.quantile(vals, (0.025, 0.975))
    return dict(value=round(pt, 4), low=round(float(lo), 4), high=round(float(hi), 4))


def run_split(cache_dir: Path, split: str, device):
    slots_path = cache_dir / f'{split}_slots.npz'
    branches_path = cache_dir / f'{split}_branches.npz'
    sd = np.load(slots_path, allow_pickle=False)
    bd = np.load(branches_path, allow_pickle=False)
    kinds = sd['unit_kinds'].tolist()
    u_idx = bd['unit_idx'].astype(np.int64)
    is_tr = lambda i: kinds[int(u_idx[i])] == 'transfer'

    out = dict(matched={}, clean_input={}, paired_diffs={})
    for noise in NOISES:
        nkey = f'n{noise:02d}'
        out['matched'][nkey] = {}
        out['clean_input'][nkey] = {}
        out['paired_diffs'][nkey] = {}

        # Cache predictions for paired CIs
        preds_m = {}
        preds_c = {}
        for v in VARIANTS:
            for s in (0, 1):
                ckpt = _ckpt(noise, v, s)
                print(f'[{split}] {nkey} {v}_s{s}: matched ({noise}%) + clean (0%)...', flush=True)
                pm = _branch_preds(ckpt, sd, bd, device, range_noise_frac=noise / 100.0)
                preds_m[(v, s)] = pm
                pc = pm if noise == 0 else _branch_preds(ckpt, sd, bd, device, range_noise_frac=0.0)
                preds_c[(v, s)] = pc

                # Forecast 0.4s / 1.6s on clean input too
                fc_c = eval_forecast(load_lifted(ckpt, device), slots_path, device, stride=8, range_noise_frac=0.0)

                for mode, p_arr, store in (('matched', pm, out['matched'][nkey]), ('clean', pc, out['clean_input'][nkey])):
                    rec = {}
                    for cname, tb, h, flt in (
                        ('ret16', 2, 4, None),
                        ('ret32', 2, 8, None),
                        ('tr_ret16', 2, 4, is_tr),
                        ('rnd16', 3, 4, None),
                        ('adv16', 1, 4, None),
                    ):
                        pv, tv, uu = _extract_contrast(p_arr, sd, bd, 0, tb, h, flt)
                        rec[cname] = _r2_ci(pv, tv, uu) if len(tv) else None
                    if mode == 'clean':
                        rec['f04_clean_m'] = fc_c['all']['0.4s']['model']
                        rec['f16_clean_m'] = fc_c['all']['1.6s']['model']
                        rec['f32_clean_m'] = fc_c['all']['3.2s']['model']
                    store[f'{v}_s{s}'] = rec

        # Paired unit-cluster bootstrap CIs on `novec - full` and `hybrid - full`
        for mode, pdict in (('matched', preds_m), ('clean', preds_c)):
            md = {}
            for cname, tb, h in (('ret16', 2, 4), ('ret32', 2, 8), ('rnd16', 3, 4)):
                for s in (0, 1):
                    pf, tf, uu = _extract_contrast(pdict[('full', s)], sd, bd, 0, tb, h)
                    pn, _, _ = _extract_contrast(pdict[('novec', s)], sd, bd, 0, tb, h)
                    ph, _, _ = _extract_contrast(pdict[('hybrid', s)], sd, bd, 0, tb, h)
                    md[f'{cname}_novec_minus_full_s{s}'] = _paired_diff_ci(pn, pf, tf, uu)
                    md[f'{cname}_hybrid_minus_full_s{s}'] = _paired_diff_ci(ph, pf, tf, uu)
                # Two-seed mean difference CI (average R2 diff across seeds per bootstrap draw)
                pf0, tf, uu = _extract_contrast(pdict[('full', 0)], sd, bd, 0, tb, h)
                pf1, _, _ = _extract_contrast(pdict[('full', 1)], sd, bd, 0, tb, h)
                pn0, _, _ = _extract_contrast(pdict[('novec', 0)], sd, bd, 0, tb, h)
                pn1, _, _ = _extract_contrast(pdict[('novec', 1)], sd, bd, 0, tb, h)
                uniq = np.unique(uu)
                by_u = [np.flatnonzero(uu == u) for u in uniq]
                rng = np.random.default_rng(7)
                pt = 0.5 * ((_r2(pn0, tf) - _r2(pf0, tf)) + (_r2(pn1, tf) - _r2(pf1, tf)))
                bs = []
                for _ in range(1000):
                    idx = np.concatenate([by_u[i] for i in rng.integers(0, len(uniq), len(uniq))])
                    bs.append(0.5 * ((_r2(pn0[idx], tf[idx]) - _r2(pf0[idx], tf[idx]))
                                     + (_r2(pn1[idx], tf[idx]) - _r2(pf1[idx], tf[idx]))))
                lo, hi = np.quantile(bs, (0.025, 0.975))
                md[f'{cname}_novec_minus_full_2seed'] = dict(value=round(float(pt), 4), low=round(float(lo), 4), high=round(float(hi), 4))
            out['paired_diffs'][nkey][mode] = md
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache-dir', type=Path, default=Path('outputs/go2_lifted/cache'))
    p.add_argument('--splits', nargs='+', default=['test', 'confirm'])
    p.add_argument('--out', type=Path, default=Path('outputs/go2_lifted/p119_controls.json'))
    p.add_argument('--device', default='cuda')
    a = p.parse_args()
    dev = torch.device(a.device)
    report = {sp: run_split(a.cache_dir, sp, dev) for sp in a.splits}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=1) + '\n')
    print(f'Saved {a.out}', flush=True)


if __name__ == '__main__':
    main()

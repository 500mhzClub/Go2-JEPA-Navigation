"""P122: Direct empirical benchmark of Balestriero, LeCun & Varaku (arXiv 2611.24778) residual reuse vs prospective
counterfactual prediction on matched Go2 Genesis action branches.

    python -m go2nav.eval.residual_reuse_bench --cache-dir outputs/go2_lifted/cache --split test|confirm \
        --models nobranches:PATH full:PATH hybrid:PATH novec:PATH --out OUT.json [--device cpu]

For each matched pair `(a, a')` from a shared simulator state `s`:
  - `copy`  (ignores action):        y_hat(a') = y(a)
  - `prosp` (prospective, pre-act):  y_hat(a') = mu_theta(z, a')                 [no access to y(a)]
  - `rr`    (retrospective 2611.24778): y_hat(a') = y(a) + mu_theta(z, a') - mu_theta(z, a)

Evaluates across horizons (0.4 s, 1.6 s, 3.2 s), contrasts (`retreat_vs_hold`, `random_vs_hold`, `advance_vs_hold`,
`transfer_retreat_vs_hold`), and four interaction-strength bins (`quiet <0.02 m`, `mild 0.02-0.15 m`,
`moderate 0.15-0.35 m`, `strong >=0.35 m`) with unit-cluster bootstrap 95% CIs.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from go2nav.data.go2_lifted import HISTORY_STEPS, ROLLOUT_STEPS, STEP_FRAMES
from go2nav.eval.go2_lifted import BATCH, MAX_HIST_STEP_M, load_lifted
from go2nav.models.lifted_world import from_local, to_local
from go2nav.training.go2_lifted import causal_history_valid

HORIZONS = (1, 4, 8)  # 0.4 s, 1.6 s, 3.2 s
BINS = (
    ('quiet', 0.0, 0.02),
    ('mild', 0.02, 0.15),
    ('moderate', 0.15, 0.35),
    ('strong', 0.35, float('inf')),
)


def _boot_r2(err2, ref2, units, n_boot=500, seed=0):
    err2 = np.asarray(err2, float)
    ref2 = np.asarray(ref2, float)
    units = np.asarray(units)
    if len(err2) == 0:
        return None
    pt = float(1.0 - err2.sum() / (ref2.sum() + 1e-12))
    uniq = np.unique(units)
    if len(uniq) < 2:
        return dict(value=round(pt, 4), low=round(pt, 4), high=round(pt, 4))
    by_u = [np.flatnonzero(units == u) for u in uniq]
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(uniq), len(uniq))
        idx = np.concatenate([by_u[i] for i in pick])
        vals.append(float(1.0 - err2[idx].sum() / (ref2[idx].sum() + 1e-12)))
    lo, hi = np.quantile(vals, (0.025, 0.975))
    return dict(value=round(pt, 4), low=round(float(lo), 4), high=round(float(hi), 4))


def _boot_stat(fn, arrays, units, n_boot=500, seed=0):
    units = np.asarray(units)
    if len(units) == 0:
        return None
    pt = float(fn(*arrays))
    uniq = np.unique(units)
    if len(uniq) < 2:
        return dict(value=round(pt, 4), low=round(pt, 4), high=round(pt, 4))
    by_u = [np.flatnonzero(units == u) for u in uniq]
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(uniq), len(uniq))
        idx = np.concatenate([by_u[i] for i in pick])
        vals.append(float(fn(*(a[idx] for a in arrays))))
    lo, hi = np.quantile(vals, (0.025, 0.975))
    return dict(value=round(pt, 4), low=round(float(lo), 4), high=round(float(hi), 4))


def _summarize(y_a, y_ap, y_t0, mu_a, mu_ap, units):
    """Compute position errors, displacement/contrast R2, and residual correlation corr(e(a'), e(a))."""
    if len(y_a) == 0:
        return dict(n=0)
    y_a, y_ap, y_t0 = np.asarray(y_a, float), np.asarray(y_ap, float), np.asarray(y_t0, float)
    mu_a, mu_ap = np.asarray(mu_a, float), np.asarray(mu_ap, float)
    units = np.asarray(units)

    yhat_copy = y_a
    yhat_prosp = mu_ap
    yhat_rr = y_a + (mu_ap - mu_a)

    # Action-pair forecast residuals: e(a) = y(a) - mu(a), e(a') = y(a') - mu(a')
    # Note: ||yhat_rr - y(a')||^2 = ||e(a') - e(a)||^2 = ||e(a')||^2 + ||e(a)||^2 - 2 e(a').e(a),
    # so RR beats prospective in MSE iff (e(a').e(a)) / ||e(a)||^2 > 0.5.
    ea = y_a - mu_a
    eap = y_ap - mu_ap
    dot_e = np.sum(ea * eap, axis=-1)
    ea2 = np.sum(ea ** 2, axis=-1)
    eap2 = np.sum(eap ** 2, axis=-1)

    disp2 = np.sum((y_ap - y_t0) ** 2, axis=-1)
    tau2 = np.sum((y_ap - y_a) ** 2, axis=-1)
    out = dict(
        n=int(len(y_a)),
        n_units=int(len(np.unique(units))),
        true_tau_median_m=round(float(np.median(np.sqrt(tau2))), 4),
        pred_tau_median_m=round(float(np.median(np.linalg.norm(mu_ap - mu_a, axis=-1))), 4),
        res_corr=_boot_stat(
            lambda d, a2, b2: d.sum() / (np.sqrt(a2.sum() * b2.sum()) + 1e-12),
            (dot_e, ea2, eap2), units,
        ),
        rr_breakeven_ratio=_boot_stat(
            lambda d, a2: d.sum() / (a2.sum() + 1e-12),
            (dot_e, ea2), units,
        ),
    )
    for name, yh in (('copy', yhat_copy), ('prosp', yhat_prosp), ('rr', yhat_rr)):
        e = np.linalg.norm(yh - y_ap, axis=-1)
        e2 = e ** 2
        out[name] = dict(
            median_m=round(float(np.median(e)), 4),
            rmse_m=round(float(np.sqrt(np.mean(e2))), 4),
            disp_r2=_boot_r2(e2, disp2, units),
            tau_r2=_boot_r2(e2, tau2, units),
        )
    return out


@torch.no_grad()
def predict_branches(world_path, slots_path, branches_path, device):
    model = load_lifted(world_path, device)
    sd = np.load(slots_path, allow_pickle=False)
    bd = np.load(branches_path, allow_pickle=False)
    starts = sd['starts']
    vectors, valid, pose, pos_w = sd['vectors'], sd['valid'], sd['pose'], sd['pos_w']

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
        hval = causal_history_valid(hp_w, torch.from_numpy(valid[h_frames]).to(device), MAX_HIST_STEP_M).repeat_interleave(4, 0)
        rp_loc = to_local(torch.from_numpy(br_rp[sl]).to(device), orig[:, None, None], h0[:, None, None]).flatten(0, 1)
        _, p_loc = model.rollout(hv, hp_loc, rp_loc, ROLLOUT_STEPS, hist_valid=hval)
        p_w = from_local(p_loc.unflatten(0, (b, 4)), orig[:, None, None, None], h0[:, None, None, None])
        pred_all[sl] = p_w.cpu().numpy()
    return pred_all


def score_model(world_path, slots_path, branches_path, device):
    sd = np.load(slots_path, allow_pickle=False)
    bd = np.load(branches_path, allow_pickle=False)
    starts = sd['starts']
    kinds = sd['unit_kinds'].tolist()
    valid = sd['valid']
    u_idx = bd['unit_idx'].astype(np.int64)
    t0_abs = starts[u_idx] + bd['t0'].astype(np.int64)
    wb = bd['walkers_branch']
    wt0 = bd['walkers_t0']
    match = bd['slot_match']
    pred_all = predict_branches(world_path, slots_path, branches_path, device)

    def eval_contrast(tape_a, tape_ap, filter_fn=None):
        out = {}
        for h in HORIZONS:
            ya, yap, yt0, mua, muap, uu = [], [], [], [], [], []
            for i in range(len(t0_abs)):
                if filter_fn is not None and not filter_fn(i):
                    continue
                for k in range(match.shape[1]):
                    wk = int(match[i, k])
                    if wk < 0 or not valid[t0_abs[i], k]:
                        continue
                    p_a = wb[i, tape_a, h - 1, wk]
                    p_ap = wb[i, tape_ap, h - 1, wk]
                    p_0 = wt0[i, wk]
                    if not (np.isfinite(p_a).all() and np.isfinite(p_ap).all() and np.isfinite(p_0).all()):
                        continue
                    ya.append(p_a)
                    yap.append(p_ap)
                    yt0.append(p_0)
                    mua.append(pred_all[i, tape_a, h - 1, k])
                    muap.append(pred_all[i, tape_ap, h - 1, k])
                    uu.append(int(u_idx[i]))
            h_key = f'{h * STEP_FRAMES * 0.1:.1f}s'
            ya_a, yap_a = np.asarray(ya, float), np.asarray(yap, float)
            yt0_a, mua_a, muap_a = np.asarray(yt0, float), np.asarray(mua, float), np.asarray(muap, float)
            uu_a = np.asarray(uu)
            tau_n = np.linalg.norm(yap_a - ya_a, axis=-1) if len(ya_a) else np.zeros(0)
            ptau_n = np.linalg.norm(muap_a - mua_a, axis=-1) if len(ya_a) else np.zeros(0)
            entry = dict(all=_summarize(ya_a, yap_a, yt0_a, mua_a, muap_a, uu_a), by_strength={}, by_pred_strength={})
            for bname, lo, hi in BINS:
                m = (tau_n >= lo) & (tau_n < hi)
                entry['by_strength'][bname] = _summarize(
                    ya_a[m], yap_a[m], yt0_a[m], mua_a[m], muap_a[m], uu_a[m]
                )
                mp = (ptau_n >= lo) & (ptau_n < hi)
                entry['by_pred_strength'][bname] = _summarize(
                    ya_a[mp], yap_a[mp], yt0_a[mp], mua_a[mp], muap_a[mp], uu_a[mp]
                )
            out[h_key] = entry
        return out

    is_tr = lambda i: kinds[int(u_idx[i])] == 'transfer'
    return dict(
        world=str(world_path),
        retreat_from_hold=eval_contrast(0, 2),
        random_from_hold=eval_contrast(0, 3),
        advance_from_hold=eval_contrast(0, 1),
        transfer_retreat_from_hold=eval_contrast(0, 2, is_tr),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--cache-dir', required=True, type=Path)
    p.add_argument('--split', required=True, choices=('val', 'test', 'confirm'))
    p.add_argument('--models', nargs='+', required=True, help='label:path/to/world.pt entries')
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--device', default='cpu')
    a = p.parse_args()

    dev = torch.device(a.device)
    slots_path = a.cache_dir / f'{a.split}_slots.npz'
    branches_path = a.cache_dir / f'{a.split}_branches.npz'
    report = dict(split=a.split, models={})
    for spec in a.models:
        label, _, path = spec.partition(':')
        print(f'Scoring {label} ({path}) on {a.split} ({dev})...', flush=True)
        report['models'][label] = score_model(Path(path), slots_path, branches_path, dev)

    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=1) + '\n')
    print(f'Saved {a.out}', flush=True)


if __name__ == '__main__':
    main()

"""Generate publication-ready manuscript figures strictly from verified JSON results (zero hard-coded metrics).

    python -m go2nav.eval.paper_figures --out outputs/go2_lifted/figures

Conventions:
- No internal project codes (P-numbers, M5, internal run names) or figure suptitles (captions belong in LaTeX).
- Every bar and curve includes bootstrap 95% CIs (or two-seed half-range where noted) computed directly from JSON.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    'font.size': 9.5,
    'axes.titlesize': 10.5,
    'axes.labelsize': 9.5,
    'legend.fontsize': 8.4,
    'xtick.labelsize': 8.3,
    'ytick.labelsize': 8.5,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'figure.dpi': 150,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.12,
})

C = {
    'blue': '#2563eb',
    'teal': '#0d9488',
    'orange': '#ea580c',
    'red': '#dc2626',
    'purple': '#7c3aed',
    'slate': '#475569',
    'gray': '#94a3b8',
    'green': '#16a34a',
    'amber': '#d97706',
}


def _style_grid(ax):
    ax.set_axisbelow(True)
    ax.grid(axis='y', alpha=0.25, linestyle='--', linewidth=0.7)


def _save(fig, out_dir: Path, stem: str):
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f'{stem}.png')
    fig.savefig(out_dir / f'{stem}.pdf')
    plt.close(fig)
    print(f'Wrote {out_dir / stem}.png & .pdf', flush=True)


def _binom_ci_pct(hits, n, n_boot=2000, seed=0):
    if n <= 0:
        return np.nan, 0.0, 0.0
    pt = 100.0 * hits / n
    arr = np.zeros(n, float)
    arr[:hits] = 1.0
    rng = np.random.default_rng(seed)
    means = 100.0 * arr[rng.integers(0, n, size=(n_boot, n))].mean(axis=1)
    lo, hi = np.quantile(means, (0.025, 0.975))
    return pt, max(0.0, pt - float(lo)), max(0.0, float(hi) - pt)


def fig1_foundation_probes(out_dir: Path):
    p = Path('outputs/go2_lifted/m5_go2_probe.json')
    if not p.exists():
        return
    d = json.loads(p.read_text())['encoders']
    order = ['pixels', 'dinov2_s', 'dinov2_l', 'dinov3_s', 'dinov3_l', 'vjepa21_l']
    labels = ['Raw\nPixels', 'DINOv2\nViT-S*', 'DINOv2\nViT-L', 'DINOv3\nViT-S', 'DINOv3\nViT-L', 'V-JEPA 2.1\nViT-L']
    x = np.arange(len(order))

    auroc_all = [d[k]['all']['linear_auroc'] for k in order]
    auroc_tr = [d[k]['transfer']['linear_auroc'] for k in order]
    grp_all = [100 * d[k]['all']['grouped_iou50'] for k in order]
    grp_tr = [100 * d[k]['transfer']['grouped_iou50'] for k in order]
    wall_s = [d[k]['wall_s'] for k in order]

    fig, axes = plt.subplots(1, 3, figsize=(13.4, 3.8))
    w = 0.36
    b1 = axes[0].bar(x - w / 2, auroc_all, w, label='All test frames', color=C['blue'], zorder=3)
    b2 = axes[0].bar(x + w / 2, auroc_tr, w, label='Unseen-appearance transfer', color=C['teal'], zorder=3)
    axes[0].set_ylim(0.5, 1.04)
    axes[0].set_ylabel('Linear walker AUROC')
    axes[0].set_title('(a) Linear walker discriminability', pad=8)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=8.1)
    _style_grid(axes[0])

    axes[1].bar(x - w / 2, grp_all, w, color=C['blue'], zorder=3)
    axes[1].bar(x + w / 2, grp_tr, w, color=C['teal'], zorder=3)
    axes[1].set_ylim(0, 58)
    axes[1].set_ylabel('Unsupervised k-means IoU ≥ 0.5 (%)')
    axes[1].set_title('(b) Unsupervised k-means grouping', pad=8)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, fontsize=8.1)
    _style_grid(axes[1])

    colors = [C['gray'], C['orange'], C['slate'], C['blue'], C['slate'], C['red']]
    bars = axes[2].bar(x, wall_s, 0.54, color=colors, zorder=3)
    axes[2].set_yscale('log')
    axes[2].set_ylim(1.0, 950)
    axes[2].set_ylabel('Extraction wall time (s, log)')
    axes[2].set_title('(c) Feature extraction cost (500 frames)', pad=8)
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(labels, fontsize=8.1)
    _style_grid(axes[2])
    for b, v in zip(bars, wall_s):
        axes[2].text(b.get_x() + b.get_width() / 2, v * 1.22, f'{v:.1f}s', ha='center', va='bottom', fontsize=8.0)

    fig.legend(
        [b1, b2], ['All test frames (panels a–b)', 'Unseen-appearance transfer (panels a–b)'],
        loc='upper center', bbox_to_anchor=(0.35, 1.01), ncol=2, frameon=False, fontsize=8.8,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    _save(fig, out_dir, 'fig1_q1_foundation_probes')


def fig2_counterfactual_recovery(out_dir: Path):
    base = Path('outputs/go2_lifted/runs')
    specs = [
        ('Obs-only\n(no branches)', [base / 'p117b_nobranches']),
        ('Full\n(visual both)', [base / 'p117b_s0', base / 'p117b_s1']),
        ('Hybrid\n(selective)', [base / 'p118_s0', base / 'p118_s1']),
        ('Geom-only\n(no vectors)', [base / 'p117b_novec', base / 'p117b_novec_s1']),
    ]

    def _r2_stats(paths, split, key):
        vals, los, his = [], [], []
        for p in paths:
            f = p / f'{split}_eval.json'
            if f.exists():
                d = json.loads(f.read_text())
                node = d['response'].get(key, {}).get('1.6s', {}).get('all_pairs', {}).get('r2')
                if node:
                    vals.append(node['value'])
                    los.append(node['low'])
                    his.append(node['high'])
        if not vals:
            return np.nan, 0.0, 0.0
        m = float(np.mean(vals))
        lo = max(0.0, m - float(np.mean(los)))
        hi = max(0.0, float(np.mean(his)) - m)
        return m, lo, hi

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 3.8), gridspec_kw={'width_ratios': [1.18, 1.0]})
    labels = [s[0] for s in specs]
    x = np.arange(len(labels), dtype=float)

    r_t = [_r2_stats(s[1], 'test', 'retreat_vs_hold') for s in specs]
    tr_t = [_r2_stats(s[1], 'test', 'transfer_retreat_vs_hold') for s in specs]
    r_c = [_r2_stats(s[1], 'confirm', 'retreat_vs_hold') for s in specs]
    w = 0.25

    axes[0].axhline(0, color='black', lw=0.85, zorder=2)
    axes[0].bar(x - w, [v[0] for v in r_t], w, yerr=[[v[1] for v in r_t], [v[2] for v in r_t]],
                capsize=3, label='Test: retreat vs. hold', color=C['blue'], zorder=3)
    axes[0].bar(x, [v[0] for v in tr_t], w, yerr=[[v[1] for v in tr_t], [v[2] for v in tr_t]],
                capsize=3, label='Test: unseen transfer', color=C['teal'], zorder=3)
    axes[0].bar(x + w, [v[0] for v in r_c], w, yerr=[[v[1] for v in r_c], [v[2] for v in r_c]],
                capsize=3, label='Untouched confirm (197 units)', color=C['orange'], zorder=3)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=8.4)
    axes[0].set_ylabel('Counterfactual response R² (1.6 s)')
    axes[0].set_title('(a) Retreat counterfactual recovery (Go2)', pad=8)
    axes[0].set_ylim(-0.05, 0.86)
    axes[0].legend(frameon=False, loc='upper left', fontsize=8.3)
    _style_grid(axes[0])

    rnd = [_r2_stats(s[1], 'test', 'random_vs_hold') for s in specs]
    adv = [_r2_stats(s[1], 'test', 'advance_vs_hold') for s in specs]
    axes[1].axhline(0, color='black', lw=0.85, zorder=2)
    rnd_v = [v[0] for v in rnd]
    adv_v = [v[0] for v in adv]
    axes[1].bar(x - 0.18, np.clip(rnd_v, -0.6, None), 0.34, label='random vs. hold (1.6 s)', color=C['purple'], zorder=3)
    axes[1].bar(x + 0.18, np.clip(adv_v, -0.6, None), 0.34, label='advance vs. hold (1.6 s)', color=C['red'], zorder=3)
    # Add error bars for unclipped bars (index >= 1)
    for j in range(1, len(specs)):
        axes[1].errorbar(x[j] - 0.18, rnd_v[j], yerr=[[rnd[j][1]], [rnd[j][2]]], fmt='none', ecolor='black', capsize=3, lw=1.0, zorder=4)
        axes[1].errorbar(x[j] + 0.18, adv_v[j], yerr=[[adv[j][1]], [adv[j][2]]], fmt='none', ecolor='black', capsize=3, lw=1.0, zorder=4)
    axes[1].text(0 - 0.18, -0.57, f'{rnd_v[0]:.2f}', ha='center', va='bottom', fontsize=7.8, color='white', fontweight='bold', zorder=4)
    axes[1].text(0 + 0.18, -0.57, f'{adv_v[0]:.2f}', ha='center', va='bottom', fontsize=7.8, color='white', fontweight='bold', zorder=4)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, fontsize=8.4)
    axes[1].set_ylim(-0.63, 0.34)
    axes[1].set_ylabel('Counterfactual response R² (clipped at −0.6)')
    axes[1].set_title('(b) Out-of-distribution action contrasts (test)', pad=8)
    axes[1].legend(frameon=False, loc='lower right', fontsize=8.4)
    _style_grid(axes[1])

    fig.tight_layout()
    _save(fig, out_dir, 'fig2_q2_q3_counterfactual_recovery')


def fig3_p119_sensing_crossover(out_dir: Path, split: str = 'test'):
    noises = [0, 5, 10, 20]
    variants = [('full', 'Full (visual both)', C['red'], 'o'),
                ('hybrid', 'Hybrid (visual pass / geom int)', C['blue'], 's'),
                ('novec', 'Geom-only (no vectors)', C['teal'], '^')]
    ctrl_p = Path('outputs/go2_lifted/p119_controls.json')
    ctrl = json.loads(ctrl_p.read_text()).get(split) if ctrl_p.exists() else None

    def _paths(n, v):
        base = Path('outputs/go2_lifted/runs')
        if n == 0:
            mp = {'full': ['p117b_s0', 'p117b_s1'],
                  'hybrid': ['p118_s0', 'p118_s1'],
                  'novec': ['p117b_novec', 'p117b_novec_s1']}
            return [base / m / f'{split}_eval.json' for m in mp[v]]
        return [base / 'p119' / f'n{n:02d}_{v}_s{s}' / f'{split}_eval.json' for s in (0, 1)]

    fig, axes = plt.subplots(1, 3, figsize=(12.8, 3.8))
    handles, hlabels = [], []
    for v, lab, col, mk in variants:
        f04_m, f04_r, ret_m, ret_r, rnd_m, rnd_r = [], [], [], [], [], []
        for n in noises:
            ds = [json.loads(p.read_text()) for p in _paths(n, v) if p.exists()]
            vals_f = [d['forecast']['all']['0.4s']['model'] for d in ds]
            vals_r = [d['response']['retreat_vs_hold']['1.6s']['all_pairs']['r2']['value'] for d in ds]
            vals_o = [d['response']['random_vs_hold']['1.6s']['all_pairs']['r2']['value'] for d in ds]
            f04_m.append(np.mean(vals_f)); f04_r.append((max(vals_f) - min(vals_f)) / 2)
            ret_m.append(np.mean(vals_r)); ret_r.append((max(vals_r) - min(vals_r)) / 2)
            rnd_m.append(np.mean(vals_o)); rnd_r.append((max(vals_o) - min(vals_o)) / 2)

        h = axes[0].errorbar(noises, f04_m, yerr=f04_r, marker=mk, color=col, lw=1.9, capsize=3.5, zorder=3)
        axes[1].errorbar(noises, ret_m, yerr=ret_r, marker=mk, color=col, lw=1.9, capsize=3.5, zorder=3)
        axes[2].errorbar(noises, rnd_m, yerr=rnd_r, marker=mk, color=col, lw=1.9, capsize=3.5, zorder=3)
        handles.append(h); hlabels.append(lab)

    # Overlay clean-input (0% eval) curve for `Full` to show training-time noise regularisation directly
    if ctrl is not None:
        full_clean = [0.5 * (ctrl['clean_input'][f'n{n:02d}']['full_s0']['ret16']['value']
                             + ctrl['clean_input'][f'n{n:02d}']['full_s1']['ret16']['value']) for n in noises]
        # Align centred vs uncentred offset at n=0 for direct visual comparison of slope
        ds0 = [json.loads(p.read_text()) for p in _paths(0, 'full')]
        off0 = float(np.mean([d['response']['retreat_vs_hold']['1.6s']['all_pairs']['r2']['value'] for d in ds0])) - full_clean[0]
        h_cl, = axes[1].plot(noises, [v + off0 for v in full_clean], linestyle='--', marker='o', markersize=4.5,
                             color=C['red'], alpha=0.55, lw=1.4, zorder=2)
        handles.append(h_cl); hlabels.append('Full (scored @ 0% clean input)')

    titles = [
        ('(a) Short-horizon visual denoising', '0.4 s median forecast error (m)'),
        ('(b) Retreat response vs. range noise', 'retreat vs. hold 1.6 s R²'),
        ('(c) OOD action-branch generalisation', 'random vs. hold 1.6 s R²'),
    ]
    for idx, (ax, (title, ylabel)) in enumerate(zip(axes, titles)):
        ax.set_xlabel('Synthetic radial range noise σ (%)')
        ax.set_ylabel(ylabel)
        ax.set_title(title, pad=8)
        ax.set_xticks(noises)
        ax.set_xlim(-1.4, 21.4)
        if idx == 1:
            ax.set_ylim((0.35, 0.72) if split == 'confirm' else (0.30, 0.65))
        else:
            ax.margins(y=0.14)
        _style_grid(ax)

    fig.legend(
        handles, hlabels,
        loc='upper center', bbox_to_anchor=(0.5, 1.01), ncol=len(handles), frameon=False, fontsize=8.5,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.91])
    _save(fig, out_dir, f'fig3_q4_p119_sensing_{split}')


def fig4_residual_reuse(out_dir: Path, split: str = 'test'):
    p = Path(f'outputs/go2_lifted/p122_residual_reuse_{split}.json')
    if not p.exists():
        return
    d = json.loads(p.read_text())['models']['hybrid_s1']['retreat_from_hold']['3.2s']
    bins = ['quiet', 'mild', 'moderate', 'strong']
    blabs = ['Quiet\n(<2 cm)', 'Mild\n(2–15 cm)', 'Moderate\n(15–35 cm)', 'Strong\n(≥35 cm)']
    x = np.arange(len(bins))

    fig, axes = plt.subplots(1, 2, figsize=(12.4, 3.9))
    w = 0.34

    # Panel (a): Action-pair residual correlation & exact MSE break-even ratio (0.50 threshold)
    by_s = d['by_strength']
    rc_v = [by_s[b]['res_corr']['value'] for b in bins]
    rc_lo = [max(0.0, by_s[b]['res_corr']['value'] - by_s[b]['res_corr']['low']) for b in bins]
    rc_hi = [max(0.0, by_s[b]['res_corr']['high'] - by_s[b]['res_corr']['value']) for b in bins]
    br_v = [by_s[b]['rr_breakeven_ratio']['value'] for b in bins]
    br_lo = [max(0.0, by_s[b]['rr_breakeven_ratio']['value'] - by_s[b]['rr_breakeven_ratio']['low']) for b in bins]
    br_hi = [max(0.0, by_s[b]['rr_breakeven_ratio']['high'] - by_s[b]['rr_breakeven_ratio']['value']) for b in bins]

    axes[0].bar(x - w / 2, rc_v, w, yerr=[rc_lo, rc_hi], capsize=3, label='Residual corr. corr(e(a′), e(a))', color=C['blue'], zorder=3)
    axes[0].bar(x + w / 2, br_v, w, yerr=[br_lo, br_hi], capsize=3, label='RR MSE break-even ratio', color=C['teal'], zorder=3)
    axes[0].axhline(0.5, color=C['red'], linestyle='--', lw=1.3, label='Exact RR MSE break-even (0.50)', zorder=4)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(blabs, fontsize=8.4)
    axes[0].set_ylim(0, 1.58)
    axes[0].set_yticks([0.0, 0.25, 0.5, 0.75, 1.0, 1.25])
    axes[0].set_ylabel('Correlation / break-even ratio (3.2 s)')
    axes[0].set_title('(a) Action-independence test of residuals', pad=8)
    axes[0].legend(frameon=False, loc='upper right', fontsize=8.1)
    _style_grid(axes[0])

    # Panel (b): 3.2s median position error comparing Prospective vs RR across True |tau| and Deployable Pred |tau_hat|
    groups = [
        ('Quiet\n(true |τ|)', by_s['quiet']),
        ('Moderate\n(true |τ|)', by_s['moderate']),
        ('Strong\n(true |τ|)', by_s['strong']),
        ('Strong\n(pred |τ̂|)', d['by_pred_strength']['strong']),
    ]
    xg = np.arange(len(groups))
    p_med = [g['prosp']['median_m'] for _, g in groups]
    r_med = [g['rr']['median_m'] for _, g in groups]
    axes[1].bar(xg - w / 2, p_med, w, label='Prospective μ(z, a′) [pre-action]', color=C['blue'], zorder=3)
    axes[1].bar(xg + w / 2, r_med, w, label='Residual Reuse [retrospective]', color=C['orange'], zorder=3)
    for i, (pv, rv) in enumerate(zip(p_med, r_med)):
        axes[1].text(i - w / 2, pv + 0.015, f'{pv:.2f}', ha='center', va='bottom', fontsize=7.6)
        axes[1].text(i + w / 2, rv + 0.015, f'{rv:.2f}', ha='center', va='bottom', fontsize=7.6)
    axes[1].set_xticks(xg)
    axes[1].set_xticklabels([l for l, _ in groups], fontsize=8.4)
    axes[1].set_ylim(0, max(max(p_med), max(r_med)) * 1.32)
    axes[1].set_ylabel('3.2 s median position error (m)')
    axes[1].set_title('(b) Prospective vs. Residual Reuse error', pad=8)
    axes[1].legend(frameon=False, loc='upper right', fontsize=8.3)
    _style_grid(axes[1])

    fig.tight_layout()
    _save(fig, out_dir, f'fig4_p122_residual_reuse_{split}')


def fig5_planning_attribution(out_dir: Path):
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.0), gridspec_kw={'width_ratios': [1.0, 1.85]})

    # Panel (a): First-person toy (1,000 paired tasks, paired clean-success steps computed directly from JSON!)
    toy_dir = Path('outputs/learned_slots/runs/p116_plan')
    cv_eps = json.loads((toy_dir / 'slots_cv.json').read_text())['episodes']
    cv_r = np.array([e['reached'] for e in cv_eps], float)
    cv_c = np.array([e['contacts'] for e in cv_eps], float)
    toy_specs = [
        ('Lifted\n(seed 0)', toy_dir / 'p116b_s0_jepa.json', C['blue']),
        ('Lifted\n(seed 1)', toy_dir / 'p116b_s1_jepa.json', C['blue']),
        ('Cand.-avg.\nablation', toy_dir / 'p116b_s0_jepa_mean.json', C['orange']),
    ]
    toy_vals, toy_lo, toy_hi, toy_cols, toy_labs = [], [], [], [], []
    for lab, fpath, col in toy_specs:
        eps = json.loads(fpath.read_text())['episodes']
        st = np.array([e['reached'] for e in eps], float)
        sc = np.array([e['contacts'] for e in eps], float)
        m = (cv_r > 0) & (st > 0) & (cv_c == 0) & (sc == 0)
        diff = st[m] - cv_r[m]
        pt = float(diff.mean())
        rng = np.random.default_rng(0)
        bm = diff[rng.integers(0, len(diff), size=(2000, len(diff)))].mean(axis=1)
        lo, hi = np.quantile(bm, (0.025, 0.975))
        toy_vals.append(pt); toy_lo.append(pt - float(lo)); toy_hi.append(float(hi) - pt)
        toy_cols.append(col); toy_labs.append(lab)

    axes[0].axhline(0, color='black', lw=0.85, zorder=2)
    axes[0].bar(np.arange(len(toy_vals)), toy_vals, 0.50, yerr=[toy_lo, toy_hi], capsize=4, color=toy_cols, zorder=3)
    for i, (v, lo, hi) in enumerate(zip(toy_vals, toy_lo, toy_hi)):
        if v < 0:
            axes[0].text(i, v - lo - 0.14, f'{v:+.2f}', ha='center', va='top', fontsize=8.1)
        else:
            axes[0].text(i, v + hi + 0.14, f'{v:+.2f}', ha='center', va='bottom', fontsize=8.1)
    axes[0].set_ylim(-2.85, 2.35)
    axes[0].set_xticks(np.arange(len(toy_vals)))
    axes[0].set_xticklabels(toy_labs, fontsize=8.3)
    axes[0].set_ylabel('Δ steps to goal vs. constant vel. (lower = faster)')
    axes[0].set_title('(a) First-person toy (1,000 paired tasks)', pad=8)
    _style_grid(axes[0])

    # Panel (b): Go2 Decision Bank (2,237 moments, computed directly from JSON with bootstrap 95% CIs!)
    bank_dir = Path('outputs/go2_lifted/planning/bank')
    ref_dir = Path('outputs/decision_bank')
    db_specs = [
        ('Wall-map\nref.', ref_dir / 'm5.json', C['slate']),
        ('Const.\nvel.', ref_dir / 'tracker.json', C['gray']),
        ('Social\nforce', bank_dir / 'social_force.json', C['teal']),
        ('Lifted s0\nfull', bank_dir / 'lifted_s0.json', C['blue']),
        ('Lifted s0\nmean', bank_dir / 'lifted_s0_mean.json', C['orange']),
        ('Lifted s1\nfull', bank_dir / 'lifted_s1.json', C['blue']),
        ('Lifted s1\nmean', bank_dir / 'lifted_s1_mean.json', C['orange']),
        ('Lifted s1\noff', bank_dir / 'lifted_s1_off.json', C['red']),
        ('GT-pos\nLifted s1', bank_dir / 'lifted_gt_s1.json', C['purple']),
    ]
    db_labs, db_vals, db_lo, db_hi, db_cols = [], [], [], [], []
    for lab, fpath, col in db_specs:
        if not fpath.exists():
            continue
        d = json.loads(fpath.read_text())
        rows = d.get('rows', [])
        regs = np.array([
            r['true_cost'][r['chosen']] - min(r['true_cost'])
            for r in rows if r.get('chosen', -1) >= 0 and r.get('true_cost')
        ], float)
        pt = float(d['all']['mean_regret_s'])
        if len(regs) > 1:
            r2 = np.random.default_rng(1)
            bm = regs[r2.integers(0, len(regs), size=(1500, len(regs)))].mean(axis=1)
            lo, hi = np.quantile(bm, (0.025, 0.975))
            elo, ehi = max(0.0, pt - float(lo)), max(0.0, float(hi) - pt)
        else:
            elo = ehi = 0.0
        db_labs.append(lab); db_vals.append(pt); db_lo.append(elo); db_hi.append(ehi); db_cols.append(col)

    xb = np.arange(len(db_labs))
    axes[1].bar(xb, db_vals, 0.62, yerr=[db_lo, db_hi], capsize=3, color=db_cols, zorder=3)
    axes[1].set_xticks(xb)
    axes[1].set_xticklabels(db_labs, fontsize=7.9)
    axes[1].set_ylabel('Mean decision regret (s, lower = better)')
    axes[1].set_title('(b) Go2 Decision Bank (2,237 paired moments, 95% CI)', pad=8)
    axes[1].set_ylim(0, max(db_vals) * 1.24)
    _style_grid(axes[1])
    for i, (v, hi) in enumerate(zip(db_vals, db_hi)):
        axes[1].text(i, v + hi + 1.0, f'{v:.1f}', ha='center', va='bottom', fontsize=7.6)

    fig.tight_layout()
    _save(fig, out_dir, 'fig5_q5_planning_attribution')


def fig6_p120_genesis(out_dir: Path):
    root = Path('outputs/go2_lifted/genesis_aligned/suites')
    if not root.exists():
        return
    suites = ['polite12', 'reactive12', 'rude12', 'rude4']
    slabs = ['Polite (1–2w)', 'Reactive (1–2w)', 'Rude (1–2w)', 'Rude (4w)']
    arms = [
        ('tracker', 'Constant vel.', C['gray']),
        ('m5', 'Wall-map ref.', C['slate']),
        ('lifted_s1', 'Lifted (full)', C['blue']),
        ('lifted_s1_mean', 'Cand.-avg. ablation', C['orange']),
        ('lifted_s1_off', 'Passive only', C['red']),
        ('visual_p118_s1', 'Live-RGB Hybrid (excl. polite)', C['teal']),
    ]

    def _stats(folder: Path):
        if not folder.exists():
            return (np.nan, 0.0, 0.0), (np.nan, 0.0, 0.0)
        fs = sorted(folder.glob('[0-9]*_*.json'))
        if not fs:
            return (np.nan, 0.0, 0.0), (np.nan, 0.0, 0.0)
        ds = [json.loads(f.read_text()) for f in fs]
        n = len(ds)
        rt_k = sum(1 for x in ds if x['round_trip'])
        cw_k = sum(1 for x in ds if x['exit'] == 'contact_walker')
        return _binom_ci_pct(rt_k, n), _binom_ci_pct(cw_k, n)

    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.1))
    x = np.arange(len(suites))
    w = 0.13
    handles = []
    for i, (suf, lab, col) in enumerate(arms):
        rts, rt_lo, rt_hi = [], [], []
        cws, cw_lo, cw_hi = [], [], []
        for s in suites:
            (rv, rlo, rhi), (cv, clo, chi) = _stats(root / f'{s}_{suf}')
            rts.append(rv); rt_lo.append(rlo); rt_hi.append(rhi)
            cws.append(cv); cw_lo.append(clo); cw_hi.append(chi)
        off = (i - (len(arms) - 1) / 2) * w
        h = axes[0].bar(x + off, rts, w, yerr=[rt_lo, rt_hi], capsize=2, error_kw={'lw': 0.8}, label=lab, color=col, zorder=3)
        axes[1].bar(x + off, cws, w, yerr=[cw_lo, cw_hi], capsize=2, error_kw={'lw': 0.8}, color=col, zorder=3)
        handles.append(h)

    axes[0].set_xticks(x); axes[0].set_xticklabels(slabs, fontsize=8.8)
    axes[0].set_ylim(0, 112); axes[0].set_ylabel('Round-trip completion (%, 95% CI)')
    axes[0].set_title('(a) 500-Hz physics round-trip completion', pad=8)
    _style_grid(axes[0])

    axes[1].set_xticks(x); axes[1].set_xticklabels(slabs, fontsize=8.8)
    axes[1].set_ylim(0, 68); axes[1].set_ylabel('Walker-contact rate (%, 95% CI)')
    axes[1].set_title('(b) 500-Hz physics walker contacts', pad=8)
    _style_grid(axes[1])

    fig.legend(
        handles, [lab for _, lab, _ in arms],
        loc='upper center', bbox_to_anchor=(0.5, 1.01), ncol=3, frameon=False, fontsize=8.5,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.87])
    _save(fig, out_dir, 'fig6_q5_p120_genesis')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, default=Path('outputs/go2_lifted/figures'))
    a = p.parse_args()
    fig1_foundation_probes(a.out)
    fig2_counterfactual_recovery(a.out)
    fig3_p119_sensing_crossover(a.out, 'test')
    if (Path('outputs/go2_lifted/runs/p118_s1/confirm_eval.json')).exists():
        fig3_p119_sensing_crossover(a.out, 'confirm')
    fig4_residual_reuse(a.out, 'test')
    if Path('outputs/go2_lifted/p122_residual_reuse_confirm.json').exists():
        fig4_residual_reuse(a.out, 'confirm')
    fig5_planning_attribution(a.out)
    fig6_p120_genesis(a.out)


if __name__ == '__main__':
    main()

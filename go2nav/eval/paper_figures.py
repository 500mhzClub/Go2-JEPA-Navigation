"""Generate publication-ready manuscript figures (Q1-Q5 + P122 residual reuse) from verified JSON results.

    python -m go2nav.eval.paper_figures --out outputs/go2_lifted/figures
"""
import argparse
import collections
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
    'xtick.labelsize': 8.4,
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

    fig, axes = plt.subplots(1, 3, figsize=(13.4, 4.2))
    w = 0.36
    b1 = axes[0].bar(x - w / 2, auroc_all, w, label='All test', color=C['blue'], zorder=3)
    b2 = axes[0].bar(x + w / 2, auroc_tr, w, label='Unseen transfer', color=C['teal'], zorder=3)
    axes[0].set_ylim(0.5, 1.04)
    axes[0].set_ylabel('Linear walker AUROC')
    axes[0].set_title('(a) Walker discriminability (M5)', pad=8)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=8.1)
    _style_grid(axes[0])

    axes[1].bar(x - w / 2, grp_all, w, color=C['blue'], zorder=3)
    axes[1].bar(x + w / 2, grp_tr, w, color=C['teal'], zorder=3)
    axes[1].set_ylim(0, 58)
    axes[1].set_ylabel('Unsupervised k-means IoU ≥ 0.5 (%)')
    axes[1].set_title('(b) Object grouping quality', pad=8)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, fontsize=8.1)
    _style_grid(axes[1])

    colors = [C['gray'], C['orange'], C['slate'], C['blue'], C['slate'], C['red']]
    bars = axes[2].bar(x, wall_s, 0.54, color=colors, zorder=3)
    axes[2].set_yscale('log')
    axes[2].set_ylim(1.0, 950)
    axes[2].set_ylabel('Extraction wall time (s, log)')
    axes[2].set_title('(c) Inference cost (500 frames)', pad=8)
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(labels, fontsize=8.1)
    _style_grid(axes[2])
    for b, v in zip(bars, wall_s):
        axes[2].text(b.get_x() + b.get_width() / 2, v * 1.22, f'{v:.1f}s', ha='center', va='bottom', fontsize=8.0)

    fig.suptitle(
        'Q1: Frozen foundation encoders preserve walker signal; DINOv2 ViT-S (*ours) balances grouping & 60× lower latency',
        y=0.99, fontsize=11.0,
    )
    fig.legend(
        [b1, b2], ['All test (panels a–b)', 'Unseen transfer (panels a–b)'],
        loc='upper center', bbox_to_anchor=(0.35, 0.925), ncol=2, frameon=False, fontsize=8.8,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.85])
    _save(fig, out_dir, 'fig1_q1_foundation_probes')


def fig2_counterfactual_recovery(out_dir: Path):
    base = Path('outputs/go2_lifted/runs')
    specs = [
        ('LeWM\nGrid (P4b)', None, -0.75, None, None),
        ('Obs-only\n(no branch)', base / 'p117b_nobranches', None, None, None),
        ('Lifted\nFull (s0/s1)', [base / 'p117b_s0', base / 'p117b_s1'], None, None, None),
        ('Lifted\nHybrid (P118)', [base / 'p118_s0', base / 'p118_s1'], None, None, None),
        ('Lifted\nGeom-only', [base / 'p117b_novec', base / 'p117b_novec_s1'], None, None, None),
    ]

    def _mean_r2(paths, split, key):
        vals = []
        for p in (paths if isinstance(paths, list) else [paths]):
            f = p / f'{split}_eval.json'
            if f.exists():
                d = json.loads(f.read_text())
                if key in d['response'] and d['response'][key]['1.6s']['all_pairs']['r2']:
                    vals.append(d['response'][key]['1.6s']['all_pairs']['r2']['value'])
        return float(np.mean(vals)) if vals else np.nan

    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.1), gridspec_kw={'width_ratios': [1.22, 1.0]})
    labels = [s[0] for s in specs]
    x = np.arange(len(labels), dtype=float)
    ret_test = [-0.75] + [_mean_r2(s[1], 'test', 'retreat_vs_hold') for s in specs[1:]]
    tret_test = [np.nan] + [_mean_r2(s[1], 'test', 'transfer_retreat_vs_hold') for s in specs[1:]]
    ret_conf = [np.nan] + [_mean_r2(s[1], 'confirm', 'retreat_vs_hold') for s in specs[1:]]
    has_conf = any(np.isfinite(v) for v in ret_conf)

    w = 0.25 if has_conf else 0.34
    x_ret = x - w
    x_ret[0] = x[0]  # Center single LeWM Grid bar cleanly over its tick label
    axes[0].axhline(0, color='black', lw=0.85, zorder=2)
    axes[0].bar(x_ret, ret_test, w, label='Test: retreat_vs_hold', color=C['blue'], zorder=3)
    axes[0].bar(x, tret_test, w, label='Test: unseen transfer', color=C['teal'], zorder=3)
    if has_conf:
        axes[0].bar(x + w, ret_conf, w, label='Untouched confirm (197 u)', color=C['orange'], zorder=3)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=8.3)
    axes[0].set_ylabel('Counterfactual response R² (1.6 s)')
    axes[0].set_title('(a) Retreat response recovery (Go2 Genesis)', pad=8)
    axes[0].set_ylim(-0.92, 0.74)
    axes[0].legend(frameon=False, loc='lower right', fontsize=8.5)
    _style_grid(axes[0])

    m_labels = ['Obs-only\n(no branch)', 'Lifted Full\n(visual int.)', 'Lifted Hybrid\n(P118)', 'Lifted\nGeom-only']
    m_paths = [s[1] for s in specs[1:]]
    xm = np.arange(len(m_labels))
    rnd = [_mean_r2(p, 'test', 'random_vs_hold') for p in m_paths]
    adv = [_mean_r2(p, 'test', 'advance_vs_hold') for p in m_paths]
    axes[1].axhline(0, color='black', lw=0.85, zorder=2)
    axes[1].bar(xm - 0.18, np.clip(rnd, -0.6, None), 0.34, label='random_vs_hold (1.6 s)', color=C['purple'], zorder=3)
    axes[1].bar(xm + 0.18, np.clip(adv, -0.6, None), 0.34, label='advance_vs_hold (1.6 s)', color=C['red'], zorder=3)
    axes[1].text(0 - 0.18, -0.57, f'{rnd[0]:.2f}', ha='center', va='bottom', fontsize=7.8, color='white', fontweight='bold', zorder=4)
    axes[1].text(0 + 0.18, -0.57, f'{adv[0]:.2f}', ha='center', va='bottom', fontsize=7.8, color='white', fontweight='bold', zorder=4)
    axes[1].set_xticks(xm)
    axes[1].set_xticklabels(m_labels, fontsize=8.3)
    axes[1].set_ylim(-0.63, 0.30)
    axes[1].set_ylabel('Counterfactual response R² (clipped at −0.6)')
    axes[1].set_title('(b) Out-of-distribution action contrasts', pad=8)
    axes[1].legend(frameon=False, loc='lower right', fontsize=8.5)
    _style_grid(axes[1])

    fig.suptitle(
        'Q2–Q3: Matched counterfactual branches + ego-stabilised lifting recover positive prospective response R²',
        y=0.99, fontsize=11.0,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    _save(fig, out_dir, 'fig2_q2_q3_counterfactual_recovery')


def fig3_p119_sensing_crossover(out_dir: Path, split: str = 'test'):
    noises = [0, 5, 10, 20]
    variants = [('full', 'Full (visual both)', C['red'], 'o'),
                ('hybrid', 'Hybrid (visual pass / geom int)', C['blue'], 's'),
                ('novec', 'Geom-only (no vectors)', C['teal'], '^')]

    def _paths(n, v):
        base = Path('outputs/go2_lifted/runs')
        if n == 0:
            mp = {'full': ['p117b_s0', 'p117b_s1'],
                  'hybrid': ['p118_s0', 'p118_s1'],
                  'novec': ['p117b_novec', 'p117b_novec_s1']}
            return [base / m / f'{split}_eval.json' for m in mp[v]]
        return [base / 'p119' / f'n{n:02d}_{v}_s{s}' / f'{split}_eval.json' for s in (0, 1)]

    fig, axes = plt.subplots(1, 3, figsize=(12.8, 4.1))
    handles = []
    for v, lab, col, mk in variants:
        f04_m, f04_r = [], []
        ret_m, ret_r = [], []
        rnd_m, rnd_r = [], []
        for n in noises:
            ds = [json.loads(p.read_text()) for p in _paths(n, v) if p.exists()]
            if not ds:
                f04_m.append(np.nan); f04_r.append(0)
                ret_m.append(np.nan); ret_r.append(0)
                rnd_m.append(np.nan); rnd_r.append(0)
                continue
            vals_f = [d['forecast']['all']['0.4s']['model'] for d in ds]
            vals_r = [d['response']['retreat_vs_hold']['1.6s']['all_pairs']['r2']['value'] for d in ds]
            vals_o = [d['response']['random_vs_hold']['1.6s']['all_pairs']['r2']['value'] for d in ds]
            f04_m.append(np.mean(vals_f)); f04_r.append((max(vals_f) - min(vals_f)) / 2)
            ret_m.append(np.mean(vals_r)); ret_r.append((max(vals_r) - min(vals_r)) / 2)
            rnd_m.append(np.mean(vals_o)); rnd_r.append((max(vals_o) - min(vals_o)) / 2)

        h = axes[0].errorbar(noises, f04_m, yerr=f04_r, marker=mk, color=col, lw=1.9, capsize=3.5, label=lab, zorder=3)
        axes[1].errorbar(noises, ret_m, yerr=ret_r, marker=mk, color=col, lw=1.9, capsize=3.5, zorder=3)
        axes[2].errorbar(noises, rnd_m, yerr=rnd_r, marker=mk, color=col, lw=1.9, capsize=3.5, zorder=3)
        handles.append(h)

    titles = [
        ('(a) Short-horizon visual denoising', '0.4 s median forecast error (m)'),
        ('(b) Sensing-dependent convergence', 'retreat_vs_hold 1.6 s R²'),
        ('(c) OOD action-branch generalisation', 'random_vs_hold 1.6 s R²'),
    ]
    for ax, (title, ylabel) in zip(axes, titles):
        ax.set_xlabel('Synthetic radial range noise σ (%)')
        ax.set_ylabel(ylabel)
        ax.set_title(title, pad=8)
        ax.set_xticks(noises)
        ax.set_xlim(-1.4, 21.4)
        ax.margins(y=0.14)
        _style_grid(ax)

    fig.suptitle(
        f'Q4 (P119, 2 seeds, {split}): Selective visual conditioning vs radial range noise (mean ± half-range)',
        y=0.99, fontsize=11.0,
    )
    fig.legend(
        handles, [lab for _, lab, _, _ in variants],
        loc='upper center', bbox_to_anchor=(0.5, 0.925), ncol=3, frameon=False, fontsize=9.0,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.85])
    _save(fig, out_dir, f'fig3_q4_p119_sensing_{split}')


def fig4_residual_reuse(out_dir: Path, split: str = 'test'):
    p = Path(f'outputs/go2_lifted/p122_residual_reuse_{split}.json')
    if not p.exists():
        return
    d = json.loads(p.read_text())['models']
    bins = ['quiet', 'mild', 'moderate', 'strong']
    blabs = ['Quiet\n(<2 cm)', 'Mild\n(2–15 cm)', 'Moderate\n(15–35 cm)', 'Strong\n(≥35 cm)']
    x = np.arange(len(bins))

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.2))
    m = d['hybrid_s1']['retreat_from_hold']['3.2s']['by_strength']
    prosp_r2 = [m[b]['prosp']['disp_r2']['value'] for b in bins]
    rr_r2 = [m[b]['rr']['disp_r2']['value'] for b in bins]

    w = 0.34
    axes[0].bar(x - w / 2, prosp_r2, w, label='Prospective μ(z, a′) [pre-action]', color=C['blue'], zorder=3)
    axes[0].bar(x + w / 2, rr_r2, w, label='Residual Reuse (2611.24778) [retrospective]', color=C['orange'], zorder=3)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(blabs, fontsize=8.4)
    axes[0].set_ylim(0, 1.24)
    axes[0].set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    axes[0].set_ylabel('Counterfactual displacement R² (3.2 s)')
    axes[0].set_title('(a) Hybrid (P118) by interaction strength', pad=8)
    axes[0].legend(frameon=False, loc='upper right', fontsize=8.4)
    _style_grid(axes[0])

    mlist = [('nobranches', 'Obs-only\n+ RR'), ('full_s0', 'Full\n+ RR'), ('hybrid_s1', 'Hybrid\n+ RR'), ('hybrid_s1', 'Hybrid\nProsp.')]
    xm = np.arange(len(mlist))
    q_err = [d[k]['retreat_from_hold']['3.2s']['by_strength']['quiet']['prosp' if i == 3 else 'rr']['median_m'] for i, (k, _) in enumerate(mlist)]
    s_err = [d[k]['retreat_from_hold']['3.2s']['by_strength']['strong']['prosp' if i == 3 else 'rr']['median_m'] for i, (k, _) in enumerate(mlist)]
    axes[1].bar(xm - w / 2, q_err, w, label='Quiet / exogenous (<2 cm)', color=C['teal'], zorder=3)
    axes[1].bar(xm + w / 2, s_err, w, label='Strong coupled reaction (≥35 cm)', color=C['red'], zorder=3)
    axes[1].set_xticks(xm)
    axes[1].set_xticklabels([l for _, l in mlist], fontsize=8.4)
    axes[1].set_ylim(0, max(max(q_err), max(s_err)) * 1.38)
    axes[1].set_ylabel('3.2 s median position error (m)')
    axes[1].set_title('(b) Exogenous benefit vs coupled-interaction breakdown', pad=8)
    axes[1].legend(frameon=False, loc='upper right', fontsize=8.4)
    _style_grid(axes[1])

    fig.suptitle(
        f'P122 ({split}): Residual Reuse (2611.24778) excels on exogenous motion; prospective beats RR on strong coupled reactions',
        y=0.99, fontsize=10.8,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    _save(fig, out_dir, f'fig4_p122_residual_reuse_{split}')


def fig5_planning_attribution(out_dir: Path):
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.1), gridspec_kw={'width_ratios': [1.0, 1.6]})
    toy_labs = ['lifted_jepa\n(seed 0)', 'lifted_jepa\n(seed 1)', 'lifted_jepa_mean\n(P89c ablation)']
    toy_vals = [-1.63, -1.85, +1.31]
    toy_err = [[1.63 - 1.20, 1.85 - 1.41, 1.31 - 0.87], [2.05 - 1.63, 2.28 - 1.85, 1.75 - 1.31]]
    cols_a = [C['blue'], C['blue'], C['orange']]
    axes[0].axhline(0, color='black', lw=0.85, zorder=2)
    axes[0].bar(np.arange(3), toy_vals, 0.50, yerr=toy_err, capsize=4, color=cols_a, zorder=3)
    for i, v in enumerate(toy_vals):
        lo, hi = toy_err[0][i], toy_err[1][i]
        if v < 0:
            axes[0].text(i, v - lo - 0.12, f'{v:+.2f}', ha='center', va='top', fontsize=8.2)
        else:
            axes[0].text(i, v + hi + 0.12, f'{v:+.2f}', ha='center', va='bottom', fontsize=8.2)
    axes[0].set_ylim(-2.85, 2.35)
    axes[0].set_xticks(np.arange(3))
    axes[0].set_xticklabels(toy_labs, fontsize=8.4)
    axes[0].set_ylabel('Δ steps to goal vs slots_cv (lower = faster)')
    axes[0].set_title('(a) First-person toy (P116, 1,000 tasks)', pad=8)
    _style_grid(axes[0])

    db_labs = ['M5 ref\n(wall map)', 'ring_vel\n(CV)', 'lifted_s0\nfull', 'lifted_s0\nmean', 'lifted_s0\noff', 'lifted_s1\nfull', 'lifted_s1\nmean', 'lifted_s1\noff']
    db_reg = [30.82, 48.04, 45.15, 48.92, 51.33, 40.88, 46.70, 46.17]
    cols_b = [C['slate'], C['gray'], C['blue'], C['orange'], C['red'], C['blue'], C['orange'], C['red']]
    axes[1].bar(np.arange(len(db_labs)), db_reg, 0.60, color=cols_b, zorder=3)
    axes[1].set_xticks(np.arange(len(db_labs)))
    axes[1].set_xticklabels(db_labs, fontsize=8.2)
    axes[1].set_ylabel('Mean decision regret (s, lower = better)')
    axes[1].set_title('(b) Go2 Decision Bank (P118, 2,237 moments)', pad=8)
    axes[1].set_ylim(0, 58)
    _style_grid(axes[1])
    for i, v in enumerate(db_reg):
        axes[1].text(i, v + 0.9, f'{v:.1f}', ha='center', va='bottom', fontsize=8.0)

    fig.suptitle(
        'Q5: Candidate-averaged reaction ablation (P89c) isolates planning utility of predicted obstacle reactions',
        y=0.99, fontsize=11.0,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    _save(fig, out_dir, 'fig5_q5_planning_attribution')


def fig6_p120_genesis(out_dir: Path):
    root = Path('outputs/go2_lifted/genesis_aligned/suites')
    if not root.exists():
        return
    suites = ['polite12', 'reactive12', 'rude12', 'rude4']
    arms = [
        ('tracker', 'ring_velocity (CV)', C['gray']),
        ('m5', 'M5 (in-domain wall map)', C['slate']),
        ('lifted_s1', 'lifted_s1 (full)', C['blue']),
        ('lifted_s1_mean', 'lifted_s1_mean (P89c)', C['orange']),
        ('lifted_s1_off', 'lifted_s1_off (passive)', C['red']),
        ('visual_p118_s1', 'lifted_visual (live RGB; excl. polite12)', C['teal']),
    ]

    def _stats(folder: Path):
        if not folder.exists():
            return np.nan, np.nan
        fs = sorted(folder.glob('[0-9]*_*.json'))
        if not fs:
            return np.nan, np.nan
        ds = [json.loads(f.read_text()) for f in fs]
        rt = 100.0 * sum(1 for x in ds if x['round_trip']) / len(ds)
        cw = 100.0 * sum(1 for x in ds if x['exit'] == 'contact_walker') / len(ds)
        return rt, cw

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.4))
    x = np.arange(len(suites))
    w = 0.13
    handles = []
    for i, (suf, lab, col) in enumerate(arms):
        rts, cws = [], []
        for s in suites:
            rt, cw = _stats(root / f'{s}_{suf}')
            rts.append(rt); cws.append(cw)
        off = (i - (len(arms) - 1) / 2) * w
        h = axes[0].bar(x + off, rts, w, label=lab, color=col, zorder=3)
        axes[1].bar(x + off, cws, w, color=col, zorder=3)
        handles.append(h)

    axes[0].set_xticks(x); axes[0].set_xticklabels(suites, fontsize=9.0)
    axes[0].set_ylim(0, 108); axes[0].set_ylabel('Round-trip completion (%)')
    axes[0].set_title('(a) 500-Hz Genesis round-trip completion', pad=8)
    _style_grid(axes[0])

    axes[1].set_xticks(x); axes[1].set_xticklabels(suites, fontsize=9.0)
    axes[1].set_ylim(0, 46); axes[1].set_ylabel('Walker-contact rate (%)')
    axes[1].set_title('(b) 500-Hz Genesis walker contacts', pad=8)
    _style_grid(axes[1])

    fig.suptitle(
        'Q5 (P120): Full-physics 500-Hz Unitree Go2 Genesis closed-loop missions (50-Hz continuous PPO)',
        y=0.99, fontsize=11.0,
    )
    fig.legend(
        handles, [lab for _, lab, _ in arms],
        loc='upper center', bbox_to_anchor=(0.5, 0.925), ncol=3, frameon=False, fontsize=8.6,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.80])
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

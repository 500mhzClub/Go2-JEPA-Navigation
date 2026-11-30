"""P117 (Milestone M4, docs/dynamic/PLAN.md): evaluate `LiftedWorldModel` on Go2 Genesis lifted camera slots.

    python -m go2nav.eval.go2_lifted score --world RUN/world.pt --cache-dir outputs/go2_lifted/cache \
        --split val|test --out EVAL.json

Measures (labels read ONLY to choose which bound walker slot to score and to compare against true future walker
positions; never a model input):
1. **Offline Go2 forecast (0.4 s, 1.6 s, 3.2 s):** median Euclidean error (m) of `model`, `model_no_react`,
   `lifted_cv_clamped` (speed capped at 0.45 m/s so single-frame range glitches do not handicap CV), `lifted_cv_raw`,
   `hold`, and `slot_floor`, broken out by `all`, `waiting`, `polite`, `rude`, `reactive`, and `transfer`.
2. **Offline Go2 counterfactual response (`retreat` vs `hold` and `advance` vs `hold` at 1.6 s and 3.2 s):**
   - Response R² with 95% unit-cluster bootstrap CI;
   - Least-squares response slope on reacting walkers (`|true_diff| > 0.05 m`) with 95% unit-cluster bootstrap CI;
   - Far quiet spurious response (`dist > 2.2 m`) and nearby quiet median (`|true_diff| < 0.02 m`, `dist <= 2.2 m`);
   - Broken out across all units and on unseen-appearance `transfer` units.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from go2nav.data.go2_lifted import HISTORY_STEPS, MATCH_M, ROLLOUT_STEPS, STEP_FRAMES
from go2nav.models.lifted_world import LiftedWorldConfig, LiftedWorldModel, from_local, to_local
from go2nav.training.go2_lifted import add_radial_range_noise, causal_history_valid, noise_max_step

HORIZONS = (1, 4, 8)                # 0.4 s, 1.6 s, 3.2 s
CV_MAX_SPEED_M_S = .45              # physical walker max is 0.35 m/s; clamp prevents single-beam outliers crippling CV
MAX_HIST_STEP_M = .25               # purely causal label-free continuity threshold matching training
REACT_M = .05
QUIET_M = .02
FAR_M = 2.2
BATCH = 1024


def load_lifted(world_path, device):
    st = torch.load(world_path, map_location='cpu', weights_only=False)
    model = LiftedWorldModel(LiftedWorldConfig(**st['config'])).to(device)
    model.load_state_dict(st['model'])
    return model.eval()


def _unit_bootstrap_r2_slope(pred, true, units, n_boot=1000, seed=0):
    """Unit-cluster bootstrap 95% CI for R² (over all provided pairs) and slope (over reacting pairs)."""
    pred, true, units = np.asarray(pred, float), np.asarray(true, float), np.asarray(units)
    if len(pred) == 0:
        return dict(r2=None, slope=None, n=0)
    uniq = np.unique(units)
    by_u = [np.flatnonzero(units == u) for u in uniq]

    def calc(p, t):
        ss_res = np.sum((p-t)**2)
        ss_tot = np.sum(t**2)+1e-12
        r2 = float(1.-ss_res/ss_tot)
        slope = float(np.sum(p*t)/ss_tot)
        return r2, slope

    r2_pt, sl_pt = calc(pred, true)
    rng = np.random.default_rng(seed)
    r2_b, sl_b = [], []
    if len(uniq) >= 2:
        for _ in range(n_boot):
            pick = rng.integers(0, len(uniq), len(uniq))
            idx = np.concatenate([by_u[i] for i in pick])
            r, s = calc(pred[idx], true[idx])
            r2_b.append(r), sl_b.append(s)
        r2_lo, r2_hi = np.quantile(r2_b, (.025, .975))
        sl_lo, sl_hi = np.quantile(sl_b, (.025, .975))
    else:
        r2_lo = r2_hi = r2_pt
        sl_lo = sl_hi = sl_pt
    return dict(
        r2=dict(value=round(r2_pt, 4), low=round(float(r2_lo), 4), high=round(float(r2_hi), 4)),
        slope=dict(value=round(sl_pt, 4), low=round(float(sl_lo), 4), high=round(float(sl_hi), 4)),
        n=int(len(pred)),
        n_units=int(len(uniq)),
    )


@torch.no_grad()
def eval_forecast(model, slots_path, device, stride=8, range_noise_frac=0., noise_seed=202):
    d = np.load(slots_path, allow_pickle=False)
    starts = d['starts']
    kinds = d['unit_kinds'].tolist()
    behs = d['unit_behaviours'].tolist()
    vectors = d['vectors']
    pos_clean = d['pos_w']
    valid = d['valid']
    pose = d['pose']
    pos_w = add_radial_range_noise(pos_clean, pose, valid, range_noise_frac, seed=noise_seed)
    max_step = noise_max_step(range_noise_frac, MAX_HIST_STEP_M)
    walkers_xy = d['walkers_xy']
    waiting = d['waiting']
    in_sight = d['in_sight']

    # Collect evaluation windows using clean binding so every noise level scores the exact same paired windows
    wins = []
    hist_span = (HISTORY_STEPS-1)*STEP_FRAMES
    fut_span = ROLLOUT_STEPS*STEP_FRAMES
    for u in range(len(starts)-1):
        a, b = int(starts[u]), int(starts[u+1])
        for t in range(a+hist_span, b-fut_span, stride):
            vis = np.flatnonzero(in_sight[t])
            if not len(vis) or not valid[t].any():
                continue
            pairs = []
            for wk in vis:
                if not np.isfinite(walkers_xy[t, wk]).all():
                    continue
                dk = np.where(valid[t], np.linalg.norm(np.nan_to_num(pos_clean[t])-walkers_xy[t, wk], axis=-1), np.inf)
                k = int(dk.argmin())
                if dk[k] <= MATCH_M:
                    pairs.append((k, int(wk)))
            if pairs:
                wins.append((u, t, pairs))

    if not wins:
        return {}

    hist_off = np.arange(-(HISTORY_STEPS-1), 1)*STEP_FRAMES
    fut_off = np.arange(1, ROLLOUT_STEPS+1)*STEP_FRAMES
    all_off = np.concatenate((hist_off, fut_off))

    rows = []
    for i0 in range(0, len(wins), BATCH):
        chunk = wins[i0:i0+BATCH]
        t0s = np.array([c[1] for c in chunk], np.int64)
        frames = t0s[:, None]+all_off[None]                                         # (B, H+S)
        h_frames = frames[:, :HISTORY_STEPS]
        orig = torch.from_numpy(pose[t0s, :2]).to(device)
        h0 = torch.from_numpy(pose[t0s, 2]).to(device)
        hv = torch.from_numpy(vectors[h_frames]).to(device).float()
        hp_w = torch.from_numpy(np.nan_to_num(pos_w[h_frames], nan=0.)).to(device)
        hval = causal_history_valid(hp_w, torch.from_numpy(valid[h_frames]).to(device), max_step)
        hp_loc = to_local(hp_w, orig[:, None, None], h0[:, None, None])
        rp_loc = to_local(torch.from_numpy(pose[frames, :2]).to(device), orig[:, None], h0[:, None])

        model.interaction_mode = 'normal'
        _, pred_loc = model.rollout(hv, hp_loc, rp_loc, ROLLOUT_STEPS, hist_valid=hval)
        pred_w = from_local(pred_loc, orig[:, None, None], h0[:, None, None]).cpu().numpy()

        model.interaction_mode = 'off'
        _, nr_loc = model.rollout(hv, hp_loc, rp_loc, ROLLOUT_STEPS, hist_valid=hval)
        nr_w = from_local(nr_loc, orig[:, None, None], h0[:, None, None]).cpu().numpy()
        model.interaction_mode = 'normal'

        for b_i, (u, t, pairs) in enumerate(chunk):
            for k, wk in pairs:
                p0 = pos_w[t, k]
                # Fair CV velocity: use t - STEP_FRAMES if valid, else 0; clamp speed for `lifted_cv_clamped`
                if valid[t-STEP_FRAMES, k]:
                    vel_raw = (p0-pos_w[t-STEP_FRAMES, k])/(STEP_FRAMES*.1)
                else:
                    vel_raw = np.zeros(2, np.float32)
                spd = float(np.linalg.norm(vel_raw))
                vel_cl = vel_raw*(min(spd, CV_MAX_SPEED_M_S)/max(spd, 1e-9))
                for h in HORIZONS:
                    tf = t+h*STEP_FRAMES
                    target = walkers_xy[tf, wk]
                    if not np.isfinite(target).all():
                        continue
                    dt_s = h*STEP_FRAMES*.1
                    em = float(np.linalg.norm(pred_w[b_i, h-1, k]-target))
                    enr = float(np.linalg.norm(nr_w[b_i, h-1, k]-target))
                    ecv_c = float(np.linalg.norm(p0+vel_cl*dt_s-target))
                    ecv_r = float(np.linalg.norm(p0+vel_raw*dt_s-target))
                    eh = float(np.linalg.norm(p0-target))
                    ef = float(np.linalg.norm(pos_w[tf, k]-target)) if valid[tf, k] else np.nan
                    rows.append(dict(
                        u=u, h=h, kind=kinds[u], beh=behs[u], waiting=bool(waiting[t, wk]),
                        model=em, model_no_react=enr, lifted_cv_clamped=ecv_c, lifted_cv_raw=ecv_r, hold=eh,
                        slot_floor=ef,
                    ))

    def agg(sub):
        out = {}
        for h in HORIZONS:
            sel = [r for r in sub if r['h'] == h]
            if not sel:
                continue
            key = f'{h*STEP_FRAMES*0.1:.1f}s'
            d_h = dict(count=len(sel))
            for m in ('model', 'model_no_react', 'lifted_cv_clamped', 'lifted_cv_raw', 'hold'):
                d_h[m] = round(float(np.median([r[m] for r in sel])), 4)
            fl = [r['slot_floor'] for r in sel if np.isfinite(r['slot_floor'])]
            d_h['slot_floor'] = round(float(np.median(fl)), 4) if fl else None
            out[key] = d_h
        return out

    return dict(
        all=agg(rows),
        waiting=agg([r for r in rows if r['waiting']]),
        polite=agg([r for r in rows if r['beh'] == 'polite']),
        rude=agg([r for r in rows if r['beh'] == 'rude']),
        reactive=agg([r for r in rows if r['beh'] == 'reactive']),
        transfer=agg([r for r in rows if r['kind'] == 'transfer']),
    )


@torch.no_grad()
def eval_response(model, slots_path, branches_path, device, range_noise_frac=0., noise_seed=202):
    sd = np.load(slots_path, allow_pickle=False)
    bd = np.load(branches_path, allow_pickle=False)
    starts = sd['starts']
    kinds = sd['unit_kinds'].tolist()
    vectors, valid, pose = sd['vectors'], sd['valid'], sd['pose']
    pos_w = add_radial_range_noise(sd['pos_w'], pose, valid, range_noise_frac, seed=noise_seed)
    max_step = noise_max_step(range_noise_frac, MAX_HIST_STEP_M)

    u_idx = bd['unit_idx'].astype(np.int64)
    t0_abs = starts[u_idx]+bd['t0'].astype(np.int64)
    br_rp = bd['robot_poses']                                                       # (M, 4, H+S, 2)
    wb = bd['walkers_branch']                                                       # (M, 4, S, 4, 2)
    wt0 = bd['walkers_t0']                                                          # (M, 4, 2)
    match = bd['slot_match']                                                        # (M, 6)

    m_n = len(t0_abs)
    hist_off = np.arange(-(HISTORY_STEPS-1), 1)*STEP_FRAMES
    pred_all = np.zeros((m_n, 4, ROLLOUT_STEPS, valid.shape[1], 2), np.float32)

    model.interaction_mode = 'normal'
    for i0 in range(0, m_n, BATCH//4):
        sl = slice(i0, min(m_n, i0+BATCH//4))
        b = len(t0_abs[sl])
        t0 = t0_abs[sl]
        h_frames = t0[:, None]+hist_off[None]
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

    def score_contrast(tape_a, tape_b, filter_fn=None):
        out = {}
        for h in (4, 8):                                                            # 1.6 s, 3.2 s
            p_vecs, t_vecs, units_all = [], [], []
            p_react, t_react, u_react = [], [], []
            q_near, q_far = [], []
            for i in range(m_n):
                if filter_fn is not None and not filter_fn(i):
                    continue
                r0 = pose[t0_abs[i], :2]
                for k in range(match.shape[1]):
                    wk = int(match[i, k])
                    if wk < 0 or not valid[t0_abs[i], k]:
                        continue
                    wa, wb_p = wb[i, tape_a, h-1, wk], wb[i, tape_b, h-1, wk]
                    if not (np.isfinite(wa).all() and np.isfinite(wb_p).all()):
                        continue
                    td = wa-wb_p
                    pd = pred_all[i, tape_a, h-1, k]-pred_all[i, tape_b, h-1, k]
                    t_norm, p_norm = float(np.linalg.norm(td)), float(np.linalg.norm(pd))
                    # Min distance between walker and robot across both tapes during horizon
                    r_a = br_rp[i, tape_a, HISTORY_STEPS:HISTORY_STEPS+h]
                    r_b = br_rp[i, tape_b, HISTORY_STEPS:HISTORY_STEPS+h]
                    d_min = min(float(np.linalg.norm(wt0[i, wk]-r0)),
                                float(np.linalg.norm(wb[i, tape_a, :h, wk]-r_a, axis=-1).min()),
                                float(np.linalg.norm(wb[i, tape_b, :h, wk]-r_b, axis=-1).min()))
                    p_vecs.append(pd), t_vecs.append(td), units_all.append(int(u_idx[i]))
                    if t_norm > REACT_M:
                        p_react.append(pd), t_react.append(td), u_react.append(int(u_idx[i]))
                    elif t_norm < QUIET_M:
                        if d_min > FAR_M:
                            q_far.append(p_norm)
                        else:
                            q_near.append(p_norm)
            key = f'{h*STEP_FRAMES*0.1:.1f}s'
            all_stats = _unit_bootstrap_r2_slope(p_vecs, t_vecs, units_all)
            react_stats = _unit_bootstrap_r2_slope(p_react, t_react, u_react)
            out[key] = dict(
                all_pairs=all_stats,
                reacting=react_stats,
                true_react_median_m=round(float(np.median(np.linalg.norm(t_react, axis=-1))), 4) if t_react else None,
                pred_react_median_m=round(float(np.median(np.linalg.norm(p_react, axis=-1))), 4) if p_react else None,
                quiet_near_n=len(q_near),
                quiet_near_median_m=round(float(np.median(q_near)), 4) if q_near else None,
                quiet_far_n=len(q_far),
                quiet_far_median_m=round(float(np.median(q_far)), 4) if q_far else None,
            )
        return out

    is_transfer = lambda i: kinds[int(u_idx[i])] == 'transfer'
    return dict(
        retreat_vs_hold=score_contrast(2, 0),
        advance_vs_hold=score_contrast(1, 0),
        random_vs_hold=score_contrast(3, 0),
        transfer_retreat_vs_hold=score_contrast(2, 0, is_transfer),
        transfer_advance_vs_hold=score_contrast(1, 0, is_transfer),
    )


def score(world_path, cache_dir, split, out, stride=8, range_noise_frac=0.):
    cache_dir, out = Path(cache_dir), Path(out)
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    model = load_lifted(world_path, device)
    slots_path = cache_dir/f'{split}_slots.npz'
    branches_path = cache_dir/f'{split}_branches.npz'
    nseed = {'val': 202, 'test': 303, 'confirm': 404}.get(split, 303)
    report = dict(
        split=split,
        world=str(world_path),
        use_vectors=bool(model.config.use_vectors),
        interaction_geom_only=bool(model.config.interaction_geom_only),
        range_noise_frac=float(range_noise_frac),
        forecast=eval_forecast(model, slots_path, device, stride=stride, range_noise_frac=range_noise_frac,
                               noise_seed=nseed),
        response=eval_response(model, slots_path, branches_path, device, range_noise_frac=range_noise_frac,
                               noise_seed=nseed) if branches_path.exists() else None,
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1)+'\n')
    print(json.dumps(report, indent=1))
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('score')
    s.add_argument('--world', required=True, type=Path)
    s.add_argument('--cache-dir', required=True, type=Path)
    s.add_argument('--split', required=True, choices=('val', 'test', 'confirm'))
    s.add_argument('--out', required=True, type=Path)
    s.add_argument('--stride', type=int, default=8)
    s.add_argument('--range-noise-frac', type=float, default=0.)
    a = p.parse_args()
    score(a.world, a.cache_dir, a.split, a.out, a.stride, a.range_noise_frac)


if __name__ == '__main__':
    main()

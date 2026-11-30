"""P120 statistical CIs & pre-contact optimism diagnostic.

    python -m go2nav.eval.p120_contact_audit stats --out outputs/go2_lifted/p120_stats_cis.json
    python -m go2nav.eval.p120_contact_audit contacts --out outputs/go2_lifted/p120_contact_audit.json

1. `stats`: computes exact 95% bootstrap CIs and paired McNemar / Fisher p-values across all P120 500-Hz Genesis suites
   (280-mission matrix, 100-mission live-RGB lifted_visual vs visual_mean, and 40-mission live-textured stress test).
2. `contacts`: replays every `contact_walker` episode of `lifted_visual` (`reactive12`, `rude12`, `rude4`, 15 episodes)
   and measures at the final planning cycles before contact:
   - whether the colliding walker was matched to a live front-FOV visual slot vs. carried CV fallback,
   - whether the planner predicted a clear pass (`pred_min_clear_m`),
   - whether the interaction head predicted *optimistic yielding* (`pred_min_clear(full) - pred_min_clear(off) > 0`),
   - and what `lifted_visual_mean` (`P89c`) predicted on the exact same pre-contact snapshot.
"""
import argparse
import json
import math
import os
from pathlib import Path
import tempfile
import time

import numpy as np

from go2nav.eval.genesis_missions import ARRIVAL_RADIUS_M, CONTINUOUS_POLICY, POLICY_STEPS_PER_FRAME, _contact_exit
from go2nav.eval.kinematic_missions import FRAMES, placement_for

ROOT = Path('outputs/go2_lifted/genesis_aligned/suites')


def _load_suite(folder: Path):
    return {f.name: json.loads(f.read_text()) for f in sorted(folder.glob('[0-9]*_*.json'))}


def _binom_boot_ci(hits, n, n_boot=4000, seed=0):
    arr = np.zeros(n, dtype=float)
    arr[:hits] = 1.0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = arr[idx].mean(axis=1)
    lo, hi = np.quantile(means, (0.025, 0.975))
    return dict(k=int(hits), n=int(n), pct=round(100.0 * hits / n, 1),
                low_pct=round(100.0 * float(lo), 1), high_pct=round(100.0 * float(hi), 1))


def _exact_mcnemar_p(b, c):
    """Exact two-sided binomial McNemar p-value for discordant pairs (b, c)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    # Sum C(n, i) / 2^n for i=0..k, doubled
    p = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return float(min(1.0, 2.0 * p))


def _paired_binary(a_dict, b_dict, pred_fn, n_boot=4000, seed=0):
    keys = sorted(set(a_dict) & set(b_dict))
    va = np.array([1.0 if pred_fn(a_dict[k]) else 0.0 for k in keys])
    vb = np.array([1.0 if pred_fn(b_dict[k]) else 0.0 for k in keys])
    diff = va - vb
    b_disc = int(((va == 1) & (vb == 0)).sum())
    c_disc = int(((va == 0) & (vb == 1)).sum())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(keys), size=(n_boot, len(keys)))
    d_boot = diff[idx].mean(axis=1)
    lo, hi = np.quantile(d_boot, (0.025, 0.975))
    return dict(
        n=len(keys),
        a_k=int(va.sum()), b_k=int(vb.sum()),
        diff_pp=round(100.0 * float(diff.mean()), 2),
        low_pp=round(100.0 * float(lo), 2),
        high_pp=round(100.0 * float(hi), 2),
        discordant=[b_disc, c_disc],
        mcnemar_p=round(_exact_mcnemar_p(b_disc, c_disc), 4),
    )


def run_stats(out_path: Path):
    def _combine(suites, suffix):
        out = {}
        for s in suites:
            d = _load_suite(ROOT / f'{s}_{suffix}')
            for k, v in d.items():
                out[f'{s}/{k}'] = v
        return out

    suites4 = ('polite12', 'reactive12', 'rude12', 'rude4')
    arms280 = {
        'ring_velocity': _combine(suites4, 'tracker'),
        'm5': _combine(suites4, 'm5'),
        'lifted_s1': _combine(suites4, 'lifted_s1'),
        'lifted_s1_mean': _combine(suites4, 'lifted_s1_mean'),
        'lifted_s1_off': _combine(suites4, 'lifted_s1_off'),
    }
    suites_vis = ('reactive12', 'rude12', 'rude4')
    arms_vis = {
        'lifted_visual': _combine(suites_vis, 'visual_p118_s1'),
        'lifted_visual_mean': _combine(suites_vis, 'visual_p118_s1_mean'),
    }
    arms_tex = {
        'reactive12_visual_grey': _load_suite(ROOT / 'reactive12_visual_p118_s1'),
        'reactive12_visual_textured': _load_suite(ROOT / 'reactive12_visual_p118_s1_textured'),
        'reactive12_tracker': _load_suite(ROOT / 'reactive12_tracker'),
    }

    report = dict(per_arm_280={}, per_suite_280={}, per_arm_vis100={}, paired={})

    for name, d in arms280.items():
        rows = list(d.values())
        n = len(rows)
        report['per_arm_280'][name] = dict(
            rt=_binom_boot_ci(sum(r['round_trip'] for r in rows), n),
            cw=_binom_boot_ci(sum(r['exit'] == 'contact_walker' for r in rows), n),
            wall=_binom_boot_ci(sum(r['exit'] == 'contact_wall' for r in rows), n),
            to=_binom_boot_ci(sum(r['exit'] == 'timeout' for r in rows), n),
        )
    for s in suites4:
        report['per_suite_280'][s] = {}
        for name, suf in (('ring_velocity', 'tracker'), ('m5', 'm5'), ('lifted_s1', 'lifted_s1'),
                          ('lifted_s1_mean', 'lifted_s1_mean'), ('lifted_s1_off', 'lifted_s1_off')):
            rows = list(_load_suite(ROOT / f'{s}_{suf}').values())
            n = len(rows)
            report['per_suite_280'][s][name] = dict(
                rt=_binom_boot_ci(sum(r['round_trip'] for r in rows), n),
                cw=_binom_boot_ci(sum(r['exit'] == 'contact_walker' for r in rows), n),
                to=_binom_boot_ci(sum(r['exit'] == 'timeout' for r in rows), n),
            )

    for name, d in arms_vis.items():
        rows = list(d.values())
        n = len(rows)
        report['per_arm_vis100'][name] = dict(
            rt=_binom_boot_ci(sum(r['round_trip'] for r in rows), n),
            cw=_binom_boot_ci(sum(r['exit'] == 'contact_walker' for r in rows), n),
            to=_binom_boot_ci(sum(r['exit'] == 'timeout' for r in rows), n),
        )

    for label, a, b in (
        ('lifted_s1_vs_mean_280', arms280['lifted_s1'], arms280['lifted_s1_mean']),
        ('lifted_s1_vs_off_280', arms280['lifted_s1'], arms280['lifted_s1_off']),
        ('lifted_s1_vs_cv_280', arms280['lifted_s1'], arms280['ring_velocity']),
        ('lifted_visual_vs_mean_100', arms_vis['lifted_visual'], arms_vis['lifted_visual_mean']),
        ('reactive12_tex_vs_grey_40', arms_tex['reactive12_visual_textured'], arms_tex['reactive12_visual_grey']),
        ('reactive12_tex_vs_cv_40', arms_tex['reactive12_visual_textured'], arms_tex['reactive12_tracker']),
    ):
        report['paired'][label] = dict(
            rt=_paired_binary(a, b, lambda r: r['round_trip']),
            cw=_paired_binary(a, b, lambda r: r['exit'] == 'contact_walker'),
            to=_paired_binary(a, b, lambda r: r['exit'] == 'timeout'),
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=1) + '\n')
    print(f'Saved {out_path}', flush=True)
    for k, v in report['paired'].items():
        print(f'  {k}:')
        for m in ('rt', 'cw', 'to'):
            x = v[m]
            print(f'    {m}: {x["a_k"]} vs {x["b_k"]} / {x["n"]} | diff={x["diff_pp"]:+.2f} pp [{x["low_pp"]:+.2f}, {x["high_pp"]:+.2f}] | McNemar p={x["mcnemar_p"]}')


def _replay_one_episode(row, *, mode='contact'):
    """Replay one Genesis mission and inspect the final plans before contact (`mode='contact'`) or right around
    the closest-approach near-pass (`mode='nearpass'`) using identical full-vs-off reaction queries."""
    import torch
    torch.set_num_threads(int(os.environ.get('GENESIS_TORCH_THREADS', '4')))
    from go2nav.eval.mission import episode_spec
    from go2nav.planning.mission import RoundTripMission
    from go2nav.planning.sampling import Planner
    from go2nav.sim import scene as maze_scene
    from go2nav.sim.dynamics import Dynamics
    from go2nav.sim.kinematic import FRAME_S, Geometry
    from go2nav.sim.session import MissionSession, PhysicalStop, render_primary
    from go2nav.data.go2_lifted import MATCH_M

    spec, episode = episode_spec(row['set'], row['maze'], row['episode'])
    maze_scene.init_genesis(episode['simulation_seed'])
    geometry = Geometry(spec)
    placed = placement_for(row['set'], row['maze'], row['episode'], spec, episode, row['walkers'], row['kind'])
    dynamics = Dynamics(obstacles=placed) if placed else None

    all_plans = []

    with tempfile.TemporaryDirectory(prefix='cw_audit_') as tmp:
        session = MissionSession(spec, Path(tmp), policy_checkpoint=CONTINUOUS_POLICY, dynamics=dynamics,
                                 demo_textures=bool(row.get('demo_textures', False)),
                                 safety='continuous', range_sensor=True, noslip=True)
        session.settle(warm_renderer=True)
        mission = RoundTripMission(episode['beacon_xy_world'], episode['home_se2_world'][:2],
                                   arrival_radius_m=ARRIVAL_RADIUS_M, navigation_frames=FRAMES)
        planner = Planner(geometry, horizon_s=row['horizon_s'], terminal=row['terminal'], seed=0,
                          model=row['model'], cells=True)

        orig_walkers = planner.model.walkers
        orig_choose = planner.choose
        last_call = {}

        def _wrap_walkers(snapshot, xy, yaw, frames, *args, **kwargs):
            res = orig_walkers(snapshot, xy, yaw, frames, *args, **kwargs)
            w_arr = res[0] if isinstance(res, tuple) else res
            last_call['xy'] = np.asarray(xy, np.float32).copy()
            last_call['w_chosen'] = np.asarray(w_arr, np.float32).copy()
            prev_mode = planner.model.interaction_mode
            planner.model.interaction_mode = 'off'
            res_off = orig_walkers(snapshot, xy, yaw, frames, *args, **kwargs)
            planner.model.interaction_mode = prev_mode
            w_off = res_off[0] if isinstance(res_off, tuple) else res_off
            last_call['w_off'] = np.asarray(w_off, np.float32).copy()
            last_call['snapshot'] = snapshot
            return res

        def _wrap_choose(total, terms):
            idx = orig_choose(total, terms)
            if 'xy' in last_call:
                r_now = planner.model.ring_frames[-1]
                c_now = planner.model.cam_frames[-1]
                matched_ring = set()
                r_ok = np.flatnonzero((r_now['id'] >= 0) & np.isfinite(r_now['xy']).all(-1))
                for rk in r_ok:
                    if c_now['valid'].any():
                        dk = np.where(c_now['valid'], np.linalg.norm(c_now['xy'] - r_now['xy'][rk], axis=-1), np.inf)
                        if float(dk.min()) <= MATCH_M:
                            matched_ring.add(int(rk))
                all_plans.append(dict(
                    frame=cur_frame[0],
                    robot_xy=last_call['xy'][idx][:25].copy(),
                    w_full=last_call['w_chosen'][idx][:25].copy(),
                    w_off=last_call['w_off'][idx][:25].copy(),
                    ring_xy=r_now['xy'].copy(),
                    matched_ring=sorted(matched_ring),
                    gt_wxy=last_call['snapshot']['walkers_xy'].copy(),
                    gt_rxy=last_call['snapshot']['xy'].copy(),
                ))
                if mode == 'contact':
                    del all_plans[:-6]
            return idx

        planner.model.walkers = _wrap_walkers
        planner.choose = _wrap_choose

        requested = np.zeros(3, np.float32)
        queue, exit_, frame = [], 'timeout', 0
        cur_frame = [0]
        min_w_dist, min_w_frame, min_w_idx = np.inf, 0, 0
        try:
            while True:
                cur_frame[0] = frame
                xy = session.base_xy.copy()
                yaw = float(session.base_yaw)
                w_xy = np.array([w.xy for w in session.obstacles.walkers], float)
                if len(w_xy):
                    ds_w = np.linalg.norm(w_xy - xy[None], axis=-1)
                    wi = int(ds_w.argmin())
                    if float(ds_w[wi]) < min_w_dist:
                        min_w_dist, min_w_frame, min_w_idx = float(ds_w[wi]), frame, wi
                state = mission.advance(xy, frame=frame, requested=requested)
                if state['terminal'] is not None:
                    exit_ = 'round_trip' if state['terminal'] == 'OBSERVED_ROUND_TRIP_CANDIDATE' else 'timeout'
                    break
                st = session._state()
                pos3 = np.asarray(st['pos'], np.float64).reshape(-1, 3)[0]
                wxyz = np.asarray(st['quat_wxyz'], np.float64).reshape(-1, 4)[0]
                heights = list(session.obstacles.heights)
                scan = session.range_sensor.scan(pos3, wxyz, list(w_xy), heights, frame=frame)
                rgb, _ = render_primary(session.world.robot, session.world.camera)
                planner.model.observe_rgb(frame * FRAME_S, rgb, scan, xy, yaw, geometry)
                if state['hold_required']:
                    requested, queue = np.zeros(3, np.float32), []
                else:
                    if not queue:
                        snapshot = dict(
                            xy=xy.copy(), yaw=yaw, executed=session.last_executed[0].copy(),
                            walkers=list(session.obstacles.walkers), walkers_xy=w_xy.copy(),
                        )
                        tape, _ = planner.plan(snapshot, mission.target())
                        queue = list(tape)
                    requested = np.asarray(queue.pop(0), np.float32)
                for _ in range(POLICY_STEPS_PER_FRAME):
                    session.step(requested)
                frame += 1
        except PhysicalStop as exc:
            exit_ = _contact_exit(session, exc)

        end_rxy = session.base_xy.copy()
        end_wxy = np.array([w.xy for w in session.obstacles.walkers], float)
        if mode == 'contact':
            ref_frame = frame
            col_w = int(np.linalg.norm(end_wxy - end_rxy[None], axis=-1).argmin())
            sel_plans = all_plans[-3:]
        else:
            ref_frame = min_w_frame
            col_w = min_w_idx
            before = [pl for pl in all_plans if pl['frame'] <= min_w_frame]
            sel_plans = before[-3:]

    rec = dict(
        suite=row.get('_suite', ''), mode=mode, maze=row['maze'], episode=row['episode'],
        walkers=row['walkers'], kind=row['kind'], exit=exit_, ref_t_s=round(ref_frame * FRAME_S, 1),
        min_w_dist_m=round(min_w_dist, 3), target_walker=col_w, plans=[],
    )
    for pl in sel_plans:
        gt_w = pl['gt_wxy'][col_w]
        rk_dists = np.linalg.norm(pl['ring_xy'] - gt_w[None], axis=-1)
        rk = int(np.nanargmin(rk_dists)) if np.isfinite(rk_dists).any() else -1
        tracked_err = float(rk_dists[rk]) if rk >= 0 else float('nan')
        vis_matched = (rk in pl['matched_ring']) and tracked_err <= 0.45
        if rk >= 0 and tracked_err <= 0.60 and np.abs(pl['w_full'][:, rk, 0]).max() < 50:
            d_full = float(np.linalg.norm(pl['robot_xy'] - pl['w_full'][:, rk], axis=-1).min())
            d_off = float(np.linalg.norm(pl['robot_xy'] - pl['w_off'][:, rk], axis=-1).min())
            h_idx = min(15, len(pl['w_full']) - 1)
            react_mag = float(np.linalg.norm(pl['w_full'][h_idx, rk] - pl['w_off'][h_idx, rk]))
            optimistic_clear_gain = d_full - d_off
        else:
            d_full = d_off = react_mag = optimistic_clear_gain = float('nan')
        rec['plans'].append(dict(
            dt_before_ref_s=round((ref_frame - pl['frame']) * FRAME_S, 2),
            tracked_err_m=round(tracked_err, 3) if np.isfinite(tracked_err) else None,
            vis_matched=bool(vis_matched),
            pred_min_dist_full_m=round(d_full, 3) if np.isfinite(d_full) else None,
            pred_min_dist_off_m=round(d_off, 3) if np.isfinite(d_off) else None,
            optimistic_clear_gain_m=round(optimistic_clear_gain, 3) if np.isfinite(optimistic_clear_gain) else None,
            react_mag_16s_m=round(react_mag, 3) if np.isfinite(react_mag) else None,
        ))
    return rec


def run_baserate(out_path: Path):
    """Base-rate controls: (a) all 4 contacts of averaged-reaction visual_mean, and (b) 10 safe rude12 near-passes."""
    import subprocess
    import sys

    def _run_list(targets, mode):
        out = []
        for idx, row in enumerate(targets):
            t0 = time.time()
            with tempfile.NamedTemporaryFile(suffix='.json', delete=False) as tf:
                tmp_in = Path(tf.name)
            tmp_out = tmp_in.with_suffix('.out.json')
            tmp_in.write_text(json.dumps(dict(row, _mode=mode)))
            subprocess.run([sys.executable, '-m', 'go2nav.eval.p120_contact_audit', '_one',
                            '--in-json', str(tmp_in), '--out-json', str(tmp_out)], check=True)
            res = json.loads(tmp_out.read_text())
            tmp_in.unlink(missing_ok=True)
            tmp_out.unlink(missing_ok=True)
            out.append(res)
            last_p = res['plans'][-1] if res['plans'] else {}
            print(f'  [{mode} {idx+1}/{len(targets)}] {row["_suite"]} m{row["maze"]}e{row["episode"]}w{row["walkers"]} '
                  f'vis={last_p.get("vis_matched")} opt_gain={last_p.get("optimistic_clear_gain_m")} ({time.time()-t0:.1f}s)', flush=True)
        return out

    # (a) All 4 contacts of visual_mean
    mean_targets = []
    for suite in ('reactive12_visual_p118_s1_mean', 'rude12_visual_p118_s1_mean', 'rude4_visual_p118_s1_mean'):
        for fname, r in _load_suite(ROOT / suite).items():
            if r['exit'] == 'contact_walker':
                r['_suite'] = suite
                mean_targets.append(r)

    # (b) 10 closest-clearance completed round-trips on rude12_visual_p118_s1 (safe rude near-passes!)
    near_rows = []
    for fname, r in _load_suite(ROOT / 'rude12_visual_p118_s1').items():
        if r['round_trip']:
            r['_suite'] = 'rude12_visual_p118_s1'
            near_rows.append(r)
    near_rows.sort(key=lambda r: r['minimum_clearance_m'])
    near_targets = near_rows[:10]

    print(f'Running base-rate controls: {len(mean_targets)} visual_mean contacts + {len(near_targets)} safe rude12 near-passes...', flush=True)
    mean_res = _run_list(mean_targets, 'contact')
    near_res = _run_list(near_targets, 'nearpass')

    def _agg(eps):
        vis_eps = [e for e in eps if any(p['vis_matched'] for p in e['plans'])]
        final_gains = [e['plans'][-1]['optimistic_clear_gain_m'] for e in vis_eps if e['plans'] and e['plans'][-1]['vis_matched'] and e['plans'][-1]['optimistic_clear_gain_m'] is not None]
        mean3_gains = [float(np.mean([p['optimistic_clear_gain_m'] for p in e['plans'] if p['vis_matched'] and p['optimistic_clear_gain_m'] is not None])) for e in vis_eps]
        max3_gains = [float(np.max([p['optimistic_clear_gain_m'] for p in e['plans'] if p['vis_matched'] and p['optimistic_clear_gain_m'] is not None])) for e in vis_eps]
        return dict(
            n=len(eps), n_vis=len(vis_eps),
            n_final_gt2cm=sum(g > 0.02 for g in final_gains),
            n_mean3_gt2cm=sum(g > 0.02 for g in mean3_gains),
            n_max3_gt2cm=sum(g > 0.02 for g in max3_gains),
            median_final_m=round(float(np.median(final_gains)), 3) if final_gains else None,
            median_mean3_m=round(float(np.median(mean3_gains)), 3) if mean3_gains else None,
            median_max3_m=round(float(np.median(max3_gains)), 3) if max3_gains else None,
        )

    report = dict(
        visual_mean_contacts=dict(summary=_agg(mean_res), episodes=mean_res),
        rude12_safe_nearpasses=dict(summary=_agg(near_res), episodes=near_res),
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=1) + '\n')
    print('MEAN CONTACTS SUMMARY:', json.dumps(report['visual_mean_contacts']['summary']), flush=True)
    print('SAFE NEARPASS SUMMARY:', json.dumps(report['rude12_safe_nearpasses']['summary']), flush=True)


def run_contacts(out_path: Path):
    import subprocess
    import sys

    targets = []
    for suite in ('reactive12_visual_p118_s1', 'rude12_visual_p118_s1', 'rude4_visual_p118_s1'):
        d = _load_suite(ROOT / suite)
        for fname, r in d.items():
            if r['exit'] == 'contact_walker':
                r['_suite'] = suite
                r['_file'] = fname
                targets.append(r)

    print(f'Auditing {len(targets)} lifted_visual contact_walker episodes...', flush=True)
    results = []
    for idx, row in enumerate(targets):
        t0 = time.time()
        with tempfile.NamedTemporaryFile(suffix='.json', delete=False) as tf:
            tmp_in = Path(tf.name)
        tmp_out = tmp_in.with_suffix('.out.json')
        tmp_in.write_text(json.dumps(row))
        subprocess.run([sys.executable, '-m', 'go2nav.eval.p120_contact_audit', '_one',
                        '--in-json', str(tmp_in), '--out-json', str(tmp_out)], check=True)
        res = json.loads(tmp_out.read_text())
        tmp_in.unlink(missing_ok=True)
        tmp_out.unlink(missing_ok=True)
        results.append(res)
        last_p = res['plans'][-1] if res['plans'] else {}
        print(f'  [{idx+1}/{len(targets)}] {row["_suite"]} m{row["maze"]}e{row["episode"]}w{row["walkers"]} '
              f't={res["contact_t_s"]}s vis={last_p.get("vis_matched")} '
              f'd_full={last_p.get("pred_min_dist_full_m")} d_off={last_p.get("pred_min_dist_off_m")} '
              f'opt_gain={last_p.get("optimistic_clear_gain_m")} ({time.time()-t0:.1f}s)', flush=True)

    # Aggregate summary
    n_tot = len(results)
    n_vis_any = sum(any(p['vis_matched'] for p in r['plans']) for r in results)
    n_opt_pos = sum(any((p['optimistic_clear_gain_m'] or 0) > 0.02 for p in r['plans']) for r in results)
    n_opt_neg = sum(any((p['optimistic_clear_gain_m'] or 0) < -0.02 for p in r['plans']) for r in results)
    max_gains = [max((p['optimistic_clear_gain_m'] for p in r['plans'] if p['optimistic_clear_gain_m'] is not None), default=None) for r in results]
    valid_gains = [g for g in max_gains if g is not None]
    summary = dict(
        n_contacts=n_tot,
        n_vis_matched_in_last3_plans=n_vis_any,
        n_predicted_optimistic_yield_gt2cm=n_opt_pos,
        n_predicted_closer_lt_neg2cm=n_opt_neg,
        median_max_optimistic_gain_m=round(float(np.median(valid_gains)), 3) if valid_gains else None,
        mean_max_optimistic_gain_m=round(float(np.mean(valid_gains)), 3) if valid_gains else None,
    )
    report = dict(summary=summary, episodes=results)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=1) + '\n')
    print('SUMMARY:', json.dumps(summary, indent=1), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='cmd', required=True)
    s1 = sub.add_parser('stats')
    s1.add_argument('--out', type=Path, default=Path('outputs/go2_lifted/p120_stats_cis.json'))
    s2 = sub.add_parser('contacts')
    s2.add_argument('--out', type=Path, default=Path('outputs/go2_lifted/p120_contact_audit.json'))
    s_br = sub.add_parser('baserate')
    s_br.add_argument('--out', type=Path, default=Path('outputs/go2_lifted/p120_baserate_audit.json'))
    s3 = sub.add_parser('_one')
    s3.add_argument('--in-json', type=Path, required=True)
    s3.add_argument('--out-json', type=Path, required=True)
    a = p.parse_args()
    if a.cmd == 'stats':
        run_stats(a.out)
    elif a.cmd == 'contacts':
        run_contacts(a.out)
    elif a.cmd == 'baserate':
        run_baserate(a.out)
    else:
        row = json.loads(a.in_json.read_text())
        res = _replay_one_episode(row, mode=row.get('_mode', 'contact'))
        a.out_json.write_text(json.dumps(res, indent=1) + '\n')


if __name__ == '__main__':
    main()

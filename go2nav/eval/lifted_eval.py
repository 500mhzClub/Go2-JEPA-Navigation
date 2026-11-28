"""P116 (Option A): offline evaluation of `LiftedWorldModel` on lifted ground-frame episode forecasting and paired
branch response (labels for scoring only; supports both `val` and the frozen held-out `test` split).

    python -m go2nav.eval.lifted_eval score --cache CACHE.npz --branches BRANCHES.npz --world RUN/world.pt [--out FILE.json]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from go2nav.data import reactive_balls as data
from go2nav.eval.first_person_forecast import EVERY, bound_slots
from go2nav.eval.first_person_response import AHEAD, QUIET, REACTS, explained
from go2nav.eval.fp_planning import distance_of, lift
from go2nav.models.lifted_world import LiftedWorldConfig, LiftedWorldModel, from_local, to_local


def load_lifted_world(path, device):
    st = torch.load(path, map_location='cpu', weights_only=False)
    model = LiftedWorldModel(LiftedWorldConfig(**st['config'])).to(device)
    model.load_state_dict(st['model'])
    return model.eval()


@torch.no_grad()
def score(cache_path, branches_path, world_path, device='cuda'):
    device = torch.device(device)
    if device.type == 'cuda':
        torch.cuda.set_per_process_memory_fraction(.35)
    c, b = np.load(cache_path), np.load(branches_path)
    split = str(c['split'])
    ep = c['episodes']
    assert np.array_equal(b['episodes'], ep[:len(b['episodes'])])
    cover = np.load(Path(str(c['features']))/f'lewm_{split}_cover.npy', mmap_mode='r')
    _, lab, br = data.load(str(c['data']), str(c['policy']), split, 't2', mmap=True)
    model = load_lifted_world(world_path, device)
    n_hist = model.config.history

    # --- 1. Episode world-frame forecasting ---
    ag = np.asarray(lab['agent_world'][ep], np.float64)
    hd = np.asarray(lab['heading'][ep], np.float64)
    ob = np.asarray(lab['obstacle_world'][ep], np.float64)
    vis = np.asarray(lab['visible'][ep], np.float32)
    dist = np.asarray(lab['distance'][ep], np.float32)
    live = np.asarray(lab['active'][ep], bool)
    p = c['positions'].astype(np.float64)
    m = c['masses'].astype(np.float64)
    w_lifted = lift(ag[:, :, None], hd[:, :, None], p[..., 0], distance_of(np.log(m+1.)))       # (E, T, K, 2)
    v_t = torch.from_numpy(c['vectors'].astype(np.float32)).to(device)
    w_t = torch.from_numpy(w_lifted.astype(np.float32)).to(device)
    ag_t = torch.from_numpy(ag.astype(np.float32)).to(device)
    hd_t = torch.from_numpy(hd.astype(np.float32)).to(device)

    ways = ('model', 'model_no_react', 'lifted_cv', 'hold', 'slot_floor')
    ep_errs = {w_: {k: [] for k in AHEAD} for w_ in ways}
    ep_near = {w_: {k: [] for k in AHEAD} for w_ in ways}
    near_flag = np.asarray(lab['near'][ep], bool)

    for t0 in range(n_hist-1, v_t.shape[1]-max(AHEAD), EVERY):
        sl = slice(t0-n_hist+1, t0+1)
        orig, h0 = ag_t[:, t0], hd_t[:, t0]
        hp_loc = to_local(w_t[:, sl], orig[:, None, None], h0[:, None, None])
        rp_loc = to_local(ag_t[:, t0-n_hist+1:t0+max(AHEAD)+1], orig[:, None], h0[:, None])
        model.interaction_mode = 'normal'
        _, pred_loc = model.rollout(v_t[:, sl], hp_loc, rp_loc, max(AHEAD))
        pred_w = from_local(pred_loc, orig[:, None, None], h0[:, None, None]).cpu().numpy()
        model.interaction_mode = 'off'
        _, pred_nr = model.rollout(v_t[:, sl], hp_loc, rp_loc, max(AHEAD))
        pred_nr_w = from_local(pred_nr, orig[:, None, None], h0[:, None, None]).cpu().numpy()
        model.interaction_mode = 'normal'

        cov = np.asarray(cover[:len(ep), t0]).reshape(len(ep), cover.shape[2], -1)
        slot = bound_slots(c['assign'][:, t0].astype(int), cov, p.shape[2])
        for o in range(ob.shape[2]):
            e = np.flatnonzero(live[:, o] & (vis[:, t0, o] > .5) & (slot[:, o] >= 0) & (dist[:, t0, o] < 30))
            if not len(e):
                continue
            ks = slot[e, o]
            w0, w1 = w_lifted[e, t0-1, ks], w_lifted[e, t0, ks]
            for k in AHEAD:
                seen = vis[e, t0+k, o] > .5
                if not seen.any():
                    continue
                is_near = near_flag[e, t0+1:t0+k+1, o].any(1)[seen]
                truth_move = ob[e, t0+k, o][seen]-ob[e, t0, o][seen]
                moves = dict(
                    model=pred_w[e, k-1, ks][seen]-w1[seen],
                    model_no_react=pred_nr_w[e, k-1, ks][seen]-w1[seen],
                    lifted_cv=k*(w1[seen]-w0[seen]),
                    hold=np.zeros_like(truth_move),
                    slot_floor=w_lifted[e, t0+k, ks][seen]-w1[seen],
                )
                for wn, mv in moves.items():
                    err = np.linalg.norm(mv-truth_move, axis=-1)
                    ep_errs[wn][k].append(err)
                    if is_near.any():
                        ep_near[wn][k].append(err[is_near])

    forecast_out = {
        'all': {wn: {str(k): float(np.median(np.concatenate(ep_errs[wn][k]))) for k in AHEAD} for wn in ways},
        'near_robot': {wn: {str(k): float(np.median(np.concatenate(ep_near[wn][k]))) if ep_near[wn][k] else None
                            for k in AHEAD} for wn in ways},
    }

    # --- 2. Paired branch response in world frame ---
    t0_b = b['t0'].astype(int)
    e_n, m_n, hist_n, k_n, _ = b['hist_vectors'].shape
    tapes_n = b['branch_actions'].shape[2]
    idx = np.clip(t0_b[:, :, None]-hist_n+1+np.arange(hist_n), 0, None)
    ei = np.arange(e_n)[:, None, None]
    hag, hhd = ag[ei, idx], hd[ei, idx]
    hp_w = lift(hag[..., None, :], hhd[..., None], b['hist_positions'].astype(np.float64)[..., 0],
                distance_of(np.log(b['hist_masses'].astype(np.float64)+1.)))
    bag = np.asarray(br['agent'][ep], np.float64)
    bhd = np.asarray(br['heading'][ep][:, :, :, 1:], np.float64)
    bo_w = np.asarray(br['obstacle'][ep], np.float64)
    bp_w = lift(bag[..., None, :], bhd[..., None], b['branch_positions'].astype(np.float64)[..., 0],
                distance_of(np.log(b['branch_masses'].astype(np.float64)+1.)))
    bvis = b['label_visible'].astype(np.float32)

    orig_b = torch.from_numpy(hag[:, :, -1].astype(np.float32)).to(device)
    h0_b = torch.from_numpy(hhd[:, :, -1].astype(np.float32)).to(device)
    hp_loc_b = to_local(torch.from_numpy(hp_w.astype(np.float32)).to(device), orig_b[:, :, None, None], h0_b[:, :, None, None])
    hr_loc_b = to_local(torch.from_numpy(hag.astype(np.float32)).to(device), orig_b[:, :, None], h0_b[:, :, None])
    br_loc_b = to_local(torch.from_numpy(bag.astype(np.float32)).to(device), orig_b[:, :, None, None], h0_b[:, :, None, None])
    rposes_b = torch.cat((hr_loc_b[:, :, None].expand(-1, -1, tapes_n, -1, -1), br_loc_b), 3)

    flat_hv = torch.from_numpy(b['hist_vectors'].astype(np.float32)).to(device).reshape(e_n*m_n, hist_n, k_n, -1)
    flat_hp = hp_loc_b.reshape(e_n*m_n, hist_n, k_n, 2)
    flat_rp = rposes_b.reshape(e_n*m_n*tapes_n, -1, 2)
    pred_b = np.zeros((e_n*m_n*tapes_n, max(AHEAD), k_n, 2), np.float32)
    for i in range(0, e_n*m_n, 64):
        hv_i = flat_hv[i:i+64].repeat_interleave(tapes_n, 0)
        hp_i = flat_hp[i:i+64].repeat_interleave(tapes_n, 0)
        rp_i = flat_rp[i*tapes_n:(i+len(hv_i)//tapes_n)*tapes_n]
        _, out_loc = model.rollout(hv_i, hp_i, rp_i, max(AHEAD))
        pred_b[i*tapes_n:i*tapes_n+len(out_loc)] = out_loc.cpu().numpy()
    pred_b_loc = torch.from_numpy(pred_b.reshape(e_n, m_n, tapes_n, max(AHEAD), k_n, 2)).to(device)
    pred_b_w = from_local(pred_b_loc, orig_b[:, :, None, None, None], h0_b[:, :, None, None, None]).cpu().numpy()

    pairs = [(x, y) for x in range(tapes_n) for y in range(tapes_n) if x < y]
    rows = []
    for i in range(e_n):
        for mm in range(m_n):
            t = t0_b[i, mm]
            cov = np.asarray(cover[i, t]).reshape(1, cover.shape[2], -1)
            slot = bound_slots(c['assign'][i:i+1, t].astype(int), cov, k_n)[0]
            for o in range(len(slot)):
                if not (live[i, o] and slot[o] >= 0 and vis[i, t, o] > .5 and dist[i, t, o] < 30):
                    continue
                s = slot[o]
                for a, bb in pairs:
                    for k in AHEAD:
                        j = k-1
                        if min(bvis[i, mm, a, a, j, o], bvis[i, mm, bb, bb, j, o]) <= .5:
                            continue
                        true_r = bo_w[i, mm, a, j, o]-bo_w[i, mm, bb, j, o]
                        mod_r = pred_b_w[i, mm, a, j, s]-pred_b_w[i, mm, bb, j, s]
                        flr_r = bp_w[i, mm, a, j, s]-bp_w[i, mm, bb, j, s]
                        da = np.linalg.norm(bo_w[i, mm, a, :k, o]-bag[i, mm, a, :k], axis=-1).min()
                        db = np.linalg.norm(bo_w[i, mm, bb, :k, o]-bag[i, mm, bb, :k], axis=-1).min()
                        rows.append((i, k, np.linalg.norm(true_r), np.linalg.norm(mod_r-true_r),
                                     np.linalg.norm(flr_r-true_r), np.linalg.norm(mod_r), min(da, db)))
    rows = np.array(rows, np.float64)
    rng = np.random.default_rng(0)
    resp_out = {}
    for k in AHEAD:
        at = rows[:, 1] == k
        reacts, quiet = at & (rows[:, 2] > REACTS), at & (rows[:, 2] < QUIET)
        quiet_far = quiet & (rows[:, 6] > 14.)
        resp_out[str(k)] = dict(
            pairs=int(at.sum()), reacting=int(reacts.sum()), quiet=int(quiet.sum()), quiet_far=int(quiet_far.sum()),
            reaction_median=float(np.median(rows[reacts, 2])) if reacts.any() else None,
            model=dict(
                response=explained(rows[:, 3], rows[:, 2], rows[:, 0], reacts, rng),
                quiet_median=float(np.median(rows[quiet, 3])) if quiet.any() else None,
                quiet_far_median=float(np.median(rows[quiet_far, 3])) if quiet_far.any() else None,
                false_response_rate=float(np.mean(rows[quiet, 5] > 1.5)) if quiet.any() else None,
                false_far_rate=float(np.mean(rows[quiet_far, 5] > 1.5)) if quiet_far.any() else None,
                reacting_median=float(np.median(rows[reacts, 3])) if reacts.any() else None,
            ),
            slot_floor=dict(
                response=explained(rows[:, 4], rows[:, 2], rows[:, 0], reacts, rng),
                quiet_median=float(np.median(rows[quiet, 4])) if quiet.any() else None,
            ),
        )
    return dict(split=split, world=str(world_path), forecast=forecast_out, response=resp_out)


def report(out, name=''):
    lines = [f'{name} ({out["split"]}): lifted ground-frame forecast (world move median px at 1 / 4 / 8 steps)']
    for grp in ('all', 'near_robot'):
        parts = []
        for wn, vals in out['forecast'][grp].items():
            s = ' / '.join('n/a' if vals[str(k)] is None else f'{vals[str(k)]:.2f}' for k in AHEAD)
            parts.append(f'{wn} {s}')
        lines.append(f'  {grp:10s}: ' + '; '.join(parts))
    lines.append(f'{name} ({out["split"]}): lifted ground-frame response to plan')
    for k in AHEAD:
        r = out['response'][str(k)]
        m, fl = r['model'], r['slot_floor']
        qf = 'n/a' if m['quiet_far_median'] is None else f'{m["quiet_far_median"]:.2f} px ({m["false_far_rate"]:.1%})'
        lines.append(
            f'  {k} step(s): {r["pairs"]} pairs, {r["reacting"]} reacting (|R| {r["reaction_median"]:.2f} px), '
            f'{r["quiet"]} quiet ({r["quiet_far"]} far>14px) | model R2 {m["response"]["value"]:+.2f} '
            f'[{m["response"]["low"]:+.2f}, {m["response"]["high"]:+.2f}], quiet {m["quiet_median"]:.2f} px, '
            f'quiet_far {qf} | floor R2 {fl["response"]["value"]:+.2f}')
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)
    s = sub.add_parser('score')
    s.add_argument('--cache', required=True)
    s.add_argument('--branches', required=True)
    s.add_argument('--world', required=True)
    s.add_argument('--device', default='cuda')
    s.add_argument('--out', default=None)
    args = parser.parse_args()
    out = score(args.cache, args.branches, args.world, args.device)
    if args.out:
        Path(args.out).write_text(json.dumps(out, indent=1))
    print(report(out, Path(args.world).parent.name))


if __name__ == '__main__':
    main()

"""Pure-latent Counterfactual 360° LiDAR Spatial JEPA (`go2_cf_lidar.py`).

Generates strictly disjoint counterfactual 360° LiDAR branch windows from `Planner.proposals()` on
`lewm_sets_v1` train (`0-1199`) and val (`1200-1299`) layouts, trains `MultiModalSpatialJEPA`
(`use_cam=False, use_lidar=True`) with pure-latent pairwise branch-contrast (`mm_cf_branch_losses`)
mixed 50/50 with real Genesis observational scans, and fits/evaluates a frozen-latent
`Clearance360Readout` on both held-out counterfactual branches and untouched Genesis `TEST`.

**Zero `(x, y)` supervision, zero slots, zero wall-map subtraction inside JEPA training!**
"""
import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor
import copy
import json
import math
import multiprocessing
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

from go2nav.models.mm_spatial_jepa import (
    MultiModalJEPAConfig,
    MultiModalSpatialJEPA,
    mm_cf_branch_losses,
    mm_episode_losses,
    sectorize_lidar,
)
from go2nav.training.go2_mm_jepa import (
    BREACH_RISK_M,
    GAP_CAP_M,
    SOFT_RISK_M,
    Clearance360Readout,
    _auroc,
    _clearance360_targets,
    _valid_window_starts,
    load_mm_jepa,
)
from go2nav.training.go2_spatial_jepa import STEP_FRAMES

KIND_MAP = {'rude': 0, 'reactive': 1, 'polite': 2}
KINDS = ('rude', 'reactive', 'polite')
KIND_P = (0.50, 0.25, 0.25)
TRAIN_LAYOUTS = range(0, 1200)
VAL_LAYOUTS = range(1200, 1300)


def _body_odom(poses: np.ndarray) -> np.ndarray:
    """Convert `(..., T, 3)` world `(x, y, yaw)` poses into `(..., T-1, 3)` body-frame odometry."""
    dx = poses[..., 1:, 0] - poses[..., :-1, 0]
    dy = poses[..., 1:, 1] - poses[..., :-1, 1]
    dyaw = (poses[..., 1:, 2] - poses[..., :-1, 2] + np.pi) % (2.0 * np.pi) - np.pi
    mid = poses[..., :-1, 2] + 0.5 * dyaw
    cm, sm = np.cos(mid), np.sin(mid)
    return np.stack((cm * dx + sm * dy, -sm * dx + cm * dy, dyaw), axis=-1).astype(np.float32)


def _world_min_gap(world) -> float:
    """Exact Planner-aligned continuous minimum walker clearance (`rectangle_gap - RADIUS_M`), 0.0 on contact."""
    from go2nav.sim import kinematic as kin
    from go2nav.sim import obstacles as moving

    if world.contact == 'walker':
        return 0.0
    if not world.walkers:
        return float(GAP_CAP_M)
    wxy = world.walkers_xy()
    gaps = kin.rectangle_gap(wxy[None, :, :], world.xy[None, None, :], np.array([[world.yaw]]))[0] - moving.RADIUS_M
    return float(np.clip(gaps.min(), 0.0, GAP_CAP_M))


def _pick_diverse_wall_safe_tapes(proposals: np.ndarray, names: list, xy: np.ndarray, yaw: np.ndarray,
                                  fields, k_tapes: int, rng: np.random.Generator) -> np.ndarray:
    """Select `k_tapes` diverse wall-safe candidate tapes strictly from `Planner.proposals()` geometry
    (zero walker labels used!). Prioritizes: (1) fast forward target, (2) side-cell/backing retreat,
    (3) hold/slow, (4) spatially distinct alternative tape."""
    from go2nav.planning.sampling import FLOOR_M
    from go2nav.sim import kinematic as kin

    wall_min = fields.wall_clearance(kin.body_points(xy, yaw)).min(-1).min(1)
    safe = np.flatnonzero(wall_min >= FLOOR_M)
    if len(safe) == 0:
        safe = np.array([int(wall_min.argmax())])

    # Group wall-safe tapes by proposal family (purely from planner proposal names)
    def _match(pred):
        return [int(i) for i in safe if pred(names[int(i)])]

    fwd = _match(lambda s: s.startswith('target@'))
    retreat = _match(lambda s: s.startswith('cell') or s.startswith('target_backing'))
    hold = _match(lambda s: s == 'hold')

    chosen = []
    for bucket in (fwd, retreat, hold):
        if bucket and len(chosen) < k_tapes:
            c = int(bucket[0]) if bucket is fwd else int(rng.choice(bucket))
            if c not in chosen:
                chosen.append(c)

    # Fill remaining slots by farthest-endpoint diversity over wall-safe proposals (at 3.2 s)
    end_idx = min(31, xy.shape[1] - 1)
    ends = xy[:, end_idx]
    while len(chosen) < k_tapes:
        rem = [int(i) for i in safe if int(i) not in chosen]
        if not rem:
            chosen.append(int(rng.choice(safe)))
            continue
        if not chosen:
            chosen.append(int(rng.choice(rem)))
        else:
            d_min = np.linalg.norm(ends[rem][:, None, :] - ends[chosen][None, :, :], axis=-1).min(axis=1)
            # Sample among top-5 most spatially distinct remaining tapes
            top = np.argsort(-d_min)[:min(5, len(rem))]
            chosen.append(rem[int(rng.choice(top))])
    return np.array(chosen[:k_tapes], dtype=np.int64)


def _collect_mission_branches(args):
    """Worker: run one kinematic mission on a disjoint `lewm_sets_v1` layout and collect K-branch
    counterfactual 360° LiDAR windows at close-walker planning moments."""
    mazes_root, split, idx, k_tapes, max_pts, close_m, spacing, n_sectors, seed_base = args
    from go2nav.eval.kinematic_missions import ARRIVAL_RADIUS_M
    from go2nav.eval.mission import episode_spec
    from go2nav.planning.mission import RoundTripMission
    from go2nav.planning.sampling import Planner, integrate
    from go2nav.sim import kinematic as kin
    from go2nav.sim import obstacles as moving

    rng = np.random.default_rng([seed_base, int(idx), 1 if split == 'val' else 0])
    layouts = VAL_LAYOUTS if split == 'val' else TRAIN_LAYOUTS
    maze = int(rng.choice(layouts))
    home_ep = int(rng.integers(2))
    spec, record = episode_spec('lewm_sets_v1', maze, home_ep, root=Path(mazes_root))

    kind = str(rng.choice(KINDS, p=KIND_P))
    n_walk = int(rng.choice((1, 2, 3), p=(0.35, 0.45, 0.20)))
    placement = []
    while n_walk > 0:
        try:
            placement = moving.place_obstacles(
                spec, record, n_walk, int(rng.integers(2 ** 62)),
                polite=(kind != 'rude'), reactive=(kind == 'reactive'),
            )
            break
        except ValueError:
            n_walk -= 1
    if not placement:
        return []

    world = kin.World(spec, record['home_se2_world'], placement)
    trip = RoundTripMission(record['beacon_xy_world'], record['home_se2_world'][:2],
                            arrival_radius_m=ARRIVAL_RADIUS_M, navigation_frames=1800)
    planner = Planner(world.geometry, horizon_s=6.4, terminal='walkers',
                      seed=int(rng.integers(2 ** 31)), model='ring_velocity')

    history_steps = 4
    fut_steps = 8
    hist_frames = STEP_FRAMES * (history_steps - 1) + 1               # 13 frames (0, 4, 8, 12)
    fut_frames = STEP_FRAMES * fut_steps                              # 32 frames (3.2 s)

    scan_ring = deque(maxlen=hist_frames)
    pose_ring = deque(maxlen=hist_frames)
    gap_ring = deque(maxlen=hist_frames)

    samples = []
    requested = np.zeros(3, np.float32)
    queue = []
    last_bp = -10**6
    frame = 0

    while frame < 1200 and len(samples) < max_pts:
        state = trip.advance(world.xy, frame=frame, requested=requested)
        if state['terminal'] is not None:
            break
        scan = world.scan()
        planner.model.observe(frame * kin.FRAME_S, scan, world.xy, world.yaw, world.geometry)

        sec_now = sectorize_lidar(scan[0], scan[1], n_sectors=n_sectors)
        pose_now = np.array([float(world.xy[0]), float(world.xy[1]), float(world.yaw)], np.float32)
        gap_now = _world_min_gap(world)
        scan_ring.append(sec_now)
        pose_ring.append(pose_now)
        gap_ring.append(gap_now)

        if state['hold_required']:
            requested, queue = np.zeros(3, np.float32), []
        elif not queue:
            snap = world.snapshot()
            # Trigger counterfactual branching when a walker is within close_m
            wxy = world.walkers_xy()
            min_d = float(np.linalg.norm(wxy - world.xy, axis=-1).min()) if len(wxy) else 99.0
            if len(scan_ring) == hist_frames and (frame - last_bp) >= spacing and min_d <= close_m:
                proposals, names = planner.proposals(snap, trip.target())
                p_xy, p_yaw = integrate(snap, proposals)
                picks = _pick_diverse_wall_safe_tapes(proposals, names, p_xy, p_yaw, planner.fields, k_tapes, rng)

                picks_h = [0, STEP_FRAMES, 2 * STEP_FRAMES, 3 * STEP_FRAMES]
                lid_hist = np.stack([scan_ring[i] for i in picks_h], axis=0)         # (4, 36, 44)
                pose_hist = np.stack([pose_ring[i] for i in picks_h], axis=0)        # (4, 3)
                gap_hist = np.array([gap_ring[i] for i in picks_h], np.float32)      # (4,)

                lid_fut = np.empty((k_tapes, fut_steps, n_sectors, 44), np.float32)
                pose_fut = np.empty((k_tapes, fut_steps, 3), np.float32)
                gap_fut = np.empty((k_tapes, fut_steps), np.float32)
                contact_fut = np.zeros((k_tapes, fut_steps), np.bool_)

                for bi, pi in enumerate(picks):
                    w_br = copy.deepcopy(world)
                    req_br = proposals[pi]
                    hit_walker = False
                    last_sec = sec_now
                    last_pose = pose_now
                    for f in range(fut_frames):
                        if not hit_walker:
                            w_br.step(req_br[min(f, len(req_br) - 1)])
                            if w_br.contact == 'walker':
                                hit_walker = True
                        if (f + 1) % STEP_FRAMES == 0:
                            si = (f + 1) // STEP_FRAMES - 1
                            if not hit_walker:
                                sc_b = w_br.scan()
                                last_sec = sectorize_lidar(sc_b[0], sc_b[1], n_sectors=n_sectors)
                                last_pose = np.array([float(w_br.xy[0]), float(w_br.xy[1]), float(w_br.yaw)], np.float32)
                                gap_b = _world_min_gap(w_br)
                            else:
                                sc_b = w_br.scan()
                                last_sec = sectorize_lidar(sc_b[0], sc_b[1], n_sectors=n_sectors)
                                last_pose = np.array([float(w_br.xy[0]), float(w_br.xy[1]), float(w_br.yaw)], np.float32)
                                gap_b = 0.0
                            lid_fut[bi, si] = last_sec
                            pose_fut[bi, si] = last_pose
                            gap_fut[bi, si] = gap_b
                            contact_fut[bi, si] = hit_walker

                # Compute body-frame odometry per branch: [hist_acts (3), fut_acts (8)] -> (K, 11, 3)
                all_poses = np.concatenate(
                    (np.broadcast_to(pose_hist[None], (k_tapes, history_steps, 3)), pose_fut), axis=1
                )
                acts = _body_odom(all_poses)                                         # (K, 11, 3)

                samples.append(dict(
                    lid_hist=lid_hist,
                    lid_fut=lid_fut,
                    actions=acts,
                    gap_hist=gap_hist,
                    gap_fut=gap_fut,
                    contact_fut=contact_fut,
                    kind=KIND_MAP[kind],
                ))
                last_bp = frame

            tape, _ = planner.plan(snap, trip.target())
            queue = list(tape)

        if queue:
            requested = queue.pop(0)
        world.step(requested)
        if world.contact is not None:
            break
        frame += 1

    return samples


def build_cf_lidar_cache(mazes_root: str, stats_from: str, out_path: str, split: str = 'train',
                         missions: int = 400, k_tapes: int = 4, max_pts: int = 12,
                         close_m: float = 3.5, spacing: int = 16, workers: int = 8, seed: int = 20261202):
    """Build normalized counterfactual 360° LiDAR branch dataset aligned to `stats_from`."""
    t0 = time.time()
    ref = np.load(stats_from)
    mean = ref['mean'].astype(np.float32)
    spread = ref['spread'].astype(np.float32)
    n_sectors = int(ref['n_sectors'])

    jobs = [(mazes_root, split, i, k_tapes, max_pts, close_m, spacing, n_sectors, seed) for i in range(missions)]
    all_samples = []
    if workers > 1:
        with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context('spawn')) as pool:
            for chunk in pool.map(_collect_mission_branches, jobs):
                all_samples.extend(chunk)
    else:
        for job in jobs:
            all_samples.extend(_collect_mission_branches(job))

    if not all_samples:
        raise RuntimeError(f'Collected 0 counterfactual branch samples for split={split}')

    lid_hist = np.stack([s['lid_hist'] for s in all_samples], axis=0)
    lid_fut = np.stack([s['lid_fut'] for s in all_samples], axis=0)
    actions = np.stack([s['actions'] for s in all_samples], axis=0).astype(np.float32)
    gap_hist = np.stack([s['gap_hist'] for s in all_samples], axis=0).astype(np.float32)
    gap_fut = np.stack([s['gap_fut'] for s in all_samples], axis=0).astype(np.float32)
    contact_fut = np.stack([s['contact_fut'] for s in all_samples], axis=0).astype(np.bool_)
    kind = np.array([s['kind'] for s in all_samples], dtype=np.int8)

    # Normalize strictly by real Genesis train LiDAR stats (identical feature space!)
    lid_hist_n = ((lid_hist - mean) / spread).astype(np.float16)
    lid_fut_n = ((lid_fut - mean) / spread).astype(np.float16)

    # Diagnostic: how many branch points have BOTH a colliding/breach branch AND a safe branch?
    min_g_br = gap_fut.min(axis=-1)                                    # (N, K)
    contrastive = ((min_g_br < 0.15).any(axis=1) & (min_g_br > 0.40).any(axis=1))

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out,
        lid_hist=lid_hist_n,
        lid_fut=lid_fut_n,
        actions=actions,
        gap_hist=gap_hist,
        gap_fut=gap_fut,
        contact_fut=contact_fut,
        kind=kind,
        mean=mean,
        spread=spread,
        n_sectors=np.int32(n_sectors),
    )
    dt = time.time() - t0
    print(f'built {out} in {dt:.1f}s: N={len(all_samples)} branch groups (x{k_tapes}={len(all_samples)*k_tapes} rollouts), '
          f'contrastive_breach_vs_safe={int(contrastive.sum())}/{len(all_samples)} ({100*contrastive.mean():.1f}%), '
          f'any_contact={100*contact_fut.any(axis=(1,2)).mean():.1f}%, '
          f'kinds(rude/react/pol)={(kind==0).sum()}/{(kind==1).sum()}/{(kind==2).sum()}', flush=True)


def train_cf_lidar_jepa(real_cam_tr: str, real_lid_tr: str, cf_tr: str, out_dir: str,
                        real_cam_val: str = None, real_lid_val: str = None, cf_val: str = None,
                        steps: int = 8000, batch_real: int = 16, batch_cf: int = 8,
                        cf_weight: float = 1.5, lr: float = 3e-4, warmup: int = 600,
                        rollout: int = 8, seed: int = 0, cfg_overrides: dict = None):
    """Train pure-latent Counterfactual 360° LiDAR Spatial JEPA (`use_cam=False, use_lidar=True`)
    mixing real Genesis observational episodes + counterfactual `Planner`-proposal branches."""
    dev = torch.device('cuda')
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.manual_seed(seed)
    np.random.seed(seed)

    cr_c, cr_l = np.load(real_cam_tr), np.load(real_lid_tr)
    r_xl = cr_l['lidar']
    r_a = cr_c['actions'].astype(np.float32)
    r_starts = cr_c['starts'].astype(np.int64)

    ccf = np.load(cf_tr)
    cf_lh = ccf['lid_hist']
    cf_lf = ccf['lid_fut']
    cf_a = ccf['actions'].astype(np.float32)

    cfg = MultiModalJEPAConfig(
        use_cam=False,
        use_lidar=True,
        lidar_sectors=int(cr_l['n_sectors']),
        lidar_dim=int(r_xl.shape[2]),
    )
    for k, v in (cfg_overrides or {}).items():
        if not hasattr(cfg, k):
            raise ValueError(f'Unknown MultiModalJEPAConfig field: {k}')
        setattr(cfg, k, v)

    world = MultiModalSpatialJEPA(cfg).to(dev)
    n_params = sum(p.numel() for p in world.parameters() if p.requires_grad)
    print(f'Go2 CF-LiDAR SpatialJEPA params={n_params/1e6:.2f}M steps={steps} tokens={cfg.tokens} '
          f'cf_w={cf_weight} ema={cfg.use_ema} sig={cfg.sigreg_weight} norm={cfg.on_manifold_norm}', flush=True)

    n_h = cfg.history
    window = n_h + rollout
    r_valid = _valid_window_starts(r_starts, window)
    offs = np.arange(window)[None]
    rng = np.random.default_rng(seed)

    # Optional validation data
    val_real = None
    if real_cam_val and real_lid_val:
        vc_c, vc_l = np.load(real_cam_val), np.load(real_lid_val)
        v_valid = _valid_window_starts(vc_c['starts'].astype(np.int64), window)
        val_real = (vc_l['lidar'], vc_c['actions'].astype(np.float32), v_valid[::max(1, len(v_valid) // 256)])
    val_cf = None
    if cf_val:
        vcf = np.load(cf_val)
        val_cf = (vcf['lid_hist'], vcf['lid_fut'], vcf['actions'].astype(np.float32))

    opt = torch.optim.AdamW([p for p in world.parameters() if p.requires_grad], lr=lr, weight_decay=1e-3)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    hist_log = []

    for step in range(1, steps + 1):
        if step <= warmup:
            lr_s = lr * step / max(warmup, 1)
        else:
            prog = (step - warmup) / max(steps - warmup, 1)
            lr_s = lr * (0.05 + 0.475 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg['lr'] = lr_s

        # 1. Real Genesis observational batch
        r_pick = r_valid[rng.integers(len(r_valid), size=batch_real)]
        r_idx = r_pick[:, None] + offs
        xl_r = torch.from_numpy(r_xl[r_idx].astype(np.float32)).to(dev, non_blocking=True)
        a_r = torch.from_numpy(r_a[r_idx[:, :-1]]).to(dev, non_blocking=True)

        # 2. Counterfactual branch batch (4 candidate tapes per shared history)
        cf_pick = rng.integers(len(cf_lh), size=batch_cf)
        xl_h = torch.from_numpy(cf_lh[cf_pick].astype(np.float32)).to(dev, non_blocking=True)
        xl_f = torch.from_numpy(cf_lf[cf_pick].astype(np.float32)).to(dev, non_blocking=True)
        a_cf = torch.from_numpy(cf_a[cf_pick]).to(dev, non_blocking=True)

        with torch.autocast('cuda', dtype=torch.bfloat16):
            tr_real = mm_episode_losses(world, None, xl_r, a_r, rollout)
            tr_cf = mm_cf_branch_losses(world, xl_h, xl_f, a_cf, cf_weight=cf_weight)
            loss = 0.5 * tr_real['world'] + 0.5 * tr_cf['world']

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(world.parameters(), 1.0)
        opt.step()
        world.update_ema()

        if step % 1000 == 0 or step == steps:
            row = dict(
                step=step, elapsed_s=round(time.time() - t0, 1),
                real_world=round(float(tr_real['world'].detach()), 4),
                cf_world=round(float(tr_cf['world'].detach()), 4),
                cf_loss=round(float(tr_cf['cf'].detach()), 4),
                sigreg=round(float(0.5 * (tr_real['sigreg'].detach() + tr_cf['sigreg'].detach())), 4),
            )
            world.eval()
            with torch.no_grad():
                if val_real is not None:
                    vxl, va, vp = val_real
                    vr = []
                    for j in range(0, len(vp), 32):
                        vi = vp[j:j + 32][:, None] + offs
                        with torch.autocast('cuda', dtype=torch.bfloat16):
                            vt = mm_episode_losses(world, None, torch.from_numpy(vxl[vi].astype(np.float32)).to(dev),
                                                   torch.from_numpy(va[vi[:, :-1]]).to(dev), rollout)
                        vr.append(float(vt['rollout'].detach()))
                    row['val_real_ro'] = round(float(np.mean(vr)), 4)
                if val_cf is not None:
                    vlh, vlf, vca = val_cf
                    vc_ro, vc_cf = [], []
                    for j in range(0, min(len(vlh), 128), 16):
                        with torch.autocast('cuda', dtype=torch.bfloat16):
                            vt = mm_cf_branch_losses(world,
                                                     torch.from_numpy(vlh[j:j + 16].astype(np.float32)).to(dev),
                                                     torch.from_numpy(vlf[j:j + 16].astype(np.float32)).to(dev),
                                                     torch.from_numpy(vca[j:j + 16]).to(dev),
                                                     cf_weight=cf_weight)
                        vc_ro.append(float(vt['rollout'].detach()))
                        vc_cf.append(float(vt['cf'].detach()))
                    row['val_cf_ro'] = round(float(np.mean(vc_ro)), 4)
                    row['val_cf'] = round(float(np.mean(vc_cf)), 4)
            world.train()
            hist_log.append(row)
            msg = (f'step {step:5d}/{steps} ({row["elapsed_s"]:.0f}s) '
                   f'r_w={row["real_world"]:.4f} cf_w={row["cf_world"]:.4f} cf={row["cf_loss"]:.4f} '
                   f'sig={row["sigreg"]:.4f}')
            if 'val_real_ro' in row:
                msg += f' | vr_ro={row["val_real_ro"]:.4f}'
            if 'val_cf' in row:
                msg += f' vcf_ro={row["val_cf_ro"]:.4f} vcf={row["val_cf"]:.4f}'
            print(msg, flush=True)
            if step % 2000 == 0 or step == steps:
                ckpt = dict(config=world.config.to_dict(), model=world.state_dict(), step=step, seed=seed,
                            cf_weight=cf_weight, history=hist_log)
                torch.save(ckpt, out / 'world.pt')
                (out / 'train_log.json').write_text(json.dumps(hist_log, indent=1) + '\n')

    print(f'saved {out / "world.pt"}', flush=True)


def eval_cf_branch_contrast(world_path: str, readout_path: str, cf_val: str, out_json: str = None):
    """Evaluate how accurately a FROZEN JEPA + `Clearance360Readout` ranks safe vs colliding
    counterfactual branches from the same decision moment (`normal` vs `zero_act`)."""
    dev = torch.device('cuda')
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    world, cfg = load_mm_jepa(world_path, dev)
    world.eval()
    ps = torch.load(readout_path, map_location='cpu', weights_only=False)
    ro_net = Clearance360Readout(int(ps['n_tok']), int(ps['d_z'])).to(dev).eval()
    ro_net.load_state_dict(ps['readout'])

    ccf = np.load(cf_val)
    lh = ccf['lid_hist']
    lf = ccf['lid_fut']
    act = ccf['actions'].astype(np.float32)
    gf = ccf['gap_fut'].astype(np.float32)                              # (N, K, S)
    cf = ccf['contact_fut'].astype(np.bool_)                            # (N, K, S)
    n_tot, k_br, steps = lf.shape[:3]

    res = dict(world=str(world_path), readout=str(readout_path), cf_val=str(cf_val), n_groups=int(n_tot))

    for mode in ('normal', 'zero_act'):
        pg_all, pb_all, ps_all = [], [], []
        lat_cos_all, lat_diff_r_all = [], []
        with torch.no_grad():
            for j in range(0, n_tot, 32):
                xl_h = torch.from_numpy(lh[j:j + 32].astype(np.float32)).to(dev)
                xl_f = torch.from_numpy(lf[j:j + 32].astype(np.float32)).to(dev)
                ab = torch.from_numpy(act[j:j + 32]).to(dev)
                b_sz = xl_h.shape[0]
                if mode == 'zero_act':
                    a_in = ab.clone()
                    a_in[:, :, cfg.history - 1:] = 0.0
                else:
                    a_in = ab

                z_h = world.encode(None, xl_h, target=False).float()
                z_tgt = world.encode(None, xl_f.reshape(b_sz * k_br, steps, *xl_f.shape[3:]), target=False).float()
                z_tgt = z_tgt.reshape(b_sz, k_br, steps, cfg.tokens, cfg.z_dim)
                z_rep = z_h[:, None].expand(b_sz, k_br, cfg.history, cfg.tokens, cfg.z_dim).reshape(
                    b_sz * k_br, cfg.history, cfg.tokens, cfg.z_dim)
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    ro = world.rollout_latent(z_rep, a_in.reshape(b_sz * k_br, -1, 3), steps).float()
                ro = ro.reshape(b_sz, k_br, steps, cfg.tokens, cfg.z_dim)

                lat_cos_all.append(F.cosine_similarity(ro, z_tgt, dim=-1).mean(dim=(1, 2, 3)).cpu().numpy())
                # Pure-latent counterfactual difference correlation (step 4 & 8)
                dp = (ro[:, 0] - ro[:, 1]).reshape(b_sz, -1)
                dt = (z_tgt[:, 0] - z_tgt[:, 1]).reshape(b_sz, -1)
                lat_diff_r_all.append(F.cosine_similarity(dp, dt, dim=-1).cpu().numpy())

                pg, lb, ls = ro_net(ro)
                pg_all.append(pg.cpu().numpy())
                pb_all.append(torch.sigmoid(lb).cpu().numpy())
                ps_all.append(torch.sigmoid(ls).cpu().numpy())

        pg = np.concatenate(pg_all, axis=0)                            # (N, K, S)
        pb = np.concatenate(pb_all, axis=0)                            # (N, K, S)
        min_gt = gf.min(axis=-1)                                       # (N, K)
        min_gp = pg.min(axis=-1)                                       # (N, K)
        max_pb = pb.max(axis=-1)                                       # (N, K)

        # Pairwise ranking accuracy on decision-critical branch pairs: one breaches (<0.15m), other stays clear (>0.40m)
        ok_pb, ok_gp, tot_pairs = 0, 0, 0
        pb_gaps, gp_gaps = [], []
        for gi in range(n_tot):
            for a in range(k_br):
                for b in range(k_br):
                    if min_gt[gi, a] < 0.15 and min_gt[gi, b] > 0.40:
                        tot_pairs += 1
                        if max_pb[gi, a] > max_pb[gi, b]:
                            ok_pb += 1
                        if min_gp[gi, b] > min_gp[gi, a]:
                            ok_gp += 1
                        pb_gaps.append(float(max_pb[gi, a] - max_pb[gi, b]))
                        gp_gaps.append(float(min_gp[gi, b] - min_gp[gi, a]))

        # Per-step breach AUROC across all counterfactual rollouts
        br_y = (gf < BREACH_RISK_M).astype(np.float32)
        res[mode] = dict(
            latent_cos=round(float(np.mean(np.concatenate(lat_cos_all))), 4),
            cf_latent_diff_cos=round(float(np.mean(np.concatenate(lat_diff_r_all))), 4),
            breach_auroc_all=round(_auroc(pb.reshape(-1), br_y.reshape(-1)), 4),
            breach_auroc_k4=round(_auroc(pb[:, :, 3].reshape(-1), br_y[:, :, 3].reshape(-1)), 4),
            breach_auroc_k8=round(_auroc(pb[:, :, 7].reshape(-1), br_y[:, :, 7].reshape(-1)), 4),
            gap_r2_all=round(float(1.0 - np.mean((pg - gf) ** 2) / max(np.var(gf), 1e-8)), 4),
            critical_pairs=int(tot_pairs),
            pair_acc_breach=round(ok_pb / max(tot_pairs, 1), 4),
            pair_acc_gap=round(ok_gp / max(tot_pairs, 1), 4),
            mean_pb_margin=round(float(np.mean(pb_gaps)), 4) if pb_gaps else 0.0,
            mean_gap_margin_m=round(float(np.mean(gp_gaps)), 4) if gp_gaps else 0.0,
            any_contact_auroc=round(_auroc(max_pb.reshape(-1), cf.any(axis=-1).reshape(-1)), 4),
        )

    if out_json:
        Path(out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(out_json).write_text(json.dumps(res, indent=1) + '\n')
    return res


def fit_cf_clearance360(world_path: str, tr_cam: str, tr_lid: str, cf_tr: str,
                        ev_cam: str, ev_lid: str, cf_val: str,
                        save_readout: str, out_test_json: str = None, out_cf_json: str = None,
                        epochs: int = 25, seed: int = 0):
    """Fit `Clearance360Readout` strictly on FROZEN JEPA latents from BOTH real Genesis rollouts
    and counterfactual branch rollouts (with pairwise ranking loss across branches from the same
    decision point). JEPA `(E_theta, P_psi)` remains 100% frozen!"""
    dev = torch.device('cuda')
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    world, cfg = load_mm_jepa(world_path, dev)
    world.eval()
    for p in world.parameters():
        p.requires_grad_(False)

    ct_c, ct_l = np.load(tr_cam), np.load(tr_lid)
    tr_xl = ct_l['lidar']
    tr_a = ct_c['actions'].astype(np.float32)
    tr_starts = ct_c['starts'].astype(np.int64)
    n_sec = int(ct_l['n_sectors'])
    lid_mean, lid_spread = ct_l['mean'].astype(np.float32), ct_l['spread'].astype(np.float32)

    n_h = cfg.history
    window = n_h + 8
    tr_gap_all, tr_br_all, tr_sf_all = _clearance360_targets(
        ct_c['pose'], ct_c['walkers_xy'], tr_xl, lid_mean, lid_spread, n_sec)
    tr_valid = _valid_window_starts(tr_starts, window)
    tr_pick = tr_valid[::max(1, len(tr_valid) // 10000)]
    offs = np.arange(window)[None]
    ro_ks = (1, 2, 4, 6, 8)

    # 1. Frozen real Genesis latents (real + rolled-out)
    zr_parts, gr_parts, br_parts, sr_parts = [], [], [], []
    with torch.no_grad():
        for j in range(0, len(tr_pick), 128):
            pb = tr_pick[j:j + 128]
            idx = pb[:, None] + offs
            xl = torch.from_numpy(tr_xl[idx[:, :n_h]].astype(np.float32)).to(dev)
            ab = torch.from_numpy(tr_a[idx[:, :-1]]).to(dev)
            zh = world.encode(None, xl, target=False).float()
            with torch.autocast('cuda', dtype=torch.bfloat16):
                ro = world.rollout_latent(zh, ab, 8).float()
            t0 = pb + (n_h - 1)
            zr_parts.append(zh[:, -1].cpu())
            gr_parts.append(tr_gap_all[t0])
            br_parts.append(tr_br_all[t0])
            sr_parts.append(tr_sf_all[t0])
            for k in ro_ks:
                zr_parts.append(ro[:, k - 1].cpu())
                gr_parts.append(tr_gap_all[t0 + k])
                br_parts.append(tr_br_all[t0 + k])
                sr_parts.append(tr_sf_all[t0 + k])
    Z_real = torch.cat(zr_parts, dim=0)
    G_real = torch.from_numpy(np.concatenate(gr_parts, axis=0))
    B_real = torch.from_numpy(np.concatenate(br_parts, axis=0))
    S_real = torch.from_numpy(np.concatenate(sr_parts, axis=0))

    # 2. Frozen counterfactual branch rolled-out latents (N_cf, K, S, N_tok, D)
    ccf = np.load(cf_tr)
    cf_lh = ccf['lid_hist']
    cf_a = ccf['actions'].astype(np.float32)
    cf_gf = ccf['gap_fut'].astype(np.float32)
    n_cf, k_br, steps = cf_gf.shape
    zcf_parts = []
    with torch.no_grad():
        for j in range(0, n_cf, 32):
            xl_h = torch.from_numpy(cf_lh[j:j + 32].astype(np.float32)).to(dev)
            ab = torch.from_numpy(cf_a[j:j + 32]).to(dev)
            bs = xl_h.shape[0]
            zh = world.encode(None, xl_h, target=False).float()
            z_rep = zh[:, None].expand(bs, k_br, n_h, cfg.tokens, cfg.z_dim).reshape(bs * k_br, n_h, cfg.tokens, cfg.z_dim)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                ro = world.rollout_latent(z_rep, ab.reshape(bs * k_br, -1, 3), steps).float()
            zcf_parts.append(ro.reshape(bs, k_br, steps, cfg.tokens, cfg.z_dim).cpu())
    Z_cf = torch.cat(zcf_parts, dim=0)                                 # (N_cf, K, S, N_tok, D)
    G_cf = torch.from_numpy(cf_gf)
    B_cf = (G_cf < BREACH_RISK_M).float()
    S_cf = (G_cf < SOFT_RISK_M).float()

    # Combine flat pool for supervised point loss + keep grouped Z_cf for pairwise branch ranking
    Z_flat = torch.cat((Z_real, Z_cf.reshape(-1, cfg.tokens, cfg.z_dim)), dim=0)
    G_flat = torch.cat((G_real, G_cf.reshape(-1)), dim=0)
    B_flat = torch.cat((B_real, B_cf.reshape(-1)), dim=0)
    S_flat = torch.cat((S_real, S_cf.reshape(-1)), dim=0)

    torch.manual_seed(seed)
    ro_net = Clearance360Readout(cfg.tokens, cfg.z_dim).to(dev)
    opt = torch.optim.AdamW(ro_net.parameters(), lr=2e-3, weight_decay=1e-4)

    n_flat = len(Z_flat)
    for _ in range(epochs):
        perm = torch.randperm(n_flat)
        cf_perm = torch.randperm(n_cf)
        cf_ptr = 0
        for j in range(0, n_flat, 512):
            idx = perm[j:j + 512]
            zb = Z_flat[idx].to(dev, non_blocking=True)
            gb = G_flat[idx].to(dev, non_blocking=True)
            bb = B_flat[idx].to(dev, non_blocking=True)
            sb = S_flat[idx].to(dev, non_blocking=True)

            pg, lb, ls = ro_net(zb)
            w = 1.0 + 3.0 * sb + 4.0 * bb
            l_gap = (w * F.smooth_l1_loss(pg, gb, reduction='none', beta=0.15)).mean()
            l_br = F.binary_cross_entropy_with_logits(lb, bb)
            l_sf = F.binary_cross_entropy_with_logits(ls, sb)

            # Pairwise counterfactual branch-contrast ranking loss on grouped frozen latents
            if cf_ptr + 32 > n_cf:
                cf_perm = torch.randperm(n_cf)
                cf_ptr = 0
            c_idx = cf_perm[cf_ptr:cf_ptr + 32]
            cf_ptr += 32
            zc = Z_cf[c_idx].to(dev, non_blocking=True)                 # (Bc, K, S, N, D)
            gc = G_cf[c_idx].to(dev, non_blocking=True)                 # (Bc, K, S)
            pg_c, lb_c, _ = ro_net(zc)                                  # (Bc, K, S)
            # Compare every branch pair (a, b) at every step where branch a is clearly closer/safer
            dg = gc[:, :, None, :] - gc[:, None, :, :]                  # (Bc, K, K, S): >0 means a safer than b
            dpg = pg_c[:, :, None, :] - pg_c[:, None, :, :]
            dlb = lb_c[:, None, :, :] - lb_c[:, :, None, :]             # >0 means b higher breach logit than a
            l_rank_g = F.smooth_l1_loss(dpg, dg, beta=0.15)
            # Strong margin whenever b breaches (<0.20m) and a stays clear (>0.40m)
            crit = (gc[:, None, :, :] < 0.20) & (gc[:, :, None, :] > 0.40)
            if crit.any():
                l_rank_b = F.softplus(1.5 - dlb[crit]).mean()
            else:
                l_rank_b = l_rank_g.new_zeros(())

            loss = 2.0 * l_gap + l_br + l_sf + 1.0 * l_rank_g + 0.5 * l_rank_b
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    ro_net.eval()

    sp = Path(save_readout)
    sp.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(
        readout=ro_net.state_dict(),
        n_tok=int(cfg.tokens),
        d_z=int(cfg.z_dim),
        n_sectors=n_sec,
        grid_h=int(ct_c['grid_h']),
        grid_w=int(ct_c['grid_w']),
        cam_mean=ct_c['mean'].astype(np.float32),
        cam_spread=ct_c['spread'].astype(np.float32),
        lid_mean=lid_mean,
        lid_spread=lid_spread,
        include_rollouts=True,
        calibrated=True,
        cf_trained_readout=True,
        world=str(world_path),
    ), sp)

    # Evaluate on untouched real Genesis TEST
    ce_c, ce_l = np.load(ev_cam), np.load(ev_lid)
    ev_xl = ce_l['lidar']
    ev_a = ce_c['actions'].astype(np.float32)
    ev_valid = _valid_window_starts(ce_c['starts'].astype(np.int64), window)
    ev_pick = ev_valid[::max(1, len(ev_valid) // 3000)]
    ev_gap, ev_br, ev_sf = _clearance360_targets(
        ce_c['pose'], ce_c['walkers_xy'], ev_xl, lid_mean, lid_spread, n_sec)
    horizons = (1, 4, 8)
    real_acc = [[] for _ in range(6)]
    roll_acc = {m: {k: [[] for _ in range(6)] for k in horizons} for m in ('normal', 'zero_act')}
    with torch.no_grad():
        for j in range(0, len(ev_pick), 128):
            pb = ev_pick[j:j + 128]
            idx = pb[:, None] + offs
            xl = torch.from_numpy(ev_xl[idx].astype(np.float32)).to(dev)
            ab = torch.from_numpy(ev_a[idx[:, :-1]]).to(dev)
            zb = world.encode(None, xl, target=False).float()
            t0 = pb + (n_h - 1)
            pg0, lb0, ls0 = ro_net(zb[:, n_h - 1])
            for qi, arr in enumerate((pg0.cpu().numpy(), ev_gap[t0], lb0.cpu().numpy(), ev_br[t0], ls0.cpu().numpy(), ev_sf[t0])):
                real_acc[qi].append(arr)
            for mode in ('normal', 'zero_act'):
                a_in = torch.zeros_like(ab) if mode == 'zero_act' else ab
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    ro = world.rollout_latent(zb[:, :n_h], a_in, 8).float()
                for k in horizons:
                    tk = t0 + k
                    pgk, lbk, lsk = ro_net(ro[:, k - 1])
                    for qi, arr in enumerate((pgk.cpu().numpy(), ev_gap[tk], lbk.cpu().numpy(), ev_br[tk], lsk.cpu().numpy(), ev_sf[tk])):
                        roll_acc[mode][k][qi].append(arr)

    def _sum(acc):
        pg, tg = np.concatenate(acc[0]), np.concatenate(acc[1])
        lb, tb = np.concatenate(acc[2]), np.concatenate(acc[3])
        ls, ts = np.concatenate(acc[4]), np.concatenate(acc[5])
        pb_p = 1.0 / (1.0 + np.exp(-np.clip(lb, -20.0, 20.0)))
        close = tg < 1.2
        return dict(
            gap_r2=round(float(1.0 - np.mean((pg - tg) ** 2) / max(np.var(tg), 1e-8)), 4),
            gap_mae_m=round(float(np.mean(np.abs(pg - tg))), 4),
            close_mae_m=round(float(np.mean(np.abs(pg[close] - tg[close]))), 4) if close.any() else float('nan'),
            breach_auroc=round(_auroc(lb, tb), 4),
            breach_brier=round(float(np.mean((pb_p - tb) ** 2)), 4),
            breach_p_mean=round(float(pb_p.mean()), 4),
            breach_rate=round(float(tb.mean()), 4),
            soft_auroc=round(_auroc(ls, ts), 4),
        )

    test_out = dict(
        world=str(world_path), readout=str(save_readout), eval_cam=str(ev_cam),
        real=_sum(real_acc),
        roll_normal={str(k): _sum(roll_acc['normal'][k]) for k in horizons},
        roll_zero_act={str(k): _sum(roll_acc['zero_act'][k]) for k in horizons},
    )
    if out_test_json:
        Path(out_test_json).parent.mkdir(parents=True, exist_ok=True)
        Path(out_test_json).write_text(json.dumps(test_out, indent=1) + '\n')

    cf_out = eval_cf_branch_contrast(world_path, str(save_readout), cf_val, out_json=out_cf_json)
    return dict(test=test_out, cf_val=cf_out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='cmd', required=True)

    b = sub.add_parser('build')
    b.add_argument('--mazes-root', required=True)
    b.add_argument('--stats-from', required=True)
    b.add_argument('--out', required=True)
    b.add_argument('--split', choices=('train', 'val'), default='train')
    b.add_argument('--missions', type=int, default=400)
    b.add_argument('--tapes', type=int, default=4)
    b.add_argument('--max-pts', type=int, default=12)
    b.add_argument('--close-m', type=float, default=3.5)
    b.add_argument('--spacing', type=int, default=16)
    b.add_argument('--workers', type=int, default=8)
    b.add_argument('--seed', type=int, default=20261202)

    tr = sub.add_parser('train')
    tr.add_argument('--real-cam-tr', required=True)
    tr.add_argument('--real-lid-tr', required=True)
    tr.add_argument('--cf-tr', required=True)
    tr.add_argument('--real-cam-val', default=None)
    tr.add_argument('--real-lid-val', default=None)
    tr.add_argument('--cf-val', default=None)
    tr.add_argument('--out', required=True)
    tr.add_argument('--steps', type=int, default=8000)
    tr.add_argument('--batch-real', type=int, default=16)
    tr.add_argument('--batch-cf', type=int, default=8)
    tr.add_argument('--cf-weight', type=float, default=1.5)
    tr.add_argument('--lr', type=float, default=3e-4)
    tr.add_argument('--warmup', type=int, default=600)
    tr.add_argument('--rollout', type=int, default=8)
    tr.add_argument('--seed', type=int, default=0)
    tr.add_argument('--set', action='append', default=[])

    fr = sub.add_parser('fit-readout')
    fr.add_argument('--world', required=True)
    fr.add_argument('--tr-cam', required=True)
    fr.add_argument('--tr-lid', required=True)
    fr.add_argument('--cf-tr', required=True)
    fr.add_argument('--ev-cam', required=True)
    fr.add_argument('--ev-lid', required=True)
    fr.add_argument('--cf-val', required=True)
    fr.add_argument('--save-readout', required=True)
    fr.add_argument('--out-test-json', default=None)
    fr.add_argument('--out-cf-json', default=None)
    fr.add_argument('--epochs', type=int, default=25)
    fr.add_argument('--seed', type=int, default=0)

    ec = sub.add_parser('eval-cf')
    ec.add_argument('--world', required=True)
    ec.add_argument('--readout', required=True)
    ec.add_argument('--cf-val', required=True)
    ec.add_argument('--out', default=None)

    a = p.parse_args()
    if a.cmd == 'build':
        build_cf_lidar_cache(a.mazes_root, a.stats_from, a.out, split=a.split, missions=a.missions,
                             k_tapes=a.tapes, max_pts=a.max_pts, close_m=a.close_m, spacing=a.spacing,
                             workers=a.workers, seed=a.seed)
    elif a.cmd == 'train':
        ov = {}
        for kv in a.set:
            k, v = kv.split('=', 1)
            try:
                ov[k] = json.loads(v)
            except json.JSONDecodeError:
                ov[k] = v
        train_cf_lidar_jepa(a.real_cam_tr, a.real_lid_tr, a.cf_tr, a.out,
                            real_cam_val=a.real_cam_val, real_lid_val=a.real_lid_val, cf_val=a.cf_val,
                            steps=a.steps, batch_real=a.batch_real, batch_cf=a.batch_cf,
                            cf_weight=a.cf_weight, lr=a.lr, warmup=a.warmup, rollout=a.rollout,
                            seed=a.seed, cfg_overrides=ov)
    elif a.cmd == 'fit-readout':
        res = fit_cf_clearance360(a.world, a.tr_cam, a.tr_lid, a.cf_tr, a.ev_cam, a.ev_lid, a.cf_val,
                                  a.save_readout, out_test_json=a.out_test_json, out_cf_json=a.out_cf_json,
                                  epochs=a.epochs, seed=a.seed)
        print(json.dumps(res, indent=1))
    elif a.cmd == 'eval-cf':
        res = eval_cf_branch_contrast(a.world, a.readout, a.cf_val, out_json=a.out)
        print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()

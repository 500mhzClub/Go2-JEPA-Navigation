"""Training, 12.8 s counterfactual data generation, and frozen-latent readout evaluation for
2-Level (`0.4 / 1.6 s`) and 3-Level (`0.4 / 1.6 / 6.4 s`) Pure-Latent Spatial H-JEPA.

**Zero `(x, y)` supervision, zero `sealed` labels, zero slots inside H-JEPA training!**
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
from torch import nn
import torch.nn.functional as F

from go2nav.models.mm_spatial_jepa import sectorize_lidar
from go2nav.models.spatial_hjepa import (
    SpatialHJEPA,
    SpatialHJEPAConfig,
    hjepa_joint_step_losses,
)
from go2nav.training.go2_cf_lidar import (
    KIND_MAP,
    KIND_P,
    KINDS,
    TRAIN_LAYOUTS,
    VAL_LAYOUTS,
    _body_odom,
    _pick_diverse_wall_safe_tapes,
    _world_min_gap,
)
from go2nav.training.go2_mm_jepa import (
    BREACH_RISK_M,
    GAP_CAP_M,
    SOFT_RISK_M,
    Clearance360Readout,
    _auroc,
    _clearance360_targets,
    _valid_window_starts,
)
from go2nav.training.go2_spatial_jepa import STEP_FRAMES

EXCESS_CAP_M = 6.0


def static_corridor_goal_dir(fields, static_field: np.ndarray, xy: np.ndarray, yaw: np.ndarray) -> np.ndarray:
    """Compute `(..., 3) = (cos(rel_dir), sin(rel_dir), clip(static_dist / 10.0, 0, 1))` pointing down the
    steepest descent of the static maze distance field (100% static map, zero walker privilege!)."""
    from go2nav.planning.sampling import ANGLES, DIRECTIONS, RING_M

    orig = xy.shape[:-1]
    pts = np.asarray(xy, dtype=float).reshape(-1, 2)
    yaws = np.asarray(yaw, dtype=float).reshape(-1)
    n = len(pts)
    here = fields.value(static_field, pts)
    ring = fields.index(pts[:, None] + RING_M * DIRECTIONS)
    vals = static_field[ring[..., 0], ring[..., 1]]                    # (N, 16)
    best = vals.argmin(axis=1)
    rel = (ANGLES[best] - yaws + math.pi) % (2.0 * math.pi) - math.pi
    dist_n = np.clip(np.where(np.isfinite(here), here, 10.0) / 10.0, 0.0, 1.0)
    out = np.stack((np.cos(rel), np.sin(rel), dist_n), axis=-1).astype(np.float32)
    return out.reshape(*orig, 3)


def _sealed_and_excess(fields, static_field: np.ndarray, target: np.ndarray,
                       robot_xy: np.ndarray, walkers_xy: np.ndarray) -> tuple:
    """Readout-only ground truth: `(is_sealed, excess_dist_m)` at `(robot_xy, walkers_xy)`."""
    s_val = float(fields.value(static_field, robot_xy[None])[0])
    if not np.isfinite(s_val):
        return True, float(EXCESS_CAP_M)
    if len(walkers_xy) == 0:
        return False, 0.0
    w_field = fields.with_walkers(target, walkers_xy)
    w_val = float(fields.value(w_field, robot_xy[None])[0])
    if not np.isfinite(w_val):
        return True, float(EXCESS_CAP_M)
    return False, float(np.clip(w_val - s_val, 0.0, EXCESS_CAP_M))


class TerminalSealedReadout(nn.Module):
    """Frozen-latent goal-directed corridor blockage readout `(z_coarse, goal_dir_body) -> (sealed_logit, excess_m)`.

    Cross-attends over the 36 spatial sector tokens using goal-conditioned queries so the readout inspects
    the exact corridor direction inside the frozen H-JEPA latent (zero `(x, y)` walker coordinates!).
    """

    def __init__(self, n_tok: int, d_z: int, n_queries: int = 4, hidden: int = 128):
        super().__init__()
        self.n_tok = n_tok
        self.d_z = d_z
        self.n_queries = n_queries
        self.pos = nn.Parameter(torch.randn(1, n_tok, d_z) * 0.02)
        self.goal_q = nn.Sequential(
            nn.Linear(3, hidden),
            nn.SiLU(),
            nn.Linear(hidden, n_queries * d_z),
        )
        self.net = nn.Sequential(
            nn.Linear(d_z * (n_queries + 1) + 3, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 2),   # [sealed_logit, excess_norm]
        )

    def forward(self, z: torch.Tensor, goal_dir: torch.Tensor):
        orig = z.shape[:-2]
        zf = z.reshape(-1, self.n_tok, self.d_z)                       # (M, N, D)
        gf = goal_dir.reshape(-1, 3).to(dtype=zf.dtype)                # (M, 3)
        zp = zf + self.pos
        q = self.goal_q(gf).reshape(-1, self.n_queries, self.d_z)      # (M, Q, D)
        logits = torch.einsum('mqd,mnd->mqn', q, zp) / math.sqrt(float(self.d_z))
        w = F.softmax(logits, dim=-1)
        pooled = torch.einsum('mqn,mnd->mqd', w, zp).reshape(zf.shape[0], -1)
        feat = torch.cat((pooled, zf.mean(dim=1), gf), dim=-1)
        out = self.net(feat).reshape(*orig, 2)
        sealed_logit = out[..., 0]
        excess_m = torch.sigmoid(out[..., 1]) * EXCESS_CAP_M
        return sealed_logit, excess_m


def _collect_hjepa_branches(args):
    """Worker: collect 12.8 s counterfactual 360° LiDAR branches aligned across L1 (0.4s), L2 (1.6s), L3 (6.4s)."""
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
                            arrival_radius_m=ARRIVAL_RADIUS_M, navigation_frames=2000)
    planner_drv = Planner(world.geometry, horizon_s=6.4, terminal='walkers',
                          seed=int(rng.integers(2 ** 31)), model='ring_velocity')
    # Separate proposal generator at 12.8 s so counterfactual branches span full 12.8 s (2 L3 steps!)
    planner_128 = Planner(world.geometry, horizon_s=12.8, terminal='static',
                          seed=int(rng.integers(2 ** 31)), model='frozen')

    # Need 6.4 s of history = 16 L1 steps = 64 frames -> ring buffer length 65 (frames 0..64)
    hist_frames = 16 * STEP_FRAMES + 1                                 # 65 frames (-6.4s .. 0.0s)
    fut_frames = 32 * STEP_FRAMES                                      # 128 frames (0.0s .. 12.8s)

    scan_ring = deque(maxlen=hist_frames)
    pose_ring = deque(maxlen=hist_frames)

    samples = []
    requested = np.zeros(3, np.float32)
    queue = []
    last_bp = -10**6
    frame = 0

    while frame < 1400 and len(samples) < max_pts:
        state = trip.advance(world.xy, frame=frame, requested=requested)
        if state['terminal'] is not None:
            break
        scan = world.scan()
        planner_drv.model.observe(frame * kin.FRAME_S, scan, world.xy, world.yaw, world.geometry)

        sec_now = sectorize_lidar(scan[0], scan[1], n_sectors=n_sectors)
        pose_now = np.array([float(world.xy[0]), float(world.xy[1]), float(world.yaw)], np.float32)
        scan_ring.append(sec_now)
        pose_ring.append(pose_now)

        if state['hold_required']:
            requested, queue = np.zeros(3, np.float32), []
        elif not queue:
            snap = world.snapshot()
            wxy = world.walkers_xy()
            min_d = float(np.linalg.norm(wxy - world.xy, axis=-1).min()) if len(wxy) else 99.0
            if len(scan_ring) == hist_frames and (frame - last_bp) >= spacing and min_d <= close_m:
                target = np.asarray(trip.target(), float)
                static_field = planner_drv.fields.static(target)
                proposals, names = planner_128.proposals(snap, target)
                p_xy, p_yaw = integrate(snap, proposals)
                picks = _pick_diverse_wall_safe_tapes(proposals, names, p_xy, p_yaw, planner_drv.fields, k_tapes, rng)

                # Extract aligned history poses & scans across L1 (-1.2..0s), L2 (-1.6, 0s), L3 (-6.4, 0s)
                # ring[i] for i = 0, 4, 8, ..., 64 -> 17 L1 states (16 L1 actions)
                hist_l1_poses = np.stack([pose_ring[i * STEP_FRAMES] for i in range(17)], axis=0)   # (17, 3)
                lid_hist_l1 = np.stack([scan_ring[(13 + i) * STEP_FRAMES] for i in range(4)], axis=0)
                lid_hist_l2 = np.stack([scan_ring[12 * STEP_FRAMES], scan_ring[16 * STEP_FRAMES]], axis=0)
                lid_hist_l3 = np.stack([scan_ring[0], scan_ring[16 * STEP_FRAMES]], axis=0)

                lid_fut_l1 = np.empty((k_tapes, 8, n_sectors, 44), np.float32)
                lid_fut_l2 = np.empty((k_tapes, 8, n_sectors, 44), np.float32)
                pose_fut_32 = np.empty((k_tapes, 32, 3), np.float32)
                gap_l1 = np.empty((k_tapes, 8), np.float32)
                contact_l1 = np.zeros((k_tapes, 8), np.bool_)
                gap_l2 = np.empty((k_tapes, 8), np.float32)
                contact_l2 = np.zeros((k_tapes, 8), np.bool_)
                goal_dir_l2 = np.empty((k_tapes, 8, 3), np.float32)
                sealed_l2 = np.zeros((k_tapes, 8), np.bool_)
                excess_l2 = np.empty((k_tapes, 8), np.float32)

                for bi, pi in enumerate(picks):
                    w_br = copy.deepcopy(world)
                    req_br = proposals[pi]
                    hit_walker = False
                    min_gap_since_l2 = float(GAP_CAP_M)
                    for f in range(fut_frames):
                        if not hit_walker:
                            w_br.step(req_br[min(f, len(req_br) - 1)])
                            if w_br.contact == 'walker':
                                hit_walker = True
                        if (f + 1) % STEP_FRAMES == 0:
                            s1 = (f + 1) // STEP_FRAMES - 1            # 0..31 (0.4s..12.8s)
                            p_cur = np.array([float(w_br.xy[0]), float(w_br.xy[1]), float(w_br.yaw)], np.float32)
                            pose_fut_32[bi, s1] = p_cur
                            g_cur = 0.0 if hit_walker else _world_min_gap(w_br)
                            min_gap_since_l2 = min(min_gap_since_l2, g_cur)
                            need_l1 = s1 < 8
                            need_l2 = ((s1 + 1) % 4 == 0)
                            if need_l1 or need_l2:
                                sc_b = w_br.scan()
                                sec_b = sectorize_lidar(sc_b[0], sc_b[1], n_sectors=n_sectors)
                            if need_l1:
                                lid_fut_l1[bi, s1] = sec_b
                                gap_l1[bi, s1] = g_cur
                                contact_l1[bi, s1] = hit_walker
                            if need_l2:
                                s2 = (s1 + 1) // 4 - 1                 # 0..7 (1.6s..12.8s)
                                lid_fut_l2[bi, s2] = sec_b
                                gap_l2[bi, s2] = min_gap_since_l2      # worst clearance over the 1.6 s macro-step!
                                contact_l2[bi, s2] = hit_walker
                                goal_dir_l2[bi, s2] = static_corridor_goal_dir(
                                    planner_drv.fields, static_field, p_cur[:2], np.array(p_cur[2]))
                                sld, exc = _sealed_and_excess(
                                    planner_drv.fields, static_field, target, w_br.xy, w_br.walkers_xy())
                                sealed_l2[bi, s2] = bool(sld or hit_walker)
                                excess_l2[bi, s2] = float(EXCESS_CAP_M if (sld or hit_walker) else exc)
                                min_gap_since_l2 = float(GAP_CAP_M)

                # Full 48 L1 actions: 16 history (-6.4..0s) + 32 future (0..12.8s)
                all_poses = np.concatenate(
                    (np.broadcast_to(hist_l1_poses[None], (k_tapes, 17, 3)), pose_fut_32), axis=1
                )                                                      # (K, 49, 3)
                actions_all = _body_odom(all_poses)                    # (K, 48, 3)

                samples.append(dict(
                    lid_hist_l1=lid_hist_l1,
                    lid_hist_l2=lid_hist_l2,
                    lid_hist_l3=lid_hist_l3,
                    lid_fut_l1=lid_fut_l1,
                    lid_fut_l2=lid_fut_l2,
                    actions_all=actions_all,
                    gap_l1=gap_l1,
                    contact_l1=contact_l1,
                    gap_l2=gap_l2,
                    contact_l2=contact_l2,
                    goal_dir_l2=goal_dir_l2,
                    sealed_l2=sealed_l2,
                    excess_l2=excess_l2,
                    kind=KIND_MAP[kind],
                ))
                last_bp = frame

            tape, _ = planner_drv.plan(snap, trip.target())
            queue = list(tape)

        if queue:
            requested = queue.pop(0)
        world.step(requested)
        if world.contact is not None:
            break
        frame += 1

    return samples


def build_hjepa_cf_cache(mazes_root: str, stats_from: str, out_path: str, split: str = 'train',
                         missions: int = 380, k_tapes: int = 4, max_pts: int = 10,
                         close_m: float = 3.5, spacing: int = 20, workers: int = 8, seed: int = 20261203):
    """Build 12.8 s normalized counterfactual branch dataset serving Options A (2-lvl 6.4s),
    B (3-lvl 6.4s), and C (3-lvl 12.8s) from strictly disjoint `lewm_sets_v1` layouts."""
    t0 = time.time()
    ref = np.load(stats_from)
    mean = ref['mean'].astype(np.float32)
    spread = ref['spread'].astype(np.float32)
    n_sectors = int(ref['n_sectors'])

    jobs = [(mazes_root, split, i, k_tapes, max_pts, close_m, spacing, n_sectors, seed) for i in range(missions)]
    all_samples = []
    if workers > 1:
        with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context('spawn')) as pool:
            for chunk in pool.map(_collect_hjepa_branches, jobs):
                all_samples.extend(chunk)
    else:
        for job in jobs:
            all_samples.extend(_collect_hjepa_branches(job))

    if not all_samples:
        raise RuntimeError(f'Collected 0 H-JEPA CF samples for split={split}')

    def _norm16(arr):
        return ((arr - mean) / spread).astype(np.float16)

    lid_hist_l1 = _norm16(np.stack([s['lid_hist_l1'] for s in all_samples], axis=0))
    lid_hist_l2 = _norm16(np.stack([s['lid_hist_l2'] for s in all_samples], axis=0))
    lid_hist_l3 = _norm16(np.stack([s['lid_hist_l3'] for s in all_samples], axis=0))
    lid_fut_l1 = _norm16(np.stack([s['lid_fut_l1'] for s in all_samples], axis=0))
    lid_fut_l2 = _norm16(np.stack([s['lid_fut_l2'] for s in all_samples], axis=0))
    actions_all = np.stack([s['actions_all'] for s in all_samples], axis=0).astype(np.float32)
    gap_l1 = np.stack([s['gap_l1'] for s in all_samples], axis=0).astype(np.float32)
    contact_l1 = np.stack([s['contact_l1'] for s in all_samples], axis=0).astype(np.bool_)
    gap_l2 = np.stack([s['gap_l2'] for s in all_samples], axis=0).astype(np.float32)
    contact_l2 = np.stack([s['contact_l2'] for s in all_samples], axis=0).astype(np.bool_)
    goal_dir_l2 = np.stack([s['goal_dir_l2'] for s in all_samples], axis=0).astype(np.float32)
    sealed_l2 = np.stack([s['sealed_l2'] for s in all_samples], axis=0).astype(np.bool_)
    excess_l2 = np.stack([s['excess_l2'] for s in all_samples], axis=0).astype(np.float32)
    kind = np.array([s['kind'] for s in all_samples], dtype=np.int8)

    # Diagnostics: breach-vs-safe pairs at 3.2s/6.4s AND sealed-vs-unsealed pairs at 6.4s/12.8s!
    c_br64 = ((gap_l2[:, :, :4].min(axis=-1) < 0.15).any(axis=1) & (gap_l2[:, :, :4].min(axis=-1) > 0.40).any(axis=1))
    c_seal64 = (sealed_l2[:, :, 3].any(axis=1) & (~sealed_l2[:, :, 3]).any(axis=1))
    c_seal128 = (sealed_l2[:, :, 7].any(axis=1) & (~sealed_l2[:, :, 7]).any(axis=1))

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out,
        lid_hist_l1=lid_hist_l1, lid_hist_l2=lid_hist_l2, lid_hist_l3=lid_hist_l3,
        lid_fut_l1=lid_fut_l1, lid_fut_l2=lid_fut_l2,
        actions_all=actions_all,
        gap_l1=gap_l1, contact_l1=contact_l1,
        gap_l2=gap_l2, contact_l2=contact_l2,
        goal_dir_l2=goal_dir_l2, sealed_l2=sealed_l2, excess_l2=excess_l2,
        kind=kind, mean=mean, spread=spread, n_sectors=np.int32(n_sectors),
    )
    dt = time.time() - t0
    print(f'built {out} in {dt:.1f}s: N={len(all_samples)} groups (x{k_tapes}={len(all_samples)*k_tapes} 12.8s rollouts), '
          f'br_vs_safe@6.4s={int(c_br64.sum())} ({100*c_br64.mean():.1f}%), '
          f'seal_vs_open@6.4s={int(c_seal64.sum())} ({100*c_seal64.mean():.1f}%), '
          f'seal_vs_open@12.8s={int(c_seal128.sum())} ({100*c_seal128.mean():.1f}%), '
          f'kinds={(kind==0).sum()}/{(kind==1).sum()}/{(kind==2).sum()}', flush=True)


def load_spatial_hjepa(world_path: str, device: torch.device):
    ck = torch.load(world_path, map_location='cpu', weights_only=False)
    cfg = SpatialHJEPAConfig.from_dict(ck['config'])
    m = SpatialHJEPA(cfg).to(device)
    m.load_state_dict(ck['model'])
    m.eval()
    return m, cfg


def train_spatial_hjepa(real_cam_tr: str, real_lid_tr: str, cf_tr: str, out_dir: str,
                        real_cam_val: str = None, real_lid_val: str = None, cf_val: str = None,
                        use_l3: bool = False, steps: int = 8000, batch_real: int = 12, batch_cf: int = 6,
                        cf_weight: float = 1.5, l2_weight: float = 1.0, l3_weight: float = 1.0,
                        cf_noise: float = 0.0, cf_noise_l1: float = None, l1_grad_scale: float = 1.0,
                        l1_circ_conv: bool = False, l1_innov_weight: float = 0.0, l1_vel_weight: float = 0.0,
                        lr: float = 3e-4, warmup: int = 600, seed: int = 0):
    """Train 2-level (`use_l3=False`) or 3-level (`use_l3=True`) Pure-Latent Spatial H-JEPA end to end."""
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
    cf_hl1 = ccf['lid_hist_l1']
    cf_hl2 = ccf['lid_hist_l2']
    cf_hl3 = ccf['lid_hist_l3']
    cf_fl1 = ccf['lid_fut_l1']
    cf_fl2 = ccf['lid_fut_l2']
    cf_act = ccf['actions_all'].astype(np.float32)                     # (N, K, 48, 3)

    cfg = SpatialHJEPAConfig(
        lidar_sectors=int(cr_l['n_sectors']),
        lidar_dim=int(r_xl.shape[2]),
        use_l3=bool(use_l3),
        l1_grad_scale=float(l1_grad_scale),
        lidar_circ_conv=bool(l1_circ_conv),
        l1_innov_weight=float(l1_innov_weight),
        l1_vel_weight=float(l1_vel_weight),
    )
    noise_l1 = float(cf_noise) if cf_noise_l1 is None else float(cf_noise_l1)
    model = SpatialHJEPA(cfg).to(dev)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'SpatialHJEPA levels={3 if use_l3 else 2} params={n_params/1e6:.2f}M steps={steps} '
          f'cf_w={cf_weight} l2_w={l2_weight} l3_w={l3_weight} '
          f'l1_gs={cfg.l1_grad_scale} noise_l1={noise_l1} noise_hi={cf_noise} '
          f'circ={cfg.lidar_circ_conv} innov={cfg.l1_innov_weight} vel={cfg.l1_vel_weight}', flush=True)

    l1_steps, l2_steps, l3_steps = 8, 4, 2
    w_l1 = cfg.l1_history + l1_steps                                   # 12 L1 states
    # L2 clip: (l2_context + l2_steps - 1) * 4 + 1 = 21 L1 states (20 L1 actions)
    w_l2_l1 = (cfg.l2_context + l2_steps - 1) * cfg.l2_stride + 1      # 21
    # L3 clip: (l3_context + l3_steps - 1) * 16 + 1 = 49 L1 states (48 L1 actions = 19.2s)
    w_l3_l1 = (cfg.l3_context + l3_steps - 1) * (cfg.l2_stride * cfg.l3_stride) + 1   # 49

    r_val_l1 = _valid_window_starts(r_starts, w_l1)
    r_val_l2 = _valid_window_starts(r_starts, w_l2_l1)
    r_val_l3 = _valid_window_starts(r_starts, w_l3_l1) if use_l3 else None

    offs_l1 = np.arange(w_l1)[None]
    offs_l2_s = (np.arange(cfg.l2_context + l2_steps) * cfg.l2_stride)[None]
    offs_l2_a = np.arange(w_l2_l1 - 1)[None]
    offs_l3_s = (np.arange(cfg.l3_context + l3_steps) * (cfg.l2_stride * cfg.l3_stride))[None]
    offs_l3_a = np.arange(w_l3_l1 - 1)[None]

    val_real = None
    if real_cam_val and real_lid_val:
        vc_c, vc_l = np.load(real_cam_val), np.load(real_lid_val)
        v_st = vc_c['starts'].astype(np.int64)
        val_real = dict(
            xl=vc_l['lidar'], a=vc_c['actions'].astype(np.float32),
            p1=_valid_window_starts(v_st, w_l1)[::max(1, len(_valid_window_starts(v_st, w_l1)) // 128)],
            p2=_valid_window_starts(v_st, w_l2_l1)[::max(1, len(_valid_window_starts(v_st, w_l2_l1)) // 128)],
            p3=_valid_window_starts(v_st, w_l3_l1)[::max(1, len(_valid_window_starts(v_st, w_l3_l1)) // 96)] if use_l3 else None,
        )
    val_cf = np.load(cf_val) if cf_val else None

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=1e-3)
    rng = np.random.default_rng(seed)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    hist_log = []

    def _cf_slice_batch(src_hl1, src_hl2, src_hl3, src_fl1, src_fl2, src_act, idx):
        h1 = torch.from_numpy(src_hl1[idx].astype(np.float32)).to(dev, non_blocking=True)
        f1 = torch.from_numpy(src_fl1[idx].astype(np.float32)).to(dev, non_blocking=True)
        # actions_all has 16 hist (0..15) + 32 fut (16..47).
        # L1 needs 3 hist (-1.2..0s -> indices 13..15) + 8 fut (16..23) = indices 13..24 (11 actions)
        a1 = torch.from_numpy(src_act[idx][:, :, 13:24]).to(dev, non_blocking=True)

        h2 = torch.from_numpy(src_hl2[idx].astype(np.float32)).to(dev, non_blocking=True)
        f2 = torch.from_numpy(src_fl2[idx][:, :, :4].astype(np.float32)).to(dev, non_blocking=True)
        # L2 needs 4 hist (-1.6..0s -> indices 12..15) + 16 fut (16..31) = indices 12..32 (20 L1 actions = 5 L2 macros)
        a2 = torch.from_numpy(src_act[idx][:, :, 12:32]).to(dev, non_blocking=True)

        if use_l3:
            h3 = torch.from_numpy(src_hl3[idx].astype(np.float32)).to(dev, non_blocking=True)
            # L3 futures at 6.4s (s2=3) and 12.8s (s2=7)
            f3 = torch.from_numpy(src_fl2[idx][:, :, [3, 7]].astype(np.float32)).to(dev, non_blocking=True)
            # L3 needs 16 hist (0..15) + 32 fut (16..47) = all 48 L1 actions = 3 L3 macros
            a3 = torch.from_numpy(src_act[idx]).to(dev, non_blocking=True)
        else:
            h3 = f3 = a3 = None
        return h1, f1, a1, h2, f2, a2, h3, f3, a3

    for step in range(1, steps + 1):
        if step <= warmup:
            lr_s = lr * step / max(warmup, 1)
        else:
            prog = (step - warmup) / max(steps - warmup, 1)
            lr_s = lr * (0.05 + 0.475 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg['lr'] = lr_s

        # Real Genesis batches for L1, L2, (and L3)
        p1 = r_val_l1[rng.integers(len(r_val_l1), size=batch_real)]
        i1 = p1[:, None] + offs_l1
        r_xl1 = torch.from_numpy(r_xl[i1].astype(np.float32)).to(dev, non_blocking=True)
        r_a1 = torch.from_numpy(r_a[i1[:, :-1]]).to(dev, non_blocking=True)

        p2 = r_val_l2[rng.integers(len(r_val_l2), size=batch_real)]
        r_xl2 = torch.from_numpy(r_xl[p2[:, None] + offs_l2_s].astype(np.float32)).to(dev, non_blocking=True)
        r_a2 = torch.from_numpy(r_a[p2[:, None] + offs_l2_a]).to(dev, non_blocking=True)

        if use_l3:
            p3 = r_val_l3[rng.integers(len(r_val_l3), size=batch_real)]
            r_xl3 = torch.from_numpy(r_xl[p3[:, None] + offs_l3_s].astype(np.float32)).to(dev, non_blocking=True)
            r_a3 = torch.from_numpy(r_a[p3[:, None] + offs_l3_a]).to(dev, non_blocking=True)
        else:
            r_xl3 = r_a3 = None

        c_idx = rng.integers(len(cf_hl1), size=batch_cf)
        h1, f1, a1, h2, f2, a2, h3, f3, a3 = _cf_slice_batch(
            cf_hl1, cf_hl2, cf_hl3, cf_fl1, cf_fl2, cf_act, c_idx)
        if noise_l1 > 0.0:
            h1 = h1 + torch.randn_like(h1) * noise_l1
        if cf_noise > 0.0:
            # Mild pure-latent sensor jitter on 2-D kinematic CF scans to match 500-Hz Genesis body pitch/roll
            h2 = h2 + torch.randn_like(h2) * cf_noise
            if h3 is not None:
                h3 = h3 + torch.randn_like(h3) * cf_noise

        with torch.autocast('cuda', dtype=torch.bfloat16):
            terms = hjepa_joint_step_losses(
                model, r_xl1, r_a1, r_xl2, r_a2, h1, f1, a1, h2, f2, a2,
                r_xl_l3=r_xl3, r_a_l3=r_a3, cf_hist_l3=h3, cf_fut_l3=f3, cf_a_l3=a3,
                l1_steps=l1_steps, l2_steps=l2_steps, l3_steps=l3_steps,
                cf_weight=cf_weight, l2_weight=l2_weight, l3_weight=l3_weight,
            )
            loss = terms['world']

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        model.update_ema()

        if step % 1000 == 0 or step == steps:
            row = dict(
                step=step, elapsed_s=round(time.time() - t0, 1),
                l1_ro=round(float(terms['l1_ro'].detach()), 4),
                l1_cf=round(float(terms['l1_cf'].detach()), 4),
                l2_ro=round(float(terms['l2_ro'].detach()), 4),
                l2_cf=round(float(terms['l2_cf'].detach()), 4),
                sig=round(float(terms['sigreg'].detach()), 4),
            )
            if use_l3:
                row['l3_ro'] = round(float(terms['l3_ro'].detach()), 4)
                row['l3_cf'] = round(float(terms['l3_cf'].detach()), 4)

            model.eval()
            with torch.no_grad():
                if val_real is not None and val_cf is not None:
                    v_l1_ro, v_l2_ro, v_l2_cf, v_l3_ro, v_l3_cf = [], [], [], [], []
                    v_n = min(len(val_cf['lid_hist_l1']), 96)
                    for j in range(0, v_n, 16):
                        idx_v = np.arange(j, min(j + 16, v_n))
                        vh1, vf1, va1, vh2, vf2, va2, vh3, vf3, va3 = _cf_slice_batch(
                            val_cf['lid_hist_l1'], val_cf['lid_hist_l2'], val_cf['lid_hist_l3'],
                            val_cf['lid_fut_l1'], val_cf['lid_fut_l2'], val_cf['actions_all'].astype(np.float32), idx_v)
                        vp1 = val_real['p1'][:len(idx_v)]
                        vp2 = val_real['p2'][:len(idx_v)]
                        vr_xl1 = torch.from_numpy(val_real['xl'][vp1[:, None] + offs_l1].astype(np.float32)).to(dev)
                        vr_a1 = torch.from_numpy(val_real['a'][(vp1[:, None] + offs_l1)[:, :-1]]).to(dev)
                        vr_xl2 = torch.from_numpy(val_real['xl'][vp2[:, None] + offs_l2_s].astype(np.float32)).to(dev)
                        vr_a2 = torch.from_numpy(val_real['a'][vp2[:, None] + offs_l2_a]).to(dev)
                        if use_l3:
                            vp3 = val_real['p3'][:len(idx_v)]
                            vr_xl3 = torch.from_numpy(val_real['xl'][vp3[:, None] + offs_l3_s].astype(np.float32)).to(dev)
                            vr_a3 = torch.from_numpy(val_real['a'][vp3[:, None] + offs_l3_a]).to(dev)
                        else:
                            vr_xl3 = vr_a3 = None
                        with torch.autocast('cuda', dtype=torch.bfloat16):
                            vt = hjepa_joint_step_losses(
                                model, vr_xl1, vr_a1, vr_xl2, vr_a2, vh1, vf1, va1, vh2, vf2, va2,
                                r_xl_l3=vr_xl3, r_a_l3=vr_a3, cf_hist_l3=vh3, cf_fut_l3=vf3, cf_a_l3=va3,
                                l1_steps=l1_steps, l2_steps=l2_steps, l3_steps=l3_steps,
                                cf_weight=cf_weight, l2_weight=l2_weight, l3_weight=l3_weight,
                            )
                        v_l1_ro.append(float(vt['l1_ro'].detach()))
                        v_l2_ro.append(float(vt['l2_ro'].detach()))
                        v_l2_cf.append(float(vt['l2_cf'].detach()))
                        if use_l3:
                            v_l3_ro.append(float(vt['l3_ro'].detach()))
                            v_l3_cf.append(float(vt['l3_cf'].detach()))
                    row['v_l1_ro'] = round(float(np.mean(v_l1_ro)), 4)
                    row['v_l2_ro'] = round(float(np.mean(v_l2_ro)), 4)
                    row['v_l2_cf'] = round(float(np.mean(v_l2_cf)), 4)
                    if use_l3:
                        row['v_l3_ro'] = round(float(np.mean(v_l3_ro)), 4)
                        row['v_l3_cf'] = round(float(np.mean(v_l3_cf)), 4)
            model.train()
            hist_log.append(row)
            msg = (f'step {step:5d}/{steps} ({row["elapsed_s"]:.0f}s) '
                   f'l1={row["l1_ro"]:.3f}/{row["l1_cf"]:.3f} l2={row["l2_ro"]:.3f}/{row["l2_cf"]:.3f} sig={row["sig"]:.3f}')
            if use_l3:
                msg += f' l3={row["l3_ro"]:.3f}/{row["l3_cf"]:.3f}'
            if 'v_l2_cf' in row:
                msg += f' | vl1={row["v_l1_ro"]:.3f} vl2={row["v_l2_ro"]:.3f}/{row["v_l2_cf"]:.3f}'
                if use_l3:
                    msg += f' vl3={row["v_l3_ro"]:.3f}/{row["v_l3_cf"]:.3f}'
            print(msg, flush=True)
            if step % 2000 == 0 or step == steps:
                torch.save(dict(config=cfg.to_dict(), model=model.state_dict(), step=step, seed=seed,
                                history=hist_log), out / 'world.pt')
                (out / 'train_log.json').write_text(json.dumps(hist_log, indent=1) + '\n')

    print(f'saved {out / "world.pt"}', flush=True)


def _train_clearance_net(Z_flat, G_flat, B_flat, S_flat, Z_cf, G_cf, n_tok, d_z, dev, epochs=25, seed=0,
                         breach_m: float = BREACH_RISK_M, soft_m: float = SOFT_RISK_M):
    """Train `Clearance360Readout` strictly on frozen latents with pairwise counterfactual ranking."""
    torch.manual_seed(seed)
    net = Clearance360Readout(n_tok, d_z).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
    n_flat, n_cf = len(Z_flat), len(Z_cf)
    crit_lo = min(float(breach_m), 0.20)
    crit_hi = max(float(soft_m), crit_lo + 0.15)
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
            pg, lb, ls = net(zb)
            w = 1.0 + 3.0 * sb + 4.0 * bb
            l_gap = (w * F.smooth_l1_loss(pg, gb, reduction='none', beta=0.15)).mean()
            l_br = F.binary_cross_entropy_with_logits(lb, bb)
            l_sf = F.binary_cross_entropy_with_logits(ls, sb)

            if cf_ptr + 32 > n_cf:
                cf_perm = torch.randperm(n_cf)
                cf_ptr = 0
            ci = cf_perm[cf_ptr:cf_ptr + 32]
            cf_ptr += 32
            zc = Z_cf[ci].to(dev, non_blocking=True)
            gc = G_cf[ci].to(dev, non_blocking=True)
            pg_c, lb_c, _ = net(zc)
            dg = gc[:, :, None, :] - gc[:, None, :, :]
            dpg = pg_c[:, :, None, :] - pg_c[:, None, :, :]
            dlb = lb_c[:, None, :, :] - lb_c[:, :, None, :]
            l_rg = F.smooth_l1_loss(dpg, dg, beta=0.15)
            crit = (gc[:, None, :, :] < crit_lo) & (gc[:, :, None, :] > crit_hi)
            l_rb = F.softplus(1.5 - dlb[crit]).mean() if crit.any() else l_rg.new_zeros(())
            loss = 2.0 * l_gap + l_br + l_sf + 1.0 * l_rg + 0.5 * l_rb
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    return net.eval()


def _train_sealed_net(Z_cf, GD_cf, SL_cf, EX_cf, n_tok, d_z, dev, epochs=30, seed=0):
    """Train `TerminalSealedReadout` strictly on frozen coarse CF latents with pairwise unsealed-vs-sealed ranking."""
    torch.manual_seed(seed)
    net = TerminalSealedReadout(n_tok, d_z).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
    n_cf = len(Z_cf)
    for _ in range(epochs):
        perm = torch.randperm(n_cf)
        for j in range(0, n_cf, 32):
            ci = perm[j:j + 32]
            zc = Z_cf[ci].to(dev, non_blocking=True)                    # (Bc, K, S, N, D)
            gd = GD_cf[ci].to(dev, non_blocking=True)                   # (Bc, K, S, 3)
            sl = SL_cf[ci].to(dev, non_blocking=True)                   # (Bc, K, S) float
            ex = EX_cf[ci].to(dev, non_blocking=True)                   # (Bc, K, S) float
            l_sl, p_ex = net(zc, gd)
            loss_bce = F.binary_cross_entropy_with_logits(l_sl, sl)
            loss_ex = F.smooth_l1_loss(p_ex, ex, beta=0.5)
            # Pairwise ranking whenever branch b is sealed and branch a is unsealed at same step!
            dl = l_sl[:, None, :, :] - l_sl[:, :, None, :]              # >0 means b higher sealed logit than a
            crit = (sl[:, None, :, :] > 0.5) & (sl[:, :, None, :] < 0.5)
            l_rank = F.softplus(1.5 - dl[crit]).mean() if crit.any() else loss_bce.new_zeros(())
            loss = loss_bce + 0.5 * loss_ex + 0.75 * l_rank
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    return net.eval()


def fit_eval_hjepa_readouts(world_path: str, tr_cam: str, tr_lid: str, cf_tr: str,
                            ev_cam: str, ev_lid: str, cf_val: str,
                            save_readouts: str, out_json: str = None, epochs: int = 25, seed: int = 0,
                            breach_m: float = BREACH_RISK_M, soft_m: float = SOFT_RISK_M):
    """Fit frozen-latent L1/L2/(L3) clearance & terminal-sealed readouts and evaluate on untouched
    real Genesis `TEST` + held-out disjoint counterfactual branches (`normal` vs `zero_act`)."""
    dev = torch.device('cuda')
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    model, cfg = load_spatial_hjepa(world_path, dev)
    for p in model.parameters():
        p.requires_grad_(False)

    ct_c, ct_l = np.load(tr_cam), np.load(tr_lid)
    tr_xl = ct_l['lidar']
    tr_a = ct_c['actions'].astype(np.float32)
    tr_starts = ct_c['starts'].astype(np.int64)
    n_sec = int(ct_l['n_sectors'])
    lid_mean, lid_spread = ct_l['mean'].astype(np.float32), ct_l['spread'].astype(np.float32)

    tr_gap_all, _, _ = _clearance360_targets(
        ct_c['pose'], ct_c['walkers_xy'], tr_xl, lid_mean, lid_spread, n_sec)
    tr_br_all = (tr_gap_all < breach_m).astype(np.float32)
    tr_sf_all = (tr_gap_all < soft_m).astype(np.float32)

    # 1. Collect frozen real Genesis L1 (0.4..3.2s) & L2 (1.6..6.4s) latents
    w1 = cfg.l1_history + 8
    p1_tr = _valid_window_starts(tr_starts, w1)[::max(1, len(_valid_window_starts(tr_starts, w1)) // 8000)]
    offs1 = np.arange(w1)[None]
    z1r, g1r, b1r, s1r = [], [], [], []
    with torch.no_grad():
        for j in range(0, len(p1_tr), 128):
            pb = p1_tr[j:j + 128]
            idx = pb[:, None] + offs1
            zh = model.encode_l1(torch.from_numpy(tr_xl[idx[:, :cfg.l1_history]].astype(np.float32)).to(dev), target=False).float()
            ab = torch.from_numpy(tr_a[idx[:, :-1]]).to(dev)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                ro = model.l1.rollout_latent(zh, ab, 8).float()
            t0 = pb + (cfg.l1_history - 1)
            z1r.append(zh[:, -1].cpu()); g1r.append(tr_gap_all[t0]); b1r.append(tr_br_all[t0]); s1r.append(tr_sf_all[t0])
            for k in (1, 2, 4, 6, 8):
                z1r.append(ro[:, k - 1].cpu()); g1r.append(tr_gap_all[t0 + k]); b1r.append(tr_br_all[t0 + k]); s1r.append(tr_sf_all[t0 + k])

    w2_l1 = (cfg.l2_context + 4 - 1) * cfg.l2_stride + 1               # 21
    p2_tr = _valid_window_starts(tr_starts, w2_l1)[::max(1, len(_valid_window_starts(tr_starts, w2_l1)) // 8000)]
    offs2_s = (np.arange(cfg.l2_context) * cfg.l2_stride)[None]
    offs2_a = np.arange(w2_l1 - 1)[None]
    z2r, g2r, b2r, s2r = [], [], [], []
    with torch.no_grad():
        for j in range(0, len(p2_tr), 128):
            pb = p2_tr[j:j + 128]
            zh2 = model.encode_l2(torch.from_numpy(tr_xl[pb[:, None] + offs2_s].astype(np.float32)).to(dev), target=False).float()
            ab2 = torch.from_numpy(tr_a[pb[:, None] + offs2_a]).to(dev)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                m2 = model.l2.encode_macro(ab2)
                ro2 = model.l2.rollout(zh2, m2, 4).float()
            t0 = pb + (cfg.l2_context - 1) * cfg.l2_stride
            z2r.append(zh2[:, -1].cpu()); g2r.append(tr_gap_all[t0]); b2r.append(tr_br_all[t0]); s2r.append(tr_sf_all[t0])
            for k2 in (1, 2, 3, 4):
                tk = t0 + k2 * cfg.l2_stride
                # Min clearance across the 4 L1 frames ending at tk
                g_min = np.minimum.reduce([tr_gap_all[tk - d] for d in range(cfg.l2_stride)])
                z2r.append(ro2[:, k2 - 1].cpu())
                g2r.append(g_min)
                b2r.append((g_min < breach_m).astype(np.float32))
                s2r.append((g_min < soft_m).astype(np.float32))

    # 2. Collect frozen counterfactual branch rollouts (L1, L2, and optionally L3)
    ccf = np.load(cf_tr)
    n_cf, k_br = ccf['gap_l1'].shape[:2]
    z1cf_l, z2cf_l, z3cf_l = [], [], []
    with torch.no_grad():
        for j in range(0, n_cf, 32):
            bs = min(32, n_cf - j)
            act = torch.from_numpy(ccf['actions_all'][j:j + bs].astype(np.float32)).to(dev)

            zh1 = model.encode_l1(torch.from_numpy(ccf['lid_hist_l1'][j:j + bs].astype(np.float32)).to(dev), target=False).float()
            zh1_r = zh1[:, None].expand(bs, k_br, cfg.l1_history, n_sec, cfg.z_dim).reshape(bs * k_br, cfg.l1_history, n_sec, cfg.z_dim)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                ro1 = model.l1.rollout_latent(zh1_r, act[:, :, 13:24].reshape(bs * k_br, -1, 3), 8).float()
            z1cf_l.append(ro1.reshape(bs, k_br, 8, n_sec, cfg.z_dim).cpu())

            zh2 = model.encode_l2(torch.from_numpy(ccf['lid_hist_l2'][j:j + bs].astype(np.float32)).to(dev), target=False).float()
            zh2_r = zh2[:, None].expand(bs, k_br, cfg.l2_context, n_sec, cfg.z_dim).reshape(bs * k_br, cfg.l2_context, n_sec, cfg.z_dim)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                m2 = model.l2.encode_macro(act[:, :, 12:32].reshape(bs * k_br, -1, 3))
                ro2 = model.l2.rollout(zh2_r, m2, 4).float()
            z2cf_l.append(ro2.reshape(bs, k_br, 4, n_sec, cfg.z_dim).cpu())

            if cfg.use_l3:
                zh3 = model.encode_l3(torch.from_numpy(ccf['lid_hist_l3'][j:j + bs].astype(np.float32)).to(dev), target=False).float()
                zh3_r = zh3[:, None].expand(bs, k_br, cfg.l3_context, n_sec, cfg.z_dim).reshape(bs * k_br, cfg.l3_context, n_sec, cfg.z_dim)
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    m3 = model.encode_macros_l3(act.reshape(bs * k_br, -1, 3))
                    ro3 = model.l3.rollout(zh3_r, m3, 2).float()
                z3cf_l.append(ro3.reshape(bs, k_br, 2, n_sec, cfg.z_dim).cpu())

    Z1_cf = torch.cat(z1cf_l, dim=0)
    G1_cf = torch.from_numpy(ccf['gap_l1'].astype(np.float32))
    Z2_cf = torch.cat(z2cf_l, dim=0)
    G2_cf = torch.from_numpy(ccf['gap_l2'][:, :, :4].astype(np.float32))
    GD2_cf = torch.from_numpy(ccf['goal_dir_l2'][:, :, :4].astype(np.float32))
    SL2_cf = torch.from_numpy(ccf['sealed_l2'][:, :, :4].astype(np.float32))
    EX2_cf = torch.from_numpy(ccf['excess_l2'][:, :, :4].astype(np.float32))

    l1_clear = _train_clearance_net(
        torch.cat((torch.cat(z1r), Z1_cf.reshape(-1, n_sec, cfg.z_dim))),
        torch.cat((torch.from_numpy(np.concatenate(g1r)), G1_cf.reshape(-1))),
        torch.cat((torch.from_numpy(np.concatenate(b1r)), (G1_cf < breach_m).float().reshape(-1))),
        torch.cat((torch.from_numpy(np.concatenate(s1r)), (G1_cf < soft_m).float().reshape(-1))),
        Z1_cf, G1_cf, n_sec, cfg.z_dim, dev, epochs=epochs, seed=seed, breach_m=breach_m, soft_m=soft_m,
    )
    l2_clear = _train_clearance_net(
        torch.cat((torch.cat(z2r), Z2_cf.reshape(-1, n_sec, cfg.z_dim))),
        torch.cat((torch.from_numpy(np.concatenate(g2r)), G2_cf.reshape(-1))),
        torch.cat((torch.from_numpy(np.concatenate(b2r)), (G2_cf < breach_m).float().reshape(-1))),
        torch.cat((torch.from_numpy(np.concatenate(s2r)), (G2_cf < soft_m).float().reshape(-1))),
        Z2_cf, G2_cf, n_sec, cfg.z_dim, dev, epochs=epochs, seed=seed + 1, breach_m=breach_m, soft_m=soft_m,
    )
    l2_sealed = _train_sealed_net(Z2_cf, GD2_cf, SL2_cf, EX2_cf, n_sec, cfg.z_dim, dev, epochs=epochs + 5, seed=seed + 2)

    l3_clear = l3_sealed = None
    if cfg.use_l3:
        Z3_cf = torch.cat(z3cf_l, dim=0)                               # (N_cf, K, 2, 36, D)
        # Worst clearance over 0..6.4s (s2=0..3) and 6.4..12.8s (s2=4..7)
        g3_0 = ccf['gap_l2'][:, :, :4].min(axis=-1)
        g3_1 = ccf['gap_l2'][:, :, 4:8].min(axis=-1)
        G3_cf = torch.from_numpy(np.stack((g3_0, g3_1), axis=-1).astype(np.float32))
        GD3_cf = torch.from_numpy(ccf['goal_dir_l2'][:, :, [3, 7]].astype(np.float32))
        SL3_cf = torch.from_numpy(ccf['sealed_l2'][:, :, [3, 7]].astype(np.float32))
        EX3_cf = torch.from_numpy(ccf['excess_l2'][:, :, [3, 7]].astype(np.float32))
        l3_clear = _train_clearance_net(
            Z3_cf.reshape(-1, n_sec, cfg.z_dim), G3_cf.reshape(-1),
            (G3_cf < breach_m).float().reshape(-1), (G3_cf < soft_m).float().reshape(-1),
            Z3_cf, G3_cf, n_sec, cfg.z_dim, dev, epochs=epochs, seed=seed + 3, breach_m=breach_m, soft_m=soft_m,
        )
        l3_sealed = _train_sealed_net(Z3_cf, GD3_cf, SL3_cf, EX3_cf, n_sec, cfg.z_dim, dev, epochs=epochs + 5, seed=seed + 4)

    save_d = dict(
        l1_clear=l1_clear.state_dict(),
        l2_clear=l2_clear.state_dict(),
        l2_sealed=l2_sealed.state_dict(),
        l3_clear=l3_clear.state_dict() if l3_clear is not None else None,
        l3_sealed=l3_sealed.state_dict() if l3_sealed is not None else None,
        n_tok=n_sec, d_z=cfg.z_dim, n_sectors=n_sec, use_l3=bool(cfg.use_l3),
        breach_m=float(breach_m), soft_m=float(soft_m),
        lid_mean=lid_mean, lid_spread=lid_spread, world=str(world_path),
    )
    sp = Path(save_readouts)
    sp.parent.mkdir(parents=True, exist_ok=True)
    torch.save(save_d, sp)

    # 3. Evaluate on untouched real Genesis TEST (L1 @ 0.4/1.6/3.2s and L2 @ 1.6/3.2/4.8/6.4s)
    ce_c, ce_l = np.load(ev_cam), np.load(ev_lid)
    ev_xl = ce_l['lidar']
    ev_a = ce_c['actions'].astype(np.float32)
    ev_st = ce_c['starts'].astype(np.int64)
    ev_gap, _, _ = _clearance360_targets(
        ce_c['pose'], ce_c['walkers_xy'], ev_xl, lid_mean, lid_spread, n_sec)
    ev_br = (ev_gap < breach_m).astype(np.float32)
    ev_sf = (ev_gap < soft_m).astype(np.float32)

    p1_ev = _valid_window_starts(ev_st, w1)[::max(1, len(_valid_window_starts(ev_st, w1)) // 2500)]
    p2_ev = _valid_window_starts(ev_st, w2_l1)[::max(1, len(_valid_window_starts(ev_st, w2_l1)) // 2500)]

    def _sum_cl(pg, tg, lb, tb, ls, ts):
        pb_p = 1.0 / (1.0 + np.exp(-np.clip(lb, -20.0, 20.0)))
        return dict(
            gap_r2=round(float(1.0 - np.mean((pg - tg) ** 2) / max(np.var(tg), 1e-8)), 4),
            gap_mae_m=round(float(np.mean(np.abs(pg - tg))), 4),
            breach_auroc=round(_auroc(lb, tb), 4),
            breach_brier=round(float(np.mean((pb_p - tb) ** 2)), 4),
            breach_p_mean=round(float(pb_p.mean()), 4),
            breach_rate=round(float(tb.mean()), 4),
            soft_auroc=round(_auroc(ls, ts), 4),
        )

    test_l1, test_l2 = {}, {}
    for mode in ('normal', 'zero_act'):
        acc1 = {k: [[] for _ in range(6)] for k in (1, 4, 8)}
        with torch.no_grad():
            for j in range(0, len(p1_ev), 128):
                pb = p1_ev[j:j + 128]
                idx = pb[:, None] + offs1
                zh = model.encode_l1(torch.from_numpy(ev_xl[idx[:, :cfg.l1_history]].astype(np.float32)).to(dev), target=False).float()
                ab = torch.from_numpy(ev_a[idx[:, :-1]]).to(dev)
                if mode == 'zero_act':
                    ab = torch.zeros_like(ab)
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    ro = model.l1.rollout_latent(zh, ab, 8).float()
                t0 = pb + (cfg.l1_history - 1)
                for k in (1, 4, 8):
                    pg, lb, ls = l1_clear(ro[:, k - 1])
                    for qi, arr in enumerate((pg.cpu().numpy(), ev_gap[t0 + k], lb.cpu().numpy(), ev_br[t0 + k], ls.cpu().numpy(), ev_sf[t0 + k])):
                        acc1[k][qi].append(arr)
        test_l1[mode] = {str(k): _sum_cl(*[np.concatenate(a) for a in acc1[k]]) for k in (1, 4, 8)}

        acc2 = {k: [[] for _ in range(6)] for k in (1, 2, 3, 4)}
        with torch.no_grad():
            for j in range(0, len(p2_ev), 128):
                pb = p2_ev[j:j + 128]
                zh2 = model.encode_l2(torch.from_numpy(ev_xl[pb[:, None] + offs2_s].astype(np.float32)).to(dev), target=False).float()
                ab2 = torch.from_numpy(ev_a[pb[:, None] + offs2_a]).to(dev)
                if mode == 'zero_act':
                    ab2 = torch.zeros_like(ab2)
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    m2 = model.l2.encode_macro(ab2)
                    ro2 = model.l2.rollout(zh2, m2, 4).float()
                t0 = pb + (cfg.l2_context - 1) * cfg.l2_stride
                for k2 in (1, 2, 3, 4):
                    tk = t0 + k2 * cfg.l2_stride
                    g_min = np.minimum.reduce([ev_gap[tk - d] for d in range(cfg.l2_stride)])
                    pg, lb, ls = l2_clear(ro2[:, k2 - 1])
                    for qi, arr in enumerate((pg.cpu().numpy(), g_min, lb.cpu().numpy(), (g_min < breach_m).astype(np.float32),
                                              ls.cpu().numpy(), (g_min < soft_m).astype(np.float32))):
                        acc2[k2][qi].append(arr)
        test_l2[mode] = {f'{k2*1.6:.1f}s': _sum_cl(*[np.concatenate(a) for a in acc2[k2]]) for k2 in (1, 2, 3, 4)}

    # 4. Evaluate on held-out disjoint 12.8s counterfactual branches (L1 breach, L2 breach + sealed@6.4s, L3 sealed@6.4/12.8s)
    vcf = np.load(cf_val)
    nv, kv = vcf['gap_l1'].shape[:2]
    cf_eval = {}
    for mode in ('normal', 'zero_act'):
        pb1_l, pg1_l, pb2_l, pg2_l, sl2_l, ex2_l, cos2_l, diff2_l = [], [], [], [], [], [], [], []
        pb3_l, sl3_l, ex3_l, cos3_l, diff3_l = [], [], [], [], []
        with torch.no_grad():
            for j in range(0, nv, 32):
                bs = min(32, nv - j)
                act = torch.from_numpy(vcf['actions_all'][j:j + bs].astype(np.float32)).to(dev)
                if mode == 'zero_act':
                    act = act.clone()
                    act[:, :, 16:] = 0.0

                zh1 = model.encode_l1(torch.from_numpy(vcf['lid_hist_l1'][j:j + bs].astype(np.float32)).to(dev), target=False).float()
                zh1_r = zh1[:, None].expand(bs, kv, cfg.l1_history, n_sec, cfg.z_dim).reshape(bs * kv, cfg.l1_history, n_sec, cfg.z_dim)
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    ro1 = model.l1.rollout_latent(zh1_r, act[:, :, 13:24].reshape(bs * kv, -1, 3), 8).float()
                ro1 = ro1.reshape(bs, kv, 8, n_sec, cfg.z_dim)
                pg1, lb1, _ = l1_clear(ro1)
                pg1_l.append(pg1.cpu().numpy()); pb1_l.append(torch.sigmoid(lb1).cpu().numpy())

                zh2 = model.encode_l2(torch.from_numpy(vcf['lid_hist_l2'][j:j + bs].astype(np.float32)).to(dev), target=False).float()
                zh2_r = zh2[:, None].expand(bs, kv, cfg.l2_context, n_sec, cfg.z_dim).reshape(bs * kv, cfg.l2_context, n_sec, cfg.z_dim)
                f2_x = torch.from_numpy(vcf['lid_fut_l2'][j:j + bs, :, :4].astype(np.float32)).to(dev)
                zt2 = model.encode_l2(f2_x.reshape(bs * kv, 4, n_sec, cfg.lidar_dim), target=False).float().reshape(bs, kv, 4, n_sec, cfg.z_dim)
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    m2 = model.l2.encode_macro(act[:, :, 12:32].reshape(bs * kv, -1, 3))
                    ro2 = model.l2.rollout(zh2_r, m2, 4).float().reshape(bs, kv, 4, n_sec, cfg.z_dim)
                cos2_l.append(F.cosine_similarity(ro2, zt2, dim=-1).mean(dim=(1, 2, 3)).cpu().numpy())
                diff2_l.append(F.cosine_similarity((ro2[:, 0] - ro2[:, 1]).reshape(bs, -1), (zt2[:, 0] - zt2[:, 1]).reshape(bs, -1), dim=-1).cpu().numpy())
                pg2, lb2, _ = l2_clear(ro2)
                gd2 = torch.from_numpy(vcf['goal_dir_l2'][j:j + bs, :, :4].astype(np.float32)).to(dev)
                lsl2, pex2 = l2_sealed(ro2, gd2)
                pg2_l.append(pg2.cpu().numpy()); pb2_l.append(torch.sigmoid(lb2).cpu().numpy())
                sl2_l.append(torch.sigmoid(lsl2).cpu().numpy()); ex2_l.append(pex2.cpu().numpy())

                if cfg.use_l3:
                    zh3 = model.encode_l3(torch.from_numpy(vcf['lid_hist_l3'][j:j + bs].astype(np.float32)).to(dev), target=False).float()
                    zh3_r = zh3[:, None].expand(bs, kv, cfg.l3_context, n_sec, cfg.z_dim).reshape(bs * kv, cfg.l3_context, n_sec, cfg.z_dim)
                    f3_x = torch.from_numpy(vcf['lid_fut_l2'][j:j + bs, :, [3, 7]].astype(np.float32)).to(dev)
                    zt3 = model.encode_l3(f3_x.reshape(bs * kv, 2, n_sec, cfg.lidar_dim), target=False).float().reshape(bs, kv, 2, n_sec, cfg.z_dim)
                    with torch.autocast('cuda', dtype=torch.bfloat16):
                        m3 = model.encode_macros_l3(act.reshape(bs * kv, -1, 3))
                        ro3 = model.l3.rollout(zh3_r, m3, 2).float().reshape(bs, kv, 2, n_sec, cfg.z_dim)
                    cos3_l.append(F.cosine_similarity(ro3, zt3, dim=-1).mean(dim=(1, 2, 3)).cpu().numpy())
                    diff3_l.append(F.cosine_similarity((ro3[:, 0] - ro3[:, 1]).reshape(bs, -1), (zt3[:, 0] - zt3[:, 1]).reshape(bs, -1), dim=-1).cpu().numpy())
                    _, lb3, _ = l3_clear(ro3)
                    gd3 = torch.from_numpy(vcf['goal_dir_l2'][j:j + bs, :, [3, 7]].astype(np.float32)).to(dev)
                    lsl3, pex3 = l3_sealed(ro3, gd3)
                    pb3_l.append(torch.sigmoid(lb3).cpu().numpy())
                    sl3_l.append(torch.sigmoid(lsl3).cpu().numpy()); ex3_l.append(pex3.cpu().numpy())

        pb1, pg1 = np.concatenate(pb1_l), np.concatenate(pg1_l)
        pb2, pg2 = np.concatenate(pb2_l), np.concatenate(pg2_l)
        sl2, ex2 = np.concatenate(sl2_l), np.concatenate(ex2_l)
        g1_t = vcf['gap_l1']; g2_t = vcf['gap_l2'][:, :, :4]; sl2_t = vcf['sealed_l2'][:, :, :4].astype(np.float32)

        def _pair_acc_min(gt_min, score_max, lo=0.15, hi=0.40):
            ok = tot = 0
            for i in range(len(gt_min)):
                for a in range(kv):
                    for b in range(kv):
                        if gt_min[i, a] < lo and gt_min[i, b] > hi:
                            tot += 1
                            ok += int(score_max[i, a] > score_max[i, b])
            return round(ok / max(tot, 1), 4), int(tot)

        def _pair_acc_bin(gt_b, score_b):
            ok = tot = 0
            for i in range(len(gt_b)):
                for a in range(kv):
                    for b in range(kv):
                        if gt_b[i, a] > 0.5 and gt_b[i, b] < 0.5:
                            tot += 1
                            ok += int(score_b[i, a] > score_b[i, b])
            return round(ok / max(tot, 1), 4), int(tot)

        p1_acc, p1_n = _pair_acc_min(g1_t.min(axis=-1), pb1.max(axis=-1))
        p2_acc, p2_n = _pair_acc_min(g2_t.min(axis=-1), pb2.max(axis=-1))
        s64_acc, s64_n = _pair_acc_bin(sl2_t[:, :, 3], sl2[:, :, 3])
        m_out = dict(
            l1_pair_acc_32s=p1_acc, l1_pairs=p1_n,
            l2_latent_cos=round(float(np.mean(np.concatenate(cos2_l))), 4),
            l2_cf_diff_cos=round(float(np.mean(np.concatenate(diff2_l))), 4),
            l2_breach_auroc_64s=round(_auroc(pb2[:, :, 3].reshape(-1), (g2_t[:, :, 3] < breach_m).reshape(-1)), 4),
            l2_pair_acc_64s=p2_acc, l2_pairs=p2_n,
            l2_sealed_auroc_64s=round(_auroc(sl2[:, :, 3].reshape(-1), sl2_t[:, :, 3].reshape(-1)), 4),
            l2_pair_acc_sealed_64s=s64_acc, l2_sealed_pairs=s64_n,
            l2_sealed_p_mean=round(float(sl2[:, :, 3].mean()), 4),
            l2_sealed_rate=round(float(sl2_t[:, :, 3].mean()), 4),
        )
        if cfg.use_l3:
            sl3 = np.concatenate(sl3_l)
            sl3_t = vcf['sealed_l2'][:, :, [3, 7]].astype(np.float32)
            s3_64_acc, _ = _pair_acc_bin(sl3_t[:, :, 0], sl3[:, :, 0])
            s3_128_acc, s3_128_n = _pair_acc_bin(sl3_t[:, :, 1], sl3[:, :, 1])
            m_out.update(
                l3_latent_cos=round(float(np.mean(np.concatenate(cos3_l))), 4),
                l3_cf_diff_cos=round(float(np.mean(np.concatenate(diff3_l))), 4),
                l3_sealed_auroc_64s=round(_auroc(sl3[:, :, 0].reshape(-1), sl3_t[:, :, 0].reshape(-1)), 4),
                l3_pair_acc_sealed_64s=s3_64_acc,
                l3_sealed_auroc_128s=round(_auroc(sl3[:, :, 1].reshape(-1), sl3_t[:, :, 1].reshape(-1)), 4),
                l3_pair_acc_sealed_128s=s3_128_acc,
                l3_sealed_pairs_128s=s3_128_n,
            )
        cf_eval[mode] = m_out

    out = dict(world=str(world_path), readouts=str(save_readouts), levels=3 if cfg.use_l3 else 2,
               test_l1=test_l1, test_l2=test_l2, cf_val=cf_eval)
    if out_json:
        Path(out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(out_json).write_text(json.dumps(out, indent=1) + '\n')
    return out


def fit_eval_total_readouts(world_path: str, tr_cam: str, tr_lid: str, cf_tr: str,
                            ev_cam: str, ev_lid: str, cf_val: str,
                            save_readouts: str, out_json: str = None, epochs: int = 25, seed: int = 0,
                            breach_m: float = 0.08, soft_m: float = 0.20):
    """Fit 100% self-supervised frozen-latent total-obstacle-clearance (`min(wall, walker)`) readouts
    strictly from raw onboard 360° LiDAR scans — ZERO floorplan map, ZERO walker `(x, y)` labels!"""
    from go2nav.planning.mapfree_hjepa import lidar_total_clearance_from_norm

    dev = torch.device('cuda')
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    model, cfg = load_spatial_hjepa(world_path, dev)
    for p in model.parameters():
        p.requires_grad_(False)

    ct_c, ct_l = np.load(tr_cam), np.load(tr_lid)
    tr_xl = ct_l['lidar']
    tr_a = ct_c['actions'].astype(np.float32)
    tr_starts = ct_c['starts'].astype(np.int64)
    n_sec = int(ct_l['n_sectors'])
    lid_mean, lid_spread = ct_l['mean'].astype(np.float32), ct_l['spread'].astype(np.float32)

    # Strictly self-supervised total obstacle clearance from raw LiDAR scans
    tr_gap_all = lidar_total_clearance_from_norm(tr_xl, lid_mean, lid_spread)
    tr_br_all = (tr_gap_all < breach_m).astype(np.float32)
    tr_sf_all = (tr_gap_all < soft_m).astype(np.float32)

    w1 = cfg.l1_history + 8
    p1_tr = _valid_window_starts(tr_starts, w1)[::max(1, len(_valid_window_starts(tr_starts, w1)) // 8000)]
    offs1 = np.arange(w1)[None]
    z1r, g1r, b1r, s1r = [], [], [], []
    with torch.no_grad():
        for j in range(0, len(p1_tr), 128):
            pb = p1_tr[j:j + 128]
            idx = pb[:, None] + offs1
            zh = model.encode_l1(torch.from_numpy(tr_xl[idx[:, :cfg.l1_history]].astype(np.float32)).to(dev), target=False).float()
            ab = torch.from_numpy(tr_a[idx[:, :-1]]).to(dev)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                ro = model.l1.rollout_latent(zh, ab, 8).float()
            t0 = pb + (cfg.l1_history - 1)
            z1r.append(zh[:, -1].cpu()); g1r.append(tr_gap_all[t0]); b1r.append(tr_br_all[t0]); s1r.append(tr_sf_all[t0])
            for k in (1, 2, 4, 6, 8):
                z1r.append(ro[:, k - 1].cpu()); g1r.append(tr_gap_all[t0 + k]); b1r.append(tr_br_all[t0 + k]); s1r.append(tr_sf_all[t0 + k])

    w2_l1 = (cfg.l2_context + 4 - 1) * cfg.l2_stride + 1
    p2_tr = _valid_window_starts(tr_starts, w2_l1)[::max(1, len(_valid_window_starts(tr_starts, w2_l1)) // 8000)]
    offs2_s = (np.arange(cfg.l2_context) * cfg.l2_stride)[None]
    offs2_a = np.arange(w2_l1 - 1)[None]
    z2r, g2r, b2r, s2r = [], [], [], []
    with torch.no_grad():
        for j in range(0, len(p2_tr), 128):
            pb = p2_tr[j:j + 128]
            zh2 = model.encode_l2(torch.from_numpy(tr_xl[pb[:, None] + offs2_s].astype(np.float32)).to(dev), target=False).float()
            ab2 = torch.from_numpy(tr_a[pb[:, None] + offs2_a]).to(dev)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                m2 = model.l2.encode_macro(ab2)
                ro2 = model.l2.rollout(zh2, m2, 4).float()
            t0 = pb + (cfg.l2_context - 1) * cfg.l2_stride
            z2r.append(zh2[:, -1].cpu()); g2r.append(tr_gap_all[t0]); b2r.append(tr_br_all[t0]); s2r.append(tr_sf_all[t0])
            for k2 in (1, 2, 3, 4):
                tk = t0 + k2 * cfg.l2_stride
                g_min = np.minimum.reduce([tr_gap_all[tk - d] for d in range(cfg.l2_stride)])
                z2r.append(ro2[:, k2 - 1].cpu()); g2r.append(g_min)
                b2r.append((g_min < breach_m).astype(np.float32))
                s2r.append((g_min < soft_m).astype(np.float32))

    # Counterfactual branch rollouts with strictly self-supervised raw LiDAR total clearance
    ccf = np.load(cf_tr)
    n_cf, k_br = ccf['lid_fut_l1'].shape[:2]
    g1_cf_np = lidar_total_clearance_from_norm(ccf['lid_fut_l1'], lid_mean, lid_spread)
    g2_cf_np = lidar_total_clearance_from_norm(ccf['lid_fut_l2'][:, :, :4], lid_mean, lid_spread)
    z1cf_l, z2cf_l = [], []
    with torch.no_grad():
        for j in range(0, n_cf, 32):
            bs = min(32, n_cf - j)
            act = torch.from_numpy(ccf['actions_all'][j:j + bs].astype(np.float32)).to(dev)
            zh1 = model.encode_l1(torch.from_numpy(ccf['lid_hist_l1'][j:j + bs].astype(np.float32)).to(dev), target=False).float()
            zh1_r = zh1[:, None].expand(bs, k_br, cfg.l1_history, n_sec, cfg.z_dim).reshape(bs * k_br, cfg.l1_history, n_sec, cfg.z_dim)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                ro1 = model.l1.rollout_latent(zh1_r, act[:, :, 13:24].reshape(bs * k_br, -1, 3), 8).float()
            z1cf_l.append(ro1.reshape(bs, k_br, 8, n_sec, cfg.z_dim).cpu())

            zh2 = model.encode_l2(torch.from_numpy(ccf['lid_hist_l2'][j:j + bs].astype(np.float32)).to(dev), target=False).float()
            zh2_r = zh2[:, None].expand(bs, k_br, cfg.l2_context, n_sec, cfg.z_dim).reshape(bs * k_br, cfg.l2_context, n_sec, cfg.z_dim)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                m2 = model.l2.encode_macro(act[:, :, 12:32].reshape(bs * k_br, -1, 3))
                ro2 = model.l2.rollout(zh2_r, m2, 4).float()
            z2cf_l.append(ro2.reshape(bs, k_br, 4, n_sec, cfg.z_dim).cpu())

    Z1_cf, G1_cf = torch.cat(z1cf_l, dim=0), torch.from_numpy(g1_cf_np)
    Z2_cf, G2_cf = torch.cat(z2cf_l, dim=0), torch.from_numpy(g2_cf_np)
    l1_total = _train_clearance_net(
        torch.cat((torch.cat(z1r), Z1_cf.reshape(-1, n_sec, cfg.z_dim))),
        torch.cat((torch.from_numpy(np.concatenate(g1r)), G1_cf.reshape(-1))),
        torch.cat((torch.from_numpy(np.concatenate(b1r)), (G1_cf < breach_m).float().reshape(-1))),
        torch.cat((torch.from_numpy(np.concatenate(s1r)), (G1_cf < soft_m).float().reshape(-1))),
        Z1_cf, G1_cf, n_sec, cfg.z_dim, dev, epochs=epochs, seed=seed, breach_m=breach_m, soft_m=soft_m,
    )
    l2_total = _train_clearance_net(
        torch.cat((torch.cat(z2r), Z2_cf.reshape(-1, n_sec, cfg.z_dim))),
        torch.cat((torch.from_numpy(np.concatenate(g2r)), G2_cf.reshape(-1))),
        torch.cat((torch.from_numpy(np.concatenate(b2r)), (G2_cf < breach_m).float().reshape(-1))),
        torch.cat((torch.from_numpy(np.concatenate(s2r)), (G2_cf < soft_m).float().reshape(-1))),
        Z2_cf, G2_cf, n_sec, cfg.z_dim, dev, epochs=epochs, seed=seed + 1, breach_m=breach_m, soft_m=soft_m,
    )
    save_d = dict(
        l1_total=l1_total.state_dict(),
        l2_total=l2_total.state_dict(),
        n_tok=n_sec, d_z=cfg.z_dim, n_sectors=n_sec, use_l3=bool(cfg.use_l3),
        breach_m=float(breach_m), soft_m=float(soft_m),
        lid_mean=lid_mean, lid_spread=lid_spread, world=str(world_path),
    )
    sp = Path(save_readouts)
    sp.parent.mkdir(parents=True, exist_ok=True)
    torch.save(save_d, sp)

    # Evaluate on untouched real Genesis TEST (self-supervised total clearance normal vs zero_act)
    ce_c, ce_l = np.load(ev_cam), np.load(ev_lid)
    ev_xl = ce_l['lidar']
    ev_a = ce_c['actions'].astype(np.float32)
    ev_st = ce_c['starts'].astype(np.int64)
    ev_gap = lidar_total_clearance_from_norm(ev_xl, lid_mean, lid_spread)
    ev_br = (ev_gap < breach_m).astype(np.float32)
    ev_sf = (ev_gap < soft_m).astype(np.float32)
    p1_ev = _valid_window_starts(ev_st, w1)[::max(1, len(_valid_window_starts(ev_st, w1)) // 2500)]
    p2_ev = _valid_window_starts(ev_st, w2_l1)[::max(1, len(_valid_window_starts(ev_st, w2_l1)) // 2500)]

    def _sum_cl(pg, tg, lb, tb, ls, ts):
        pb_p = 1.0 / (1.0 + np.exp(-np.clip(lb, -20.0, 20.0)))
        return dict(
            gap_r2=round(float(1.0 - np.mean((pg - tg) ** 2) / max(np.var(tg), 1e-8)), 4),
            gap_mae_m=round(float(np.mean(np.abs(pg - tg))), 4),
            breach_auroc=round(_auroc(lb, tb), 4),
            breach_brier=round(float(np.mean((pb_p - tb) ** 2)), 4),
            breach_p_mean=round(float(pb_p.mean()), 4),
            breach_rate=round(float(tb.mean()), 4),
            soft_auroc=round(_auroc(ls, ts), 4),
        )

    test_l1, test_l2 = {}, {}
    for mode in ('normal', 'zero_act'):
        acc1 = {k: [[] for _ in range(6)] for k in (1, 4, 8)}
        with torch.no_grad():
            for j in range(0, len(p1_ev), 128):
                pb = p1_ev[j:j + 128]
                idx = pb[:, None] + offs1
                zh = model.encode_l1(torch.from_numpy(ev_xl[idx[:, :cfg.l1_history]].astype(np.float32)).to(dev), target=False).float()
                ab = torch.from_numpy(ev_a[idx[:, :-1]]).to(dev)
                if mode == 'zero_act':
                    ab = torch.zeros_like(ab)
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    ro = model.l1.rollout_latent(zh, ab, 8).float()
                t0 = pb + (cfg.l1_history - 1)
                for k in (1, 4, 8):
                    pg, lb, ls = l1_total(ro[:, k - 1])
                    for qi, arr in enumerate((pg.cpu().numpy(), ev_gap[t0 + k], lb.cpu().numpy(), ev_br[t0 + k], ls.cpu().numpy(), ev_sf[t0 + k])):
                        acc1[k][qi].append(arr)
        test_l1[mode] = {str(k): _sum_cl(*[np.concatenate(a) for a in acc1[k]]) for k in (1, 4, 8)}

        acc2 = {k: [[] for _ in range(6)] for k in (1, 2, 3, 4)}
        with torch.no_grad():
            for j in range(0, len(p2_ev), 128):
                pb = p2_ev[j:j + 128]
                zh2 = model.encode_l2(torch.from_numpy(ev_xl[pb[:, None] + offs2_s].astype(np.float32)).to(dev), target=False).float()
                ab2 = torch.from_numpy(ev_a[pb[:, None] + offs2_a]).to(dev)
                if mode == 'zero_act':
                    ab2 = torch.zeros_like(ab2)
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    m2 = model.l2.encode_macro(ab2)
                    ro2 = model.l2.rollout(zh2, m2, 4).float()
                t0 = pb + (cfg.l2_context - 1) * cfg.l2_stride
                for k2 in (1, 2, 3, 4):
                    tk = t0 + k2 * cfg.l2_stride
                    g_min = np.minimum.reduce([ev_gap[tk - d] for d in range(cfg.l2_stride)])
                    pg, lb, ls = l2_total(ro2[:, k2 - 1])
                    for qi, arr in enumerate((pg.cpu().numpy(), g_min, lb.cpu().numpy(), (g_min < breach_m).astype(np.float32),
                                              ls.cpu().numpy(), (g_min < soft_m).astype(np.float32))):
                        acc2[k2][qi].append(arr)
        test_l2[mode] = {f'{k2*1.6:.1f}s': _sum_cl(*[np.concatenate(a) for a in acc2[k2]]) for k2 in (1, 2, 3, 4)}

    out = dict(world=str(world_path), readouts=str(save_readouts), breach_m=breach_m, soft_m=soft_m,
               test_l1=test_l1, test_l2=test_l2)
    if out_json:
        Path(out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(out_json).write_text(json.dumps(out, indent=1) + '\n')
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='cmd', required=True)

    b = sub.add_parser('build')
    b.add_argument('--mazes-root', required=True)
    b.add_argument('--stats-from', required=True)
    b.add_argument('--out', required=True)
    b.add_argument('--split', choices=('train', 'val'), default='train')
    b.add_argument('--missions', type=int, default=380)
    b.add_argument('--tapes', type=int, default=4)
    b.add_argument('--max-pts', type=int, default=10)
    b.add_argument('--close-m', type=float, default=3.5)
    b.add_argument('--spacing', type=int, default=20)
    b.add_argument('--workers', type=int, default=8)
    b.add_argument('--seed', type=int, default=20261203)

    tr = sub.add_parser('train')
    tr.add_argument('--real-cam-tr', required=True)
    tr.add_argument('--real-lid-tr', required=True)
    tr.add_argument('--cf-tr', required=True)
    tr.add_argument('--real-cam-val', default=None)
    tr.add_argument('--real-lid-val', default=None)
    tr.add_argument('--cf-val', default=None)
    tr.add_argument('--out', required=True)
    tr.add_argument('--use-l3', action='store_true')
    tr.add_argument('--steps', type=int, default=8000)
    tr.add_argument('--batch-real', type=int, default=12)
    tr.add_argument('--batch-cf', type=int, default=6)
    tr.add_argument('--cf-weight', type=float, default=1.5)
    tr.add_argument('--l2-weight', type=float, default=1.0)
    tr.add_argument('--l3-weight', type=float, default=1.0)
    tr.add_argument('--cf-noise', type=float, default=0.0)
    tr.add_argument('--cf-noise-l1', type=float, default=None)
    tr.add_argument('--l1-grad-scale', type=float, default=1.0)
    tr.add_argument('--sg-l1', action='store_true')
    tr.add_argument('--l1-circ-conv', action='store_true')
    tr.add_argument('--l1-innov-weight', type=float, default=0.0)
    tr.add_argument('--l1-vel-weight', type=float, default=0.0)
    tr.add_argument('--lr', type=float, default=3e-4)
    tr.add_argument('--warmup', type=int, default=600)
    tr.add_argument('--seed', type=int, default=0)

    fr = sub.add_parser('fit-readouts')
    fr.add_argument('--world', required=True)
    fr.add_argument('--tr-cam', required=True)
    fr.add_argument('--tr-lid', required=True)
    fr.add_argument('--cf-tr', required=True)
    fr.add_argument('--ev-cam', required=True)
    fr.add_argument('--ev-lid', required=True)
    fr.add_argument('--cf-val', required=True)
    fr.add_argument('--save-readouts', required=True)
    fr.add_argument('--out-json', default=None)
    fr.add_argument('--epochs', type=int, default=25)
    fr.add_argument('--breach-m', type=float, default=BREACH_RISK_M)
    fr.add_argument('--soft-m', type=float, default=SOFT_RISK_M)
    fr.add_argument('--seed', type=int, default=0)

    ft = sub.add_parser('fit-total-readouts')
    ft.add_argument('--world', required=True)
    ft.add_argument('--tr-cam', required=True)
    ft.add_argument('--tr-lid', required=True)
    ft.add_argument('--cf-tr', required=True)
    ft.add_argument('--ev-cam', required=True)
    ft.add_argument('--ev-lid', required=True)
    ft.add_argument('--cf-val', required=True)
    ft.add_argument('--save-readouts', required=True)
    ft.add_argument('--out-json', default=None)
    ft.add_argument('--epochs', type=int, default=25)
    ft.add_argument('--breach-m', type=float, default=0.08)
    ft.add_argument('--soft-m', type=float, default=0.20)
    ft.add_argument('--seed', type=int, default=0)

    a = p.parse_args()
    if a.cmd == 'build':
        build_hjepa_cf_cache(a.mazes_root, a.stats_from, a.out, split=a.split, missions=a.missions,
                             k_tapes=a.tapes, max_pts=a.max_pts, close_m=a.close_m, spacing=a.spacing,
                             workers=a.workers, seed=a.seed)
    elif a.cmd == 'train':
        l1_gs = 0.0 if a.sg_l1 else a.l1_grad_scale
        train_spatial_hjepa(a.real_cam_tr, a.real_lid_tr, a.cf_tr, a.out,
                            real_cam_val=a.real_cam_val, real_lid_val=a.real_lid_val, cf_val=a.cf_val,
                            use_l3=a.use_l3, steps=a.steps, batch_real=a.batch_real, batch_cf=a.batch_cf,
                            cf_weight=a.cf_weight, l2_weight=a.l2_weight, l3_weight=a.l3_weight,
                            cf_noise=a.cf_noise, cf_noise_l1=a.cf_noise_l1, l1_grad_scale=l1_gs,
                            l1_circ_conv=a.l1_circ_conv, l1_innov_weight=a.l1_innov_weight,
                            l1_vel_weight=a.l1_vel_weight, lr=a.lr, warmup=a.warmup, seed=a.seed)
    elif a.cmd == 'fit-readouts':
        res = fit_eval_hjepa_readouts(a.world, a.tr_cam, a.tr_lid, a.cf_tr, a.ev_cam, a.ev_lid, a.cf_val,
                                      a.save_readouts, out_json=a.out_json, epochs=a.epochs, seed=a.seed,
                                      breach_m=a.breach_m, soft_m=a.soft_m)
        print(json.dumps(res, indent=1))
    elif a.cmd == 'fit-total-readouts':
        res = fit_eval_total_readouts(a.world, a.tr_cam, a.tr_lid, a.cf_tr, a.ev_cam, a.ev_lid, a.cf_val,
                                      a.save_readouts, out_json=a.out_json, epochs=a.epochs, seed=a.seed,
                                      breach_m=a.breach_m, soft_m=a.soft_m)
        print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()

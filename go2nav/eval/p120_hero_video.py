"""Presentation & counterfactual hero video generator for P120 500-Hz Unitree Go2 Genesis missions.

Supports three subcommands (each runs clean Genesis subprocesses since Genesis permits one `gs.init` per process):
1. `record`: executes the exact P120 500-Hz rigid-body MissionSession + 50-Hz continuous PPO controller + P17 Planner,
   recording robot pose, 12 leg joints, moving walkers, live onboard 640x480 RGB, VideoSAUR `s2` slot masks,
   onboard matched foreground slots, the MPC candidate plan fan, chosen vs. highest-contrast counterfactual alternative
   plan, and both predicted walker trajectory sets (without altering a single planning decision).
2. `render`: renders a 1920x1080 H.264 showcase video with:
   - 3rd-person live-matched textured scene (exact same `demo_appearance` brick/wood meshes seen by the onboard camera),
   - 3-D floor-projected trajectory ribbons (chosen Go2 path + dual counterfactual walker predictions),
   - Crisp onboard RGB with subtle background tint + bright foreground contours & range badges on matched walker slots,
   - Upgraded counterfactual planning minimap (78-deg FOV cone, MPC candidate fan, chosen vs. alt plan, dual predicted
     walker futures, counterfactual reaction shift arrow `Δ`, and live reaction gauge),
   - Optional automatic 0.5x slow-motion spotlight callout at the peak counterfactual negotiation moment.
3. `splitscreen`: renders a synchronised 1920x1080 side-by-side causal comparison (`Full` vs. identical-weight `P89c`
   ablation or `ring_velocity` CV baseline) on the exact same live-textured seeded episode.
"""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from go2nav.data.go2_lifted import MATCH_M
from go2nav.eval.genesis_missions import ARRIVAL_RADIUS_M, CONTINUOUS_POLICY, POLICY_STEPS_PER_FRAME, _contact_exit
from go2nav.eval.kinematic_missions import FRAMES, placement_for

REPO = Path(__file__).resolve().parents[2]
W, H = 1920, 1080
BAR_H = 56
MAIN_W, MAIN_H = 1260, H - BAR_H
RIGHT_W = W - MAIN_W
EGO_H = 480
MAP_H = H - BAR_H - EGO_H
FAN_K = 8
RIBBON_PTS = 16

SLOT_PALETTE = np.array([
    [56, 189, 248],   # sky
    [251, 146, 60],   # orange
    [74, 222, 128],   # green
    [192, 132, 252],  # purple
    [248, 113, 113],  # coral
    [250, 204, 21],   # yellow
], dtype=np.uint8)


def _font(bold: bool, size: int):
    names = ('Lato-Bold', 'DejaVuSans-Bold') if bold else ('Lato-Regular', 'DejaVuSans')
    for n in names:
        for folder in ('lato', 'dejavu'):
            p = Path('/usr/share/fonts/truetype') / folder / f'{n}.ttf'
            if p.exists():
                return ImageFont.truetype(str(p), size)
    return ImageFont.load_default()


def _yaw_from_wxyz(q):
    w, x, y, z = q
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def _rot2(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s], [s, c]])


def _draw_dashed_line(draw: ImageDraw.ImageDraw, pts, fill, width=2, dash=2):
    for i in range(0, len(pts) - 1, dash * 2):
        seg = pts[i:i + dash + 1]
        if len(seg) >= 2:
            draw.line(seg, fill=fill, width=width)


def _draw_arrow(draw: ImageDraw.ImageDraw, p0, p1, fill, width=3, head=9):
    draw.line([p0, p1], fill=fill, width=width)
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    L = math.hypot(dx, dy)
    if L < 4:
        return
    ux, uy = dx / L, dy / L
    px, py = -uy, ux
    tip = p1
    b1 = (p1[0] - head * ux + 0.55 * head * px, p1[1] - head * uy + 0.55 * head * py)
    b2 = (p1[0] - head * ux - 0.55 * head * px, p1[1] - head * uy - 0.55 * head * py)
    draw.polygon([tip, b1, b2], fill=fill)


def _pad_walkers(w_arr, t_h):
    out = np.full((t_h, 6, 2), np.nan, np.float32)
    if w_arr is None:
        return out
    ns = min(6, w_arr.shape[1])
    nt = min(t_h, w_arr.shape[0])
    out[:nt, :ns] = w_arr[:nt, :ns]
    return out


def record_episode(trace_dir: Path, *, set_name: str, maze: int, episode_index: int, walkers: int, kind: str,
                   model: str, horizon_s: float = 6.4, terminal: str = 'walkers', seed: int = 0,
                   demo_textures: bool = True, max_frames: int = FRAMES):
    import torch
    torch.set_num_threads(int(os.environ.get('GENESIS_TORCH_THREADS', '4')))
    from go2nav.eval.mission import episode_spec
    from go2nav.planning.mission import RoundTripMission
    from go2nav.planning.sampling import Planner
    from go2nav.sim import scene as maze_scene
    from go2nav.sim.dynamics import Dynamics
    from go2nav.sim.kinematic import FRAME_S, Geometry
    from go2nav.sim.session import MissionSession, PhysicalStop, render_primary

    trace_dir.mkdir(parents=True, exist_ok=True)
    spec, episode = episode_spec(set_name, maze, episode_index)
    maze_scene.init_genesis(episode['simulation_seed'])
    geometry = Geometry(spec)
    placed = placement_for(set_name, maze, episode_index, spec, episode, walkers, kind)
    dynamics = Dynamics(obstacles=placed) if placed else None

    t_h = int(round(horizon_s / FRAME_S))
    captured = {
        'robot_xy': None, 'walkers_pred': None,
        'alt_robot_xy': None, 'alt_walkers_pred': None,
        'fan_robot_xy': None, 'max_tau_m': 0.0, 'tau_slot': -1,
    }

    with tempfile.TemporaryDirectory(prefix='hero_rec_') as tmp:
        session = MissionSession(spec, Path(tmp), policy_checkpoint=CONTINUOUS_POLICY, dynamics=dynamics,
                                 demo_textures=demo_textures, safety='continuous', range_sensor=True, noslip=True)
        session.settle(warm_renderer=True)
        mission = RoundTripMission(episode['beacon_xy_world'], episode['home_se2_world'][:2],
                                   arrival_radius_m=ARRIVAL_RADIUS_M, navigation_frames=FRAMES)
        planner = Planner(geometry, horizon_s=horizon_s, terminal=terminal, seed=seed, model=model, cells=True)

        orig_walkers = planner.model.walkers
        orig_choose = planner.choose
        last_batch = {'xy': None, 'w': None}

        def _wrap_walkers(snapshot, xy, yaw, frames, *args, **kwargs):
            res = orig_walkers(snapshot, xy, yaw, frames, *args, **kwargs)
            w_arr = res[0] if isinstance(res, tuple) else res
            last_batch['xy'] = np.asarray(xy, np.float32).copy()
            last_batch['w'] = np.asarray(w_arr, np.float32).copy()
            return res

        def _wrap_choose(total, terms):
            idx = orig_choose(total, terms)
            if last_batch['xy'] is not None and last_batch['w'] is not None:
                xy_b, w_b = last_batch['xy'], last_batch['w']
                n_cand = xy_b.shape[0]
                chosen_w = w_b[idx]
                captured['robot_xy'] = xy_b[idx].copy()
                captured['walkers_pred'] = chosen_w.copy()

                # Find the real candidate plan with the strongest counterfactual walker response vs. chosen plan
                ok_s = np.isfinite(chosen_w[-1]).all(-1) & (np.abs(chosen_w[-1, :, 0]) < 50)
                best_alt, best_tau, best_slot = -1, 0.0, -1
                if ok_s.any() and n_cand > 1:
                    diffs = np.linalg.norm(w_b[:, -1, :] - chosen_w[None, -1, :], axis=-1)  # (N, S)
                    diffs[:, ~ok_s] = -1.0
                    diffs[idx, :] = -1.0
                    flat = int(np.argmax(diffs))
                    cand_j, slot_k = divmod(flat, diffs.shape[1])
                    if diffs[cand_j, slot_k] > 0.0:
                        best_alt = cand_j
                        best_tau = float(diffs[cand_j, slot_k])
                        best_slot = int(slot_k)

                if best_alt < 0 and n_cand > 1:
                    # Fall back to the spatially most contrasting candidate trajectory
                    r_d = np.linalg.norm(xy_b[:, -1] - xy_b[idx, -1][None], axis=-1)
                    r_d[idx] = -1.0
                    best_alt = int(np.argmax(r_d))

                if best_alt >= 0:
                    captured['alt_robot_xy'] = xy_b[best_alt].copy()
                    captured['alt_walkers_pred'] = w_b[best_alt].copy()
                captured['max_tau_m'] = best_tau
                captured['tau_slot'] = best_slot

                # Pick up to FAN_K diverse top-scoring candidates for the MPC fan
                order = np.argsort(np.asarray(total, float))
                picks = []
                for j in order:
                    j = int(j)
                    if j == idx:
                        continue
                    if not picks or min(float(np.linalg.norm(xy_b[j, -1] - xy_b[p, -1])) for p in picks) > 0.25:
                        picks.append(j)
                    if len(picks) >= FAN_K:
                        break
                fan = np.full((FAN_K, t_h, 2), np.nan, np.float32)
                for fi, j in enumerate(picks):
                    nt = min(t_h, xy_b.shape[1])
                    fan[fi, :nt] = xy_b[j, :nt]
                captured['fan_robot_xy'] = fan
            return idx

        planner.model.walkers = _wrap_walkers
        planner.choose = _wrap_choose

        observes = hasattr(planner.model, 'observe')
        observes_rgb = hasattr(planner.model, 'observe_rgb')
        leg_dofs = session.world.leg_dofs

        rec_pose, rec_joints, rec_wxy = [], [], []
        rec_rgb, rec_own, rec_lifted_xy, rec_lifted_v, rec_matched = [], [], [], [], []
        rec_plan_r, rec_plan_w, rec_alt_r, rec_alt_w, rec_fan_r = [], [], [], [], []
        rec_meta = []

        requested = np.zeros(3, np.float32)
        queue, exit_, frame = [], 'timeout', 0
        last_plan_ms = 0.0
        min_clear = np.inf
        t_wall0 = time.time()

        try:
            while True:
                xy = session.base_xy.copy()
                yaw = float(session.base_yaw)
                w_xy = (np.array([w.xy for w in session.obstacles.walkers], float)
                        if session.obstacles is not None else np.zeros((0, 2)))
                if len(w_xy):
                    d_w = float(np.linalg.norm(w_xy - xy, axis=1).min()) - 0.175 - 0.14
                    clr = min(d_w, float(geometry.wall_distance(xy[None])[0]))
                else:
                    clr = float(geometry.wall_distance(xy[None])[0])
                min_clear = min(min_clear, clr)

                state = mission.advance(xy, frame=frame, requested=requested)
                if state['terminal'] is not None:
                    exit_ = 'round_trip' if state['terminal'] == 'OBSERVED_ROUND_TRIP_CANDIDATE' else 'timeout'
                    break
                if frame >= max_frames:
                    exit_ = 'timeout'
                    break

                st = session._state()
                pos3 = np.asarray(st['pos'], np.float64).reshape(-1, 3)[0]
                wxyz = np.asarray(st['quat_wxyz'], np.float64).reshape(-1, 4)[0]
                qpos = np.asarray(session.world.robot.get_dofs_position(leg_dofs).cpu().numpy(), np.float32).reshape(-1)
                heights = list(session.obstacles.heights) if session.obstacles is not None else []
                scan = session.range_sensor.scan(pos3, wxyz, list(w_xy), heights, frame=frame)
                rgb, _ = render_primary(session.world.robot, session.world.camera)

                if observes_rgb:
                    planner.model.observe_rgb(frame * FRAME_S, rgb, scan, xy, yaw, geometry)
                elif observes:
                    planner.model.observe(frame * FRAME_S, scan, xy, yaw, geometry)

                if state['hold_required']:
                    requested, queue = np.zeros(3, np.float32), []
                else:
                    if not queue:
                        tb = time.time()
                        snapshot = dict(
                            xy=xy.copy(), yaw=yaw, executed=session.last_executed[0].copy(),
                            walkers=list(session.obstacles.walkers) if session.obstacles is not None else [],
                            walkers_xy=w_xy.copy(),
                        )
                        tape, _ = planner.plan(snapshot, mission.target())
                        last_plan_ms = (time.time() - tb) * 1000.0
                        queue = list(tape)
                    requested = np.asarray(queue.pop(0), np.float32)

                if hasattr(planner.model, 'record'):
                    planner.model.record(requested)

                rec_pose.append(np.concatenate([pos3, wxyz]).astype(np.float32))
                rec_joints.append(qpos)
                rec_wxy.append(w_xy.astype(np.float32))
                rec_rgb.append(np.asarray(rgb, np.uint8))

                own = getattr(planner.model, 'last_own', None)
                rec_own.append(own.astype(np.uint8) if own is not None else np.full((24, 32), 255, np.uint8))

                # Strictly onboard matched foreground slots (camera slot matched <= MATCH_M to onboard 360 ring tracker)
                matched_mask = np.zeros(6, bool)
                if hasattr(planner.model, 'cam_frames') and planner.model.cam_frames:
                    cf = planner.model.cam_frames[-1]
                    rec_lifted_xy.append(cf['xy'].astype(np.float32))
                    rec_lifted_v.append(cf['valid'].astype(bool))
                    if hasattr(planner.model, 'ring_frames') and planner.model.ring_frames:
                        rf = planner.model.ring_frames[-1]
                        r_ok = (rf['id'] >= 0) & np.isfinite(rf['xy']).all(-1)
                        for rk in np.flatnonzero(r_ok):
                            if cf['valid'].any():
                                dk = np.where(cf['valid'], np.linalg.norm(cf['xy'] - rf['xy'][rk], axis=-1), np.inf)
                                ck = int(dk.argmin())
                                if dk[ck] <= MATCH_M:
                                    matched_mask[ck] = True
                else:
                    rec_lifted_xy.append(np.zeros((6, 2), np.float32))
                    rec_lifted_v.append(np.zeros(6, bool))
                rec_matched.append(matched_mask)

                pr = captured['robot_xy']
                ar = captured['alt_robot_xy']
                fn = captured['fan_robot_xy']
                rec_plan_r.append(pr[:t_h] if pr is not None else np.full((t_h, 2), np.nan, np.float32))
                rec_plan_w.append(_pad_walkers(captured['walkers_pred'], t_h))
                rec_alt_r.append(ar[:t_h] if ar is not None else np.full((t_h, 2), np.nan, np.float32))
                rec_alt_w.append(_pad_walkers(captured['alt_walkers_pred'], t_h))
                rec_fan_r.append(fn if fn is not None else np.full((FAN_K, t_h, 2), np.nan, np.float32))

                rec_meta.append(dict(
                    frame=frame, t_s=round(frame * FRAME_S, 2), phase=state['phase'],
                    clearance_m=round(clr, 3), plan_ms=round(last_plan_ms, 1),
                    max_tau_m=round(float(captured['max_tau_m']), 3),
                    tau_slot=int(captured['tau_slot']),
                ))

                for _ in range(POLICY_STEPS_PER_FRAME):
                    session.step(requested)
                frame += 1
        except PhysicalStop as exc:
            exit_ = _contact_exit(session, exc)

    w_colours = [list(o['colour']) for o in placed]
    w_heights = [float(o['height_m']) for o in placed]
    np.savez_compressed(
        trace_dir / 'trace.npz',
        pose=np.stack(rec_pose, 0),
        joints=np.stack(rec_joints, 0),
        walkers_xy=np.stack(rec_wxy, 0),
        ego_rgb=np.stack(rec_rgb, 0),
        slot_own=np.stack(rec_own, 0),
        lifted_xy=np.stack(rec_lifted_xy, 0),
        lifted_valid=np.stack(rec_lifted_v, 0),
        matched_slots=np.stack(rec_matched, 0),
        plan_robot=np.stack(rec_plan_r, 0),
        plan_walkers=np.stack(rec_plan_w, 0),
        alt_robot=np.stack(rec_alt_r, 0),
        alt_walkers=np.stack(rec_alt_w, 0),
        fan_robot=np.stack(rec_fan_r, 0),
    )
    info = dict(
        set=set_name, maze=maze, episode=episode_index, walkers=walkers, kind=kind, model=model,
        demo_textures=bool(demo_textures),
        exit=exit_, round_trip=(exit_ == 'round_trip'), simulated_s=round(frame * FRAME_S, 1),
        minimum_clearance_m=round(float(min_clear), 3), frames=len(rec_pose),
        wall_s=round(time.time() - t_wall0, 1),
        walls=spec['geometry']['wall_boxes'],
        appearance_arm=spec['appearance_arm'],
        appearance_seed=spec['appearance_seed'],
        home=list(map(float, episode['home_se2_world'][:2])),
        goal=list(map(float, episode['beacon_xy_world'])),
        walker_colours=w_colours, walker_heights=w_heights,
        per_frame=rec_meta,
    )
    (trace_dir / 'info.json').write_text(json.dumps(info, indent=1) + '\n')
    print(f'Recorded {len(rec_pose)} frames ({info["simulated_s"]}s sim, exit={exit_}, min_clr={info["minimum_clearance_m"]}m) in {info["wall_s"]}s', flush=True)


def _overlay_slots(rgb: np.ndarray, own: np.ndarray, matched: np.ndarray,
                   pose_xy: np.ndarray, lifted_xy: np.ndarray, lifted_v: np.ndarray) -> Image.Image:
    """Keep live textures sharp: ultra-subtle background tint + crisp glowing contour & distance badge on foreground walker slots."""
    if own.max() == 255:
        return Image.fromarray(rgb)
    h_img, w_img = rgb.shape[:2]
    own_up = np.asarray(Image.fromarray(own).resize((w_img, h_img), Image.Resampling.NEAREST))
    mask_rgb = SLOT_PALETTE[np.clip(own_up, 0, len(SLOT_PALETTE) - 1)].astype(np.float32)

    # Very light 9% tint on background walls/floor so Bricks097 + WoodFloor043 stay razor-sharp
    alpha = np.full((h_img, w_img, 1), 0.09, dtype=np.float32)
    fg_slots = np.flatnonzero(matched & lifted_v) if matched is not None else np.array([], dtype=int)
    for k in fg_slots:
        alpha[own_up == k] = 0.30

    blended = ((1.0 - alpha) * rgb.astype(np.float32) + alpha * mask_rgb).clip(0, 255).astype(np.uint8)
    img = Image.fromarray(blended)
    d = ImageDraw.Draw(img)
    f_tag = _font(True, 15)

    # Draw crisp glowing contour + floating range pill on each matched foreground walker slot
    for k in fg_slots:
        m = (own_up == k)
        if m.sum() < 40:
            continue
        # Fast morphological boundary via shifted XOR
        edge = np.zeros_like(m)
        edge[1:, :] |= (m[1:, :] != m[:-1, :]) & m[1:, :]
        edge[:-1, :] |= (m[:-1, :] != m[1:, :]) & m[:-1, :]
        edge[:, 1:] |= (m[:, 1:] != m[:, :-1]) & m[:, 1:]
        edge[:, :-1] |= (m[:, :-1] != m[:, 1:]) & m[:, :-1]
        # Thicken 1px to 3px
        thick = edge.copy()
        thick[1:, :] |= edge[:-1, :]
        thick[:-1, :] |= edge[1:, :]
        thick[:, 1:] |= edge[:, :-1]
        thick[:, :-1] |= edge[:, 1:]
        arr = np.asarray(img).copy()
        arr[thick] = np.array([56, 248, 220], dtype=np.uint8)
        img = Image.fromarray(arr)
        d = ImageDraw.Draw(img)

        ys, xs = np.nonzero(m)
        cx, ty = int(np.median(xs)), max(38, int(ys.min()) - 24)
        dist_m = float(np.linalg.norm(lifted_xy[k] - pose_xy))
        tag = f'OBJECT SLOT {k} · {dist_m:.1f}m'
        tw = len(tag) * 8 + 14
        bx0 = max(6, min(w_img - tw - 6, cx - tw // 2))
        d.rounded_rectangle((bx0, ty, bx0 + tw, ty + 22), radius=5, fill=(10, 18, 28), outline=(56, 248, 220), width=2)
        d.text((bx0 + 7, ty + 2), tag, fill=(235, 250, 255), font=f_tag)

    return img


def _draw_minimap(info, pose_xy, yaw, trail_xy, w_xy, lifted_xy, lifted_v, matched,
                  plan_r, plan_w, alt_r=None, alt_w=None, fan_r=None, max_tau_m=0.0,
                  tau_history=None, size=(RIGHT_W, MAP_H), compact=False):
    mw, mh = size
    img = Image.new('RGBA', (mw, mh), (15, 20, 28, 255))
    overlay = Image.new('RGBA', (mw, mh), (0, 0, 0, 0))
    od = ImageDraw.Draw(overlay)
    d = ImageDraw.Draw(img)

    walls = info['walls']
    xs = [w['centre_xyz'][0] for w in walls]
    ys = [w['centre_xyz'][1] for w in walls]
    x0, x1 = min(xs) - 0.65, max(xs) + 0.65
    y0, y1 = min(ys) - 0.65, max(ys) + 0.65
    pad_top = 34 if compact else 42
    pad_bot = 36 if compact else 48
    pad_x = 18 if compact else 24
    scale = min((mw - 2 * pad_x) / (x1 - x0), (mh - pad_top - pad_bot) / (y1 - y0))
    ox = (mw - (x1 - x0) * scale) / 2
    oy = pad_top + (mh - pad_top - pad_bot - (y1 - y0) * scale) / 2

    def to(p):
        return float(ox + (p[0] - x0) * scale), float(oy + (y1 - p[1]) * scale)

    # 78.3-deg live front-camera FOV cone (subtle translucent wedge)
    fov_half = math.radians(78.323 / 2)
    fov_r = 3.0
    cone_pts = [to(pose_xy)]
    for ang in np.linspace(yaw - fov_half, yaw + fov_half, 14):
        cone_pts.append(to(pose_xy + np.array([fov_r * math.cos(ang), fov_r * math.sin(ang)])))
    od.polygon(cone_pts, fill=(56, 189, 248, 34))
    od.line([cone_pts[0], cone_pts[1]], fill=(56, 189, 248, 95), width=1)
    od.line([cone_pts[0], cone_pts[-1]], fill=(56, 189, 248, 95), width=1)
    img = Image.alpha_composite(img, overlay)
    d = ImageDraw.Draw(img)

    # Maze walls
    for w in walls:
        c = np.asarray(w['centre_xyz'][:2])
        h = np.asarray(w['size_xyz'][:2]) / 2
        R = _rot2(w['yaw_rad'])
        pts = [to(c + R @ np.array([sx * h[0], sy * h[1]])) for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        d.polygon(pts, fill=(215, 222, 232))

    # Home & Beacon
    hx, hy = to(info['home'])
    gx, gy = to(info['goal'])
    d.ellipse((hx - 8, hy - 8, hx + 8, hy + 8), fill=(66, 153, 255), outline=(255, 255, 255), width=2)
    d.ellipse((gx - 8, gy - 8, gx + 8, gy + 8), fill=(255, 145, 40), outline=(255, 255, 255), width=2)

    # Robot trail
    if len(trail_xy) >= 2:
        pts = [to(p) for p in trail_xy[::2]]
        d.line(pts, fill=(56, 189, 248), width=3)

    # MPC candidate trajectory fan (faint slate-blue arcs)
    if fan_r is not None and np.isfinite(fan_r).any():
        for fi in range(fan_r.shape[0]):
            tr = fan_r[fi]
            ok = np.isfinite(tr).all(-1)
            if ok.sum() >= 2:
                pts = [to(p) for p in tr[ok][::3]]
                d.line(pts, fill=(94, 118, 148), width=1)

    # Contrasting alternative plan (Plan B, dashed amber) + its predicted walker futures
    show_cf = (max_tau_m >= 0.08) and (alt_r is not None) and (alt_w is not None)
    if show_cf:
        ok_a = np.isfinite(alt_r).all(-1)
        if ok_a.sum() >= 2:
            pts = [to(p) for p in alt_r[ok_a][::2]]
            _draw_dashed_line(d, pts, fill=(251, 191, 36), width=3, dash=2)
        for s in range(alt_w.shape[1]):
            tr_a = alt_w[:, s]
            tr_c = plan_w[:, s]
            ok = (np.isfinite(tr_a).all(-1) & (np.abs(tr_a[:, 0]) < 50)
                  & np.isfinite(tr_c).all(-1) & (np.abs(tr_c[:, 0]) < 50))
            if ok.sum() >= 2:
                shift = float(np.linalg.norm(tr_a[ok][-1] - tr_c[ok][-1]))
                if shift >= 0.08:
                    pts_a = [to(p) for p in tr_a[ok][::2]]
                    _draw_dashed_line(d, pts_a, fill=(251, 191, 36), width=3, dash=2)
                    ax, ay = pts_a[-1]
                    d.ellipse((ax - 4, ay - 4, ax + 4, ay + 4), fill=(251, 191, 36))
                    # Counterfactual shift arrow Δ between Plan B and Plan A predicted walker endpoints
                    cx, cy = to(tr_c[ok][-1])
                    _draw_arrow(d, (ax, ay), (cx, cy), fill=(255, 255, 255), width=2, head=7)

    # Predicted future walker trajectories under chosen Plan A (bright pink)
    if np.isfinite(plan_w).any():
        for s in range(plan_w.shape[1]):
            tr = plan_w[:, s]
            ok = np.isfinite(tr).all(-1) & (np.abs(tr[:, 0]) < 50)
            if ok.sum() >= 2:
                pts = [to(p) for p in tr[ok][::2]]
                d.line(pts, fill=(244, 114, 182), width=3)
                ex, ey = pts[-1]
                d.ellipse((ex - 4, ey - 4, ex + 4, ey + 4), fill=(244, 114, 182))

    # Chosen Plan A robot trajectory (bright green)
    ok_r = np.isfinite(plan_r).all(-1)
    if ok_r.sum() >= 2:
        pts = [to(p) for p in plan_r[ok_r][::2]]
        d.line(pts, fill=(74, 222, 128), width=4)

    # Matched foreground lifted visual slot rings (bright cyan)
    for k in range(len(lifted_v)):
        is_fg = lifted_v[k] and (matched is None or matched[k])
        if is_fg and np.isfinite(lifted_xy[k]).all():
            lx, ly = to(lifted_xy[k])
            d.ellipse((lx - 9, ly - 9, lx + 9, ly + 9), outline=(56, 248, 220), width=2)

    # Ground-truth moving walkers (coloured circles matching 3-D cylinders)
    wr = max(6.0, 0.175 * scale)
    w_cols = info.get('walker_colours') or []
    for k, w in enumerate(w_xy):
        wx, wy = to(w)
        if k < len(w_cols):
            fc = tuple(int(c * 255) for c in w_cols[k])
        else:
            fc = (239, 68, 68)
        d.ellipse((wx - wr, wy - wr, wx + wr, wy + wr), fill=fc, outline=(255, 255, 255), width=2)

    # Go2 heading triangle
    R = _rot2(yaw)
    tri = [to(pose_xy + R @ np.array([0.28, 0.0])),
           to(pose_xy + R @ np.array([-0.18, 0.16])),
           to(pose_xy + R @ np.array([-0.18, -0.16]))]
    d.polygon(tri, fill=(96, 210, 255), outline=(255, 255, 255))

    # Header + Live Counterfactual Reaction Badge
    d.text((14, 10), 'Prospective Counterfactual Planning' if not compact else 'Counterfactual Plan & Walkers',
           fill=(235, 240, 248), font=_font(True, 15 if compact else 17))
    badge_col = (244, 114, 182) if max_tau_m >= 0.12 else (130, 148, 170)
    b_txt = f'‖τ̂‖ = {max_tau_m:.2f} m'
    bx = mw - (108 if compact else 124)
    d.rounded_rectangle((bx, 7, mw - 12, 31), radius=5, fill=(22, 30, 42), outline=badge_col, width=2 if max_tau_m >= 0.12 else 1)
    d.text((bx + 9, 10), b_txt, fill=(255, 240, 250) if max_tau_m >= 0.12 else (170, 184, 202), font=_font(True, 13 if compact else 14))

    # Optional compact reaction sparkline at bottom-right of map area
    if tau_history is not None and len(tau_history) >= 2 and not compact:
        sw, sh = 148, 42
        sx0, sy0 = mw - sw - 14, mh - pad_bot - sh - 8
        d.rounded_rectangle((sx0, sy0, sx0 + sw, sy0 + sh), radius=4, fill=(10, 15, 22), outline=(45, 58, 76), width=1)
        d.text((sx0 + 5, sy0 + 2), 'Reaction ‖τ̂‖ (m)', fill=(150, 168, 190), font=_font(False, 10))
        vals = tau_history[-60:]
        vmax = max(0.55, float(max(vals)))
        sp = []
        for idx_v, v in enumerate(vals):
            px = sx0 + 4 + (sw - 8) * idx_v / max(1, len(vals) - 1)
            py = sy0 + sh - 4 - (sh - 16) * min(1.0, v / vmax)
            sp.append((px, py))
        if len(sp) >= 2:
            d.line(sp, fill=(244, 114, 182), width=2)

    # Legend bar
    ly = mh - (24 if compact else 28)
    legend = [
        ((74, 222, 128), 'Plan A'),
        ((244, 114, 182), 'Pred A'),
        ((251, 191, 36), 'Alt Plan B'),
        ((56, 248, 220), 'FOV / Slots'),
    ] if compact else [
        ((74, 222, 128), 'Chosen Plan A'),
        ((244, 114, 182), 'Pred. Walkers (A)'),
        ((251, 191, 36), 'Alt Plan B & Pred.'),
        ((56, 248, 220), 'Lifted Slots'),
    ]
    lx = 14
    fsz = 11 if compact else 12
    for col, lab in legend:
        d.rectangle((lx, ly + 2, lx + 10, ly + 12), fill=col)
        d.text((lx + 14, ly), lab, fill=(205, 214, 226), font=_font(False, fsz))
        lx += 22 + len(lab) * (6 if compact else 7)
    return img.convert('RGB')


def _build_3d_scene(info, wxy0, pose0, cam_res, *, with_ribbons=True):
    import genesis as gs
    from go2nav.sim import appearance, demo_appearance
    from go2nav.sim.scene import LEG_JOINTS, go2_urdf

    light = gs.options.vis.DirectionalLight(dir=(-0.45, -0.35, -1.0), color=(1.0, 0.97, 0.92), intensity=3.8)
    vis = gs.options.VisOptions(shadow=True, ambient_light=(0.38, 0.38, 0.40), background_color=(0.86, 0.90, 0.95),
                                plane_reflection=False, lights=[light])
    scene = gs.Scene(show_viewer=False, vis_options=vis, renderer=gs.renderers.Rasterizer())

    use_demo = bool(info.get('demo_textures', True))
    meshes = (demo_appearance.surfaces(info['walls']) if use_demo else
              appearance.surfaces(info['walls'], info.get('appearance_arm', 'distinctive'),
                                  int(info.get('appearance_seed', 0))))
    mesh_tmp = tempfile.TemporaryDirectory(prefix='hero_mesh_')
    mesh_dir = Path(mesh_tmp.name)
    for name, mesh in meshes:
        loaded = appearance.through_ply(mesh, mesh_dir / f'{name}.ply')
        scene.add_entity(gs.morphs.MeshSet(files=[loaded], fixed=True, collision=False, visualization=True,
                                           decimate=False, convexify=False, align=False,
                                           file_meshes_are_zup=True), name=name)

    # Flat floor-only Home (blue) and Goal (orange) target pads
    for morph, surf in (
        (gs.morphs.Cylinder(radius=0.38, height=0.008, pos=(*info['goal'], 0.004)), gs.surfaces.Emission(color=(1.0, 0.55, 0.12))),
        (gs.morphs.Cylinder(radius=0.26, height=0.010, pos=(*info['goal'], 0.005)), gs.surfaces.Default(color=(0.18, 0.14, 0.12))),
        (gs.morphs.Cylinder(radius=0.12, height=0.012, pos=(*info['goal'], 0.006)), gs.surfaces.Emission(color=(1.0, 0.65, 0.22))),
        (gs.morphs.Cylinder(radius=0.38, height=0.008, pos=(*info['home'], 0.004)), gs.surfaces.Emission(color=(0.28, 0.60, 1.0))),
        (gs.morphs.Cylinder(radius=0.26, height=0.010, pos=(*info['home'], 0.005)), gs.surfaces.Default(color=(0.12, 0.16, 0.22))),
    ):
        morph.fixed, morph.collision = True, False
        scene.add_entity(morph, surface=surf)

    walker_ents = []
    for k, (col, h_m) in enumerate(zip(info['walker_colours'], info['walker_heights'])):
        ent = scene.add_entity(
            gs.morphs.Cylinder(radius=0.175, height=h_m, pos=(float(wxy0[k, 0]), float(wxy0[k, 1]), h_m / 2),
                               fixed=False, collision=False),
            surface=gs.surfaces.Default(color=tuple(col)),
        )
        walker_ents.append((ent, h_m))

    # 3-D floor-projected trajectory ribbon markers (Waymo-style glowing beads)
    ribbons = {'plan_r': [], 'plan_w': [], 'alt_w': []}
    if with_ribbons:
        for _ in range(RIBBON_PTS):
            ribbons['plan_r'].append(scene.add_entity(
                gs.morphs.Cylinder(radius=0.042, height=0.014, pos=(0.0, 0.0, -5.0), fixed=False, collision=False),
                surface=gs.surfaces.Emission(color=(0.28, 0.88, 0.48)),
            ))
            ribbons['plan_w'].append(scene.add_entity(
                gs.morphs.Cylinder(radius=0.038, height=0.014, pos=(0.0, 0.0, -5.0), fixed=False, collision=False),
                surface=gs.surfaces.Emission(color=(0.96, 0.44, 0.72)),
            ))
            ribbons['alt_w'].append(scene.add_entity(
                gs.morphs.Cylinder(radius=0.032, height=0.012, pos=(0.0, 0.0, -5.0), fixed=False, collision=False),
                surface=gs.surfaces.Emission(color=(0.98, 0.75, 0.15)),
            ))

    robot = scene.add_entity(gs.morphs.URDF(file=str(go2_urdf()), pos=tuple(pose0[:3]), fixed=False, collision=False))
    cam = scene.add_camera(res=cam_res, pos=(0.0, 0.0, 4.0), lookat=(0.0, 0.0, 0.0), fov=48, GUI=False, far=60.0)
    scene.build()
    jmap = {j.name: j for j in robot.joints}
    dofs = [int(np.asarray(jmap[n].dofs_idx_local).reshape(-1)[0]) for n in LEG_JOINTS]
    return scene, robot, dofs, walker_ents, ribbons, cam, mesh_tmp


def _update_ribbons(ribbons, plan_r, plan_w, alt_w, max_tau_m, tau_slot):
    # Chosen Go2 path beads (bright green)
    ok_r = np.isfinite(plan_r).all(-1)
    pts_r = plan_r[ok_r]
    for bi, ent in enumerate(ribbons['plan_r']):
        if len(pts_r) >= 2:
            idx = min(len(pts_r) - 1, int(round((bi + 1) * (len(pts_r) - 1) / RIBBON_PTS)))
            ent.set_pos([float(pts_r[idx, 0]), float(pts_r[idx, 1]), 0.015])
        else:
            ent.set_pos([0.0, 0.0, -5.0])

    # Pick the primary interacting walker slot for 3-D floor beads (pink = Plan A, amber = Alt Plan B)
    slot = tau_slot if (tau_slot >= 0 and tau_slot < plan_w.shape[1]) else -1
    if slot < 0:
        # Otherwise show whichever predicted walker moves farthest in Plan A
        best_d = 0.05
        for s in range(plan_w.shape[1]):
            tr = plan_w[:, s]
            ok = np.isfinite(tr).all(-1) & (np.abs(tr[:, 0]) < 50)
            if ok.sum() >= 2:
                mv = float(np.linalg.norm(tr[ok][-1] - tr[ok][0]))
                if mv > best_d:
                    best_d, slot = mv, s

    pts_w = np.zeros((0, 2))
    pts_a = np.zeros((0, 2))
    if slot >= 0:
        tr = plan_w[:, slot]
        ok = np.isfinite(tr).all(-1) & (np.abs(tr[:, 0]) < 50)
        if ok.sum() >= 2:
            pts_w = tr[ok]
        if max_tau_m >= 0.08 and alt_w is not None:
            ta = alt_w[:, slot]
            oka = np.isfinite(ta).all(-1) & (np.abs(ta[:, 0]) < 50)
            if oka.sum() >= 2:
                pts_a = ta[oka]

    for bi, ent in enumerate(ribbons['plan_w']):
        if len(pts_w) >= 2:
            idx = min(len(pts_w) - 1, int(round((bi + 1) * (len(pts_w) - 1) / RIBBON_PTS)))
            ent.set_pos([float(pts_w[idx, 0]), float(pts_w[idx, 1]), 0.016])
        else:
            ent.set_pos([0.0, 0.0, -5.0])
    for bi, ent in enumerate(ribbons['alt_w']):
        if len(pts_a) >= 2:
            idx = min(len(pts_a) - 1, int(round((bi + 1) * (len(pts_a) - 1) / RIBBON_PTS)))
            ent.set_pos([float(pts_a[idx, 0]), float(pts_a[idx, 1]), 0.013])
        else:
            ent.set_pos([0.0, 0.0, -5.0])


def _pick_spotlight_window(info, poses, wxy):
    """Find the most informative 30-frame (3.0s sim) negotiation window where counterfactual reaction & proximity peak."""
    best_i, best_score = -1, -1.0
    pf = info['per_frame']
    for i in range(25, len(poses) - 35):
        tau = float(pf[i].get('max_tau_m', 0.0))
        d_min = float(np.linalg.norm(wxy[i] - poses[i, :2][None], axis=-1).min()) if wxy.shape[1] else 9.0
        # Reward large counterfactual reaction right when Go2 is actively negotiating near a walker (< 1.5 m)
        score = tau * (1.8 if d_min < 1.45 else (1.0 if d_min < 2.2 else 0.2))
        if score > best_score:
            best_score, best_i = score, i
    if best_i < 0 or best_score < 0.12:
        return None
    return (max(15, best_i - 10), min(len(poses) - 15, best_i + 20), best_i)


def render_video(trace_dir: Path, out_mp4: Path, title_label: str = '', fps: int = 20, spotlight: bool = True):
    import genesis as gs

    info = json.loads((trace_dir / 'info.json').read_text())
    tr = np.load(trace_dir / 'trace.npz')
    poses, joints, wxy = tr['pose'], tr['joints'], tr['walkers_xy']
    ego_rgb, slot_own = tr['ego_rgb'], tr['slot_own']
    lifted_xy, lifted_v = tr['lifted_xy'], tr['lifted_valid']
    matched = tr['matched_slots'] if 'matched_slots' in tr else None
    plan_r, plan_w = tr['plan_robot'], tr['plan_walkers']
    alt_r = tr['alt_robot'] if 'alt_robot' in tr else None
    alt_w = tr['alt_walkers'] if 'alt_walkers' in tr else None
    fan_r = tr['fan_robot'] if 'fan_robot' in tr else None
    n_frames = len(poses)

    gs.init(backend=gs.cpu, logging_level='warning')
    scene, robot, dofs, walker_ents, ribbons, cam, mesh_tmp = _build_3d_scene(
        info, wxy[0], poses[0], (MAIN_W, MAIN_H), with_ribbons=True,
    )

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        'ffmpeg', '-y', '-f', 'rawvideo', '-vcodec', 'rawvideo', '-pix_fmt', 'rgb24',
        '-s', f'{W}x{H}', '-r', str(fps), '-i', '-',
        '-c:v', 'libx264', '-crf', '18', '-preset', 'medium', '-pix_fmt', 'yuv420p',
        '-movflags', '+faststart', str(out_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)

    spot = _pick_spotlight_window(info, poses, wxy) if spotlight else None
    if spot is not None:
        print(f'  Spotlight slow-mo window: frames {spot[0]}..{spot[1]} (peak at {spot[2]}, τ={info["per_frame"][spot[2]].get("max_tau_m", 0):.2f}m)', flush=True)

    cam_pos = cam_tgt = heading = None
    alpha = 0.14
    f_title = _font(True, 21)
    f_stat = _font(False, 17)
    f_badge = _font(True, 16)
    f_spot_h = _font(True, 19)
    f_spot_b = _font(False, 16)
    header_title = title_label or f"Unitree Go2 (500-Hz Genesis) · {info['walkers']} {info['kind']} walkers · Maze {info['maze']}"
    still_indices = {n_frames // 3, (2 * n_frames) // 3}
    if spot is not None:
        still_indices.add(spot[2])

    tau_hist = []
    t0 = time.time()
    for i in range(n_frames):
        p = poses[i]
        robot.set_pos(p[:3])
        robot.set_quat(p[3:7])
        robot.set_dofs_position(joints[i], dofs)
        for k, (ent, h_m) in enumerate(walker_ents):
            ent.set_pos([float(wxy[i, k, 0]), float(wxy[i, k, 1]), h_m / 2])

        pf = info['per_frame'][i]
        max_tau = float(pf.get('max_tau_m', 0.0))
        tau_slot = int(pf.get('tau_slot', -1))
        tau_hist.append(max_tau)
        _update_ribbons(ribbons, plan_r[i], plan_w[i], alt_w[i] if alt_w is not None else None, max_tau, tau_slot)

        yaw = _yaw_from_wxyz(p[3:7])
        h_v = np.array([math.cos(yaw), math.sin(yaw)])
        heading = h_v if heading is None else (1 - alpha * 0.6) * heading + alpha * 0.6 * h_v
        heading = heading / (np.linalg.norm(heading) + 1e-8)
        p_des = np.array([p[0] - 1.55 * heading[0], p[1] - 1.55 * heading[1], 3.35])
        t_des = np.array([p[0] + 0.45 * heading[0], p[1] + 0.45 * heading[1], 0.25])
        cam_pos = p_des if cam_pos is None else (1 - alpha) * cam_pos + alpha * p_des
        cam_tgt = t_des if cam_tgt is None else (1 - alpha) * cam_tgt + alpha * t_des
        cam.set_pose(pos=cam_pos, lookat=cam_tgt, up=(0.0, 0.0, 1.0))
        scene.visualizer.update(force=True)
        main_rgb = np.asarray(cam.render(rgb=True, depth=False, segmentation=False, normal=False)[0]).reshape(MAIN_H, MAIN_W, 3).astype(np.uint8)

        canvas = Image.new('RGB', (W, H), (12, 16, 22))
        canvas.paste(Image.fromarray(main_rgb), (0, BAR_H))

        # Top-right: Crisp live onboard RGB + subtle background / bright foreground matched walker slot contour
        ego_img = _overlay_slots(ego_rgb[i], slot_own[i], matched[i] if matched is not None else None,
                                 p[:2], lifted_xy[i], lifted_v[i])
        ego_img = ego_img.resize((RIGHT_W, EGO_H), Image.Resampling.BILINEAR)
        ed = ImageDraw.Draw(ego_img)
        ed.rectangle((0, 0, RIGHT_W, 32), fill=(12, 16, 22))
        ed.text((14, 6), 'Live Onboard Go2 RGB + Unsupervised VideoSAUR Slots', fill=(235, 240, 248), font=f_badge)
        canvas.paste(ego_img, (MAIN_W, BAR_H))

        # Bottom-right: Counterfactual dual-future minimap + 78° FOV cone + reaction gauge
        mm = _draw_minimap(
            info, p[:2], yaw, poses[:i + 1, :2], wxy[i], lifted_xy[i], lifted_v[i],
            matched[i] if matched is not None else None,
            plan_r[i], plan_w[i],
            alt_r=alt_r[i] if alt_r is not None else None,
            alt_w=alt_w[i] if alt_w is not None else None,
            fan_r=fan_r[i] if fan_r is not None else None,
            max_tau_m=max_tau, tau_history=tau_hist,
        )
        canvas.paste(mm, (MAIN_W, BAR_H + EGO_H))

        # Top HUD bar
        cd = ImageDraw.Draw(canvas)
        cd.rectangle((0, 0, W, BAR_H), fill=(16, 22, 32))
        cd.line((0, BAR_H - 1, W, BAR_H - 1), fill=(48, 60, 78), width=2)
        cd.line((MAIN_W, BAR_H, MAIN_W, H), fill=(48, 60, 78), width=2)
        in_spot = spot is not None and spot[0] <= i <= spot[1]
        spd_lbl = '1× SLOW-MO' if in_spot else '2×'
        phase = pf['phase']
        ph_col = (255, 165, 60) if phase == 'OUTBOUND' else (74, 222, 128)
        cd.text((18, 16), header_title, fill=(242, 246, 252), font=f_title)
        stat_txt = f"t = {pf['t_s']:5.1f}s ({spd_lbl})  |  Clr: {pf['clearance_m']:.2f} m  |  Plan: {pf['plan_ms']:.0f} ms"
        cd.text((1160, 17), stat_txt, fill=(205, 214, 226), font=f_stat)
        cd.text((1755, 16), phase, fill=ph_col, font=f_title)

        # 3-D floor-ribbon legend pill in bottom-left of 3-D view
        cd.rounded_rectangle((18, H - 46, 610, H - 14), radius=6, fill=(14, 20, 30), outline=(48, 60, 78), width=1)
        cd.ellipse((30, H - 36, 42, H - 24), fill=(74, 222, 128))
        cd.text((48, H - 38), 'Chosen Plan A', fill=(220, 232, 245), font=_font(False, 14))
        cd.ellipse((165, H - 36, 177, H - 24), fill=(244, 114, 182))
        cd.text((183, H - 38), 'Pred. Walker (Plan A)', fill=(220, 232, 245), font=_font(False, 14))
        cd.ellipse((355, H - 36, 367, H - 24), fill=(251, 191, 36))
        cd.text((373, H - 38), 'Counterfactual Alt (Plan B)', fill=(220, 232, 245), font=_font(False, 14))

        # Slow-motion counterfactual spotlight banner during peak negotiation
        if in_spot:
            cd.rounded_rectangle((22, BAR_H + 18, 760, BAR_H + 106), radius=8,
                                 fill=(14, 20, 32), outline=(244, 114, 182), width=2)
            cd.text((38, BAR_H + 28),
                    f'PROSPECTIVE COUNTERFACTUAL SPOTLIGHT (1× real-time)  ·  ‖τ̂‖ = {max_tau:.2f} m',
                    fill=(244, 114, 182), font=f_spot_h)
            cd.text((38, BAR_H + 58),
                    'Comparing Plan A (green → pink walker response) vs. Alt Plan B (amber dashed) BEFORE acting',
                    fill=(232, 240, 248), font=f_spot_b)

        raw = canvas.tobytes()
        proc.stdin.write(raw)
        if in_spot:
            proc.stdin.write(raw)  # 2x frame hold -> 1x real-time slow-motion!
        if i in still_indices:
            canvas.save(out_mp4.with_name(f'{out_mp4.stem}_frame{i:04d}.png'))
        if (i + 1) % 100 == 0 or i + 1 == n_frames:
            print(f'  rendered {i + 1}/{n_frames} frames ({time.time() - t0:.1f}s)', flush=True)

    # Final result card (2s hold)
    cd = ImageDraw.Draw(canvas)
    cd.rectangle((200, 420, 1060, 625), fill=(12, 18, 28), outline=(74, 222, 128), width=3)
    res_head = 'ROUND TRIP COMPLETE' if info['round_trip'] else f"EXIT: {info['exit'].upper()}"
    cd.text((240, 452), res_head, fill=(74, 222, 128) if info['round_trip'] else (248, 113, 113), font=_font(True, 34))
    c_txt = 'Contacts: 0' if info['round_trip'] else f"Exit: {info['exit']}"
    cd.text((240, 512), f"Simulated time: {info['simulated_s']} s   |   Min clearance: {info['minimum_clearance_m']:.2f} m   |   {c_txt}",
            fill=(235, 240, 248), font=_font(False, 22))
    tex_note = ('Live textured scene (Bricks097 walls + WoodFloor043 parquet; unseen in training)'
                if info.get('demo_textures', True) else 'Benchmark appearance (matched live & 3rd-person)')
    cd.text((240, 558), tex_note, fill=(160, 176, 196), font=_font(False, 17))
    end_bytes = canvas.tobytes()
    for _ in range(fps * 2):
        proc.stdin.write(end_bytes)

    proc.stdin.close()
    proc.wait()
    mesh_tmp.cleanup()
    print(f'Wrote {out_mp4} ({out_mp4.stat().st_size / 1e6:.1f} MB)', flush=True)


def render_splitscreen(left_dir: Path, right_dir: Path, out_mp4: Path, *,
                       left_label: str, right_label: str, title: str,
                       right_note: str = '', fps: int = 20):
    """Render a synchronised 1920x1080 side-by-side causal comparison on the exact same live-textured episode."""
    import genesis as gs

    li = json.loads((left_dir / 'info.json').read_text())
    ri = json.loads((right_dir / 'info.json').read_text())
    lt, rt = np.load(left_dir / 'trace.npz'), np.load(right_dir / 'trace.npz')

    half_w = W // 2
    sub_bar = 42
    view_h = 620
    map_h = H - BAR_H - sub_bar - view_h

    # Render each half's 3-D sequence into memory-light uint8 arrays using ONE Genesis scene sequentially
    gs.init(backend=gs.cpu, logging_level='warning')
    scene, robot, dofs, walker_ents, ribbons, cam, mesh_tmp = _build_3d_scene(
        li, lt['walkers_xy'][0], lt['pose'][0], (half_w, view_h), with_ribbons=True,
    )

    n_total = max(len(lt['pose']), len(rt['pose']))
    # Cap at left_len + 80 frames (4s extra) if right timed out much later so viewer watches left finish cleanly
    n_total = min(n_total, len(lt['pose']) + 80)

    def _render_half_3d(info, tr, n_out):
        poses, joints, wxy = tr['pose'], tr['joints'], tr['walkers_xy']
        pr, pw = tr['plan_robot'], tr['plan_walkers']
        aw = tr['alt_walkers'] if 'alt_walkers' in tr else None
        cam_pos = cam_tgt = heading = None
        alpha = 0.14
        frames_rgb = []
        for idx in range(min(len(poses), n_out)):
            p = poses[idx]
            robot.set_pos(p[:3])
            robot.set_quat(p[3:7])
            robot.set_dofs_position(joints[idx], dofs)
            for k, (ent, h_m) in enumerate(walker_ents):
                ent.set_pos([float(wxy[idx, k, 0]), float(wxy[idx, k, 1]), h_m / 2])
            pf = info['per_frame'][idx]
            _update_ribbons(ribbons, pr[idx], pw[idx], aw[idx] if aw is not None else None,
                            float(pf.get('max_tau_m', 0.0)), int(pf.get('tau_slot', -1)))
            yaw = _yaw_from_wxyz(p[3:7])
            h_v = np.array([math.cos(yaw), math.sin(yaw)])
            heading = h_v if heading is None else (1 - alpha * 0.6) * heading + alpha * 0.6 * h_v
            heading = heading / (np.linalg.norm(heading) + 1e-8)
            p_des = np.array([p[0] - 1.55 * heading[0], p[1] - 1.55 * heading[1], 3.35])
            t_des = np.array([p[0] + 0.45 * heading[0], p[1] + 0.45 * heading[1], 0.25])
            cam_pos = p_des if cam_pos is None else (1 - alpha) * cam_pos + alpha * p_des
            cam_tgt = t_des if cam_tgt is None else (1 - alpha) * cam_tgt + alpha * t_des
            cam.set_pose(pos=cam_pos, lookat=cam_tgt, up=(0.0, 0.0, 1.0))
            scene.visualizer.update(force=True)
            rgb = np.asarray(cam.render(rgb=True, depth=False, segmentation=False, normal=False)[0]).reshape(view_h, half_w, 3).astype(np.uint8)
            frames_rgb.append(rgb)
        return frames_rgb

    print(f'  Rendering left 3-D half ({min(len(lt["pose"]), n_total)} frames)...', flush=True)
    left_3d = _render_half_3d(li, lt, n_total)
    print(f'  Rendering right 3-D half ({min(len(rt["pose"]), n_total)} frames)...', flush=True)
    right_3d = _render_half_3d(ri, rt, n_total)
    mesh_tmp.cleanup()

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        'ffmpeg', '-y', '-f', 'rawvideo', '-vcodec', 'rawvideo', '-pix_fmt', 'rgb24',
        '-s', f'{W}x{H}', '-r', str(fps), '-i', '-',
        '-c:v', 'libx264', '-crf', '18', '-preset', 'medium', '-pix_fmt', 'yuv420p',
        '-movflags', '+faststart', str(out_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)

    f_top = _font(True, 22)
    f_sub = _font(True, 18)
    f_stat = _font(False, 16)
    f_ov = _font(True, 28)
    f_ov2 = _font(False, 18)
    still_set = {n_total // 2, n_total - 1}

    for i in range(n_total):
        canvas = Image.new('RGB', (W, H), (12, 16, 22))
        cd = ImageDraw.Draw(canvas)

        for side, (xoff, info, tr, imgs, label, accent) in enumerate((
            (0, li, lt, left_3d, left_label, (74, 222, 128)),
            (half_w, ri, rt, right_3d, right_label, (248, 113, 113)),
        )):
            fi = min(i, len(imgs) - 1)
            finished = i >= len(imgs) - 1
            canvas.paste(Image.fromarray(imgs[fi]), (xoff, BAR_H + sub_bar))

            # Sub-header bar
            cd.rectangle((xoff, BAR_H, xoff + half_w, BAR_H + sub_bar), fill=(20, 27, 38))
            pf = info['per_frame'][fi]
            cd.text((xoff + 16, BAR_H + 10), label, fill=accent, font=f_sub)
            st_s = f"t = {pf['t_s']:4.1f}s  |  Clr: {pf['clearance_m']:.2f}m  |  {pf['phase']}"
            cd.text((xoff + half_w - 300, BAR_H + 12), st_s, fill=(210, 220, 232), font=f_stat)

            # Bottom minimap
            p = tr['pose'][fi]
            yaw = _yaw_from_wxyz(p[3:7])
            mm = _draw_minimap(
                info, p[:2], yaw, tr['pose'][:fi + 1, :2], tr['walkers_xy'][fi],
                tr['lifted_xy'][fi], tr['lifted_valid'][fi],
                tr['matched_slots'][fi] if 'matched_slots' in tr else None,
                tr['plan_robot'][fi], tr['plan_walkers'][fi],
                alt_r=tr['alt_robot'][fi] if 'alt_robot' in tr else None,
                alt_w=tr['alt_walkers'][fi] if 'alt_walkers' in tr else None,
                fan_r=tr['fan_robot'][fi] if 'fan_robot' in tr else None,
                max_tau_m=float(pf.get('max_tau_m', 0.0)),
                size=(half_w, map_h), compact=True,
            )
            canvas.paste(mm, (xoff, BAR_H + sub_bar + view_h))

            # Outcome freeze-frame overlay when an arm ends
            if finished and (info['round_trip'] or info['exit'] != 'timeout' or i >= n_total - 20):
                bx0, by0, bx1, by1 = xoff + 90, BAR_H + sub_bar + 220, xoff + half_w - 90, BAR_H + sub_bar + 380
                ok_arm = info['round_trip']
                ocol = (74, 222, 128) if ok_arm else (248, 113, 113)
                cd.rounded_rectangle((bx0, by0, bx1, by1), radius=10, fill=(12, 18, 28), outline=ocol, width=3)
                if ok_arm:
                    h1 = f"ROUND TRIP COMPLETE ({info['simulated_s']} s)"
                    h2 = f"Min clearance: {info['minimum_clearance_m']:.2f} m   |   Contacts: 0"
                elif info['exit'] == 'contact_walker':
                    h1 = f"WALKER CONTACT @ {info['simulated_s']} s"
                    h2 = 'Mission aborted by 500-Hz rigid-body contact guard'
                elif info['exit'] == 'contact_wall':
                    h1 = f"WALL CONTACT @ {info['simulated_s']} s"
                    h2 = 'Aborted while dodging walker (500-Hz rigid-body guard)'
                else:
                    h1 = right_note or f"DEADLOCKED / TIMEOUT ({info['simulated_s']} s+)"
                    h2 = 'Failed to clear corridor while Full model completed'
                cd.text((bx0 + 26, by0 + 34), h1, fill=ocol, font=f_ov)
                cd.text((bx0 + 26, by0 + 96), h2, fill=(225, 232, 242), font=f_ov2)

        # Global top bar & centre divider
        cd.rectangle((0, 0, W, BAR_H), fill=(14, 19, 28))
        cd.text((20, 15), title, fill=(242, 246, 252), font=f_top)
        cd.text((W - 310, 18), 'Synced 2× speed · Same seed & textures', fill=(170, 184, 202), font=f_stat)
        cd.line((0, BAR_H - 1, W, BAR_H - 1), fill=(52, 66, 86), width=2)
        cd.line((half_w, BAR_H, half_w, H), fill=(70, 86, 110), width=3)

        raw = canvas.tobytes()
        proc.stdin.write(raw)
        if i in still_set:
            canvas.save(out_mp4.with_name(f'{out_mp4.stem}_frame{i:04d}.png'))

    # Hold final splitscreen frame for 2.5 seconds
    for _ in range(int(fps * 2.5)):
        proc.stdin.write(raw)

    proc.stdin.close()
    proc.wait()
    print(f'Wrote {out_mp4} ({out_mp4.stat().st_size / 1e6:.1f} MB)', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)
    for name in ('record', 'make'):
        s = sub.add_parser(name)
        s.add_argument('--trace-dir', type=Path)
        s.add_argument('--out', type=Path)
        s.add_argument('--set', default='validation')
        s.add_argument('--maze', type=int, required=True)
        s.add_argument('--episode', type=int, required=True)
        s.add_argument('--walkers', type=int, required=True)
        s.add_argument('--kind', choices=('rude', 'polite', 'reactive', 'none'), required=True)
        s.add_argument('--model', required=True)
        s.add_argument('--title', default='')
        s.add_argument('--fps', type=int, default=20)
        s.add_argument('--max-frames', type=int, default=FRAMES)
        s.add_argument('--no-demo-textures', action='store_true')
        s.add_argument('--no-spotlight', action='store_true')

    r = sub.add_parser('render')
    r.add_argument('--trace-dir', required=True, type=Path)
    r.add_argument('--out', required=True, type=Path)
    r.add_argument('--title', default='')
    r.add_argument('--fps', type=int, default=20)
    r.add_argument('--no-spotlight', action='store_true')

    sp = sub.add_parser('splitscreen')
    sp.add_argument('--left', required=True, type=Path)
    sp.add_argument('--right', required=True, type=Path)
    sp.add_argument('--out', required=True, type=Path)
    sp.add_argument('--left-label', required=True)
    sp.add_argument('--right-label', required=True)
    sp.add_argument('--title', required=True)
    sp.add_argument('--right-note', default='')
    sp.add_argument('--fps', type=int, default=20)

    a = p.parse_args()
    if a.cmd == 'record':
        record_episode(a.trace_dir, set_name=a.set, maze=a.maze, episode_index=a.episode,
                       walkers=a.walkers, kind=a.kind, model=a.model,
                       demo_textures=not a.no_demo_textures, max_frames=a.max_frames)
    elif a.cmd == 'render':
        render_video(a.trace_dir, a.out, title_label=a.title, fps=a.fps, spotlight=not a.no_spotlight)
    elif a.cmd == 'splitscreen':
        render_splitscreen(a.left, a.right, a.out, left_label=a.left_label, right_label=a.right_label,
                           title=a.title, right_note=a.right_note, fps=a.fps)
    else:
        tdir = a.trace_dir or a.out.with_suffix('') / 'trace'
        rec_cmd = [sys.executable, '-m', 'go2nav.eval.p120_hero_video', 'record',
                   '--trace-dir', str(tdir), '--set', a.set, '--maze', str(a.maze),
                   '--episode', str(a.episode), '--walkers', str(a.walkers),
                   '--kind', a.kind, '--model', a.model, '--max-frames', str(a.max_frames)]
        if a.no_demo_textures:
            rec_cmd.append('--no-demo-textures')
        subprocess.run(rec_cmd, check=True)
        ren_cmd = [sys.executable, '-m', 'go2nav.eval.p120_hero_video', 'render',
                   '--trace-dir', str(tdir), '--out', str(a.out),
                   '--title', a.title, '--fps', str(a.fps)]
        if a.no_spotlight:
            ren_cmd.append('--no-spotlight')
        subprocess.run(ren_cmd, check=True)


if __name__ == '__main__':
    main()

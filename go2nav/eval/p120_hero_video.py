"""Presentation hero video generator for P120 full-physics 500-Hz Unitree Go2 Genesis missions.

    python -m go2nav.eval.p120_hero_video make --maze 17 --episode 1 --walkers 4 --kind rude \
        --model lifted_visual:outputs/go2_lifted/runs/p118_s1/world.pt \
        --out outputs/go2_lifted/paper_bundle/videos/hero_4walkers_m17e1.mp4

Runs two clean subprocesses (Genesis permits one `gs.init` per process):
1. `record`: executes the exact P120 500-Hz rigid-body MissionSession + 50-Hz continuous PPO controller + P17 Planner
   (recording poses, 12 leg joints, moving walkers, onboard 640x480 RGB, VideoSAUR `s2` slot masks, lifted positions,
   and the chosen plan's predicted robot + counterfactual walker trajectories).
2. `render`: kinematically re-renders a smooth third-person drone follow camera in a textured presentation scene
   alongside the live onboard RGB + slot-mask inset and top-down counterfactual planning minimap into a 1920x1080
   H.264 MP4 (2x real time, 20 fps) plus representative keyframe PNG stills.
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

from go2nav.eval.genesis_missions import ARRIVAL_RADIUS_M, CONTINUOUS_POLICY, POLICY_STEPS_PER_FRAME, _contact_exit
from go2nav.eval.kinematic_missions import FRAMES, placement_for

REPO = Path(__file__).resolve().parents[2]
FLOOR_TEXTURE = REPO / 'assets/textures/floor/WoodFloor043.jpg'
WALL_TEXTURE = REPO / 'assets/textures/wall/PaintedPlaster017.jpg'
W, H = 1920, 1080
BAR_H = 56
MAIN_W, MAIN_H = 1260, H - BAR_H
RIGHT_W = W - MAIN_W
EGO_H = 480
MAP_H = H - BAR_H - EGO_H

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


def record_episode(trace_dir: Path, *, set_name: str, maze: int, episode_index: int, walkers: int, kind: str,
                   model: str, horizon_s: float = 6.4, terminal: str = 'walkers', seed: int = 0,
                   demo_textures: bool = True):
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

    # Hook Planner to capture chosen robot path + predicted walker trajectories without altering decisions
    captured = {'robot_xy': None, 'walkers_pred': None}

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

        def _wrap_walkers(snapshot, xy, yaw, frames, geometry=None, requested=None):
            res = orig_walkers(snapshot, xy, yaw, frames, geometry=geometry, requested=requested)
            w_arr = res[0] if isinstance(res, tuple) else res
            last_batch['xy'] = np.asarray(xy, np.float32).copy()
            last_batch['w'] = np.asarray(w_arr, np.float32).copy()
            return res

        def _wrap_choose(total, terms):
            idx = orig_choose(total, terms)
            if last_batch['xy'] is not None:
                captured['robot_xy'] = last_batch['xy'][idx].copy()
                captured['walkers_pred'] = last_batch['w'][idx].copy()
            return idx

        planner.model.walkers = _wrap_walkers
        planner.choose = _wrap_choose

        observes = hasattr(planner.model, 'observe')
        observes_rgb = hasattr(planner.model, 'observe_rgb')
        leg_dofs = session.world.leg_dofs

        rec_pose, rec_joints, rec_wxy = [], [], []
        rec_rgb, rec_own, rec_lifted_xy, rec_lifted_v = [], [], [], []
        rec_plan_r, rec_plan_w = [], []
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

                # Store frame data
                rec_pose.append(np.concatenate([pos3, wxyz]).astype(np.float32))
                rec_joints.append(qpos)
                rec_wxy.append(w_xy.astype(np.float32))
                rec_rgb.append(np.asarray(rgb, np.uint8))

                own = getattr(planner.model, 'last_own', None)
                rec_own.append(own.astype(np.uint8) if own is not None else np.full((24, 32), 255, np.uint8))
                if hasattr(planner.model, 'cam_frames') and planner.model.cam_frames:
                    cf = planner.model.cam_frames[-1]
                    rec_lifted_xy.append(cf['xy'].astype(np.float32))
                    rec_lifted_v.append(cf['valid'].astype(bool))
                else:
                    rec_lifted_xy.append(np.zeros((6, 2), np.float32))
                    rec_lifted_v.append(np.zeros(6, bool))

                pr = captured['robot_xy']
                pw = captured['walkers_pred']
                t_h = int(round(horizon_s / FRAME_S))
                rec_plan_r.append(pr[:t_h] if pr is not None else np.full((t_h, 2), np.nan, np.float32))
                if pw is not None:
                    pw_pad = np.full((t_h, 6, 2), np.nan, np.float32)
                    ns = min(6, pw.shape[1])
                    pw_pad[:min(t_h, pw.shape[0]), :ns] = pw[:t_h, :ns]
                    rec_plan_w.append(pw_pad)
                else:
                    rec_plan_w.append(np.full((t_h, 6, 2), np.nan, np.float32))

                rec_meta.append(dict(
                    frame=frame, t_s=round(frame * FRAME_S, 2), phase=state['phase'],
                    clearance_m=round(clr, 3), plan_ms=round(last_plan_ms, 1),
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
        plan_robot=np.stack(rec_plan_r, 0),
        plan_walkers=np.stack(rec_plan_w, 0),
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
    print(f'Recorded {len(rec_pose)} frames ({info["simulated_s"]}s sim, exit={exit_}) in {info["wall_s"]}s', flush=True)


def _overlay_slots(rgb: np.ndarray, own: np.ndarray, alpha: float = 0.28) -> Image.Image:
    if own.max() == 255:
        return Image.fromarray(rgb)
    # Paint slot tint onto ego frame (subtle translucent mask)
    mask_rgb = SLOT_PALETTE[np.clip(own, 0, len(SLOT_PALETTE) - 1)]
    mask_img = Image.fromarray(mask_rgb).resize((rgb.shape[1], rgb.shape[0]), Image.Resampling.NEAREST)
    m_arr = np.asarray(mask_img, np.float32)
    blended = ((1.0 - alpha) * rgb.astype(np.float32) + alpha * m_arr).clip(0, 255).astype(np.uint8)
    return Image.fromarray(blended)


def _draw_minimap(info, pose_xy, yaw, trail_xy, w_xy, lifted_xy, lifted_v, plan_r, plan_w, size=(RIGHT_W, MAP_H)):
    mw, mh = size
    img = Image.new('RGB', (mw, mh), (15, 20, 28))
    d = ImageDraw.Draw(img)
    walls = info['walls']
    xs = [w['centre_xyz'][0] for w in walls]
    ys = [w['centre_xyz'][1] for w in walls]
    x0, x1 = min(xs) - 0.65, max(xs) + 0.65
    y0, y1 = min(ys) - 0.65, max(ys) + 0.65
    pad_top, pad_bot, pad_x = 38, 40, 24
    scale = min((mw - 2 * pad_x) / (x1 - x0), (mh - pad_top - pad_bot) / (y1 - y0))
    ox = (mw - (x1 - x0) * scale) / 2
    oy = pad_top + (mh - pad_top - pad_bot - (y1 - y0) * scale) / 2

    def to(p):
        return float(ox + (p[0] - x0) * scale), float(oy + (y1 - p[1]) * scale)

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
    d.ellipse((hx - 9, hy - 9, hx + 9, hy + 9), fill=(66, 153, 255), outline=(255, 255, 255), width=2)
    d.ellipse((gx - 9, gy - 9, gx + 9, gy + 9), fill=(255, 145, 40), outline=(255, 255, 255), width=2)

    # Robot trail
    if len(trail_xy) >= 2:
        pts = [to(p) for p in trail_xy[::2]]
        d.line(pts, fill=(56, 189, 248), width=3)

    # Predicted future walker trajectories under chosen plan (amber/magenta)
    if np.isfinite(plan_w).any():
        for s in range(plan_w.shape[1]):
            tr = plan_w[:, s]
            ok = np.isfinite(tr).all(-1) & (np.abs(tr[:, 0]) < 50)
            if ok.sum() >= 2:
                pts = [to(p) for p in tr[ok][::2]]
                d.line(pts, fill=(244, 114, 182), width=3)
                ex, ey = pts[-1]
                d.ellipse((ex - 4, ey - 4, ex + 4, ey + 4), fill=(244, 114, 182))

    # Chosen candidate robot trajectory (bright green)
    ok_r = np.isfinite(plan_r).all(-1)
    if ok_r.sum() >= 2:
        pts = [to(p) for p in plan_r[ok_r][::2]]
        d.line(pts, fill=(74, 222, 128), width=4)

    # Lifted visual slot positions (bright cyan rings)
    for k in range(len(lifted_v)):
        if lifted_v[k] and np.isfinite(lifted_xy[k]).all():
            lx, ly = to(lifted_xy[k])
            d.ellipse((lx - 8, ly - 8, lx + 8, ly + 8), outline=(56, 248, 220), width=2)

    # Ground-truth moving walkers (solid coral circles, radius 0.175 m)
    wr = max(6.0, 0.175 * scale)
    for w in w_xy:
        wx, wy = to(w)
        d.ellipse((wx - wr, wy - wr, wx + wr, wy + wr), fill=(239, 68, 68), outline=(255, 255, 255), width=2)

    # Go2 footprint + heading triangle
    rx, ry = to(pose_xy)
    R = _rot2(yaw)
    tri = [to(pose_xy + R @ np.array([0.28, 0.0])),
           to(pose_xy + R @ np.array([-0.18, 0.16])),
           to(pose_xy + R @ np.array([-0.18, -0.16]))]
    d.polygon(tri, fill=(96, 210, 255), outline=(255, 255, 255))

    # Title + compact legend
    d.text((16, 10), 'Top-Down Counterfactual Planning View', fill=(235, 240, 248), font=_font(True, 17))
    ly = mh - 26
    legend = [
        ((96, 210, 255), 'Go2'),
        ((74, 222, 128), 'Chosen Plan'),
        ((239, 68, 68), 'Walkers'),
        ((244, 114, 182), 'Predicted Walker Traj.'),
        ((56, 248, 220), 'Lifted Slots'),
    ]
    lx = 16
    for col, lab in legend:
        d.rectangle((lx, ly + 3, lx + 11, ly + 14), fill=col)
        d.text((lx + 15, ly), lab, fill=(205, 214, 226), font=_font(False, 13))
        lx += 24 + len(lab) * 7
    return img


def render_video(trace_dir: Path, out_mp4: Path, title_label: str = '', fps: int = 20):
    import genesis as gs
    from go2nav.sim import appearance, demo_appearance
    from go2nav.sim.scene import LEG_JOINTS, go2_urdf

    info = json.loads((trace_dir / 'info.json').read_text())
    tr = np.load(trace_dir / 'trace.npz')
    poses = tr['pose']          # (N, 7): pos3 + wxyz
    joints = tr['joints']       # (N, 12)
    wxy = tr['walkers_xy']      # (N, W, 2)
    ego_rgb = tr['ego_rgb']     # (N, 480, 640, 3)
    slot_own = tr['slot_own']   # (N, 24, 32)
    lifted_xy = tr['lifted_xy']
    lifted_v = tr['lifted_valid']
    plan_r = tr['plan_robot']
    plan_w = tr['plan_walkers']
    n_frames = len(poses)

    gs.init(backend=gs.cpu, logging_level='warning')
    light = gs.options.vis.DirectionalLight(dir=(-0.45, -0.35, -1.0), color=(1.0, 0.97, 0.92), intensity=3.8)
    vis = gs.options.VisOptions(shadow=True, ambient_light=(0.38, 0.38, 0.40), background_color=(0.86, 0.90, 0.95),
                                plane_reflection=False, lights=[light])
    scene = gs.Scene(show_viewer=False, vis_options=vis, renderer=gs.renderers.Rasterizer())

    # Build the EXACT same visual floor and wall meshes seen live by the onboard camera during recording
    use_demo = bool(info.get('demo_textures', True))
    if use_demo:
        meshes = demo_appearance.surfaces(info['walls'])
    else:
        meshes = appearance.surfaces(info['walls'], info.get('appearance_arm', 'distinctive'),
                                     int(info.get('appearance_seed', 0)))
    mesh_tmp = tempfile.TemporaryDirectory(prefix='hero_mesh_')
    mesh_dir = Path(mesh_tmp.name)
    for name, mesh in meshes:
        loaded = appearance.through_ply(mesh, mesh_dir / f'{name}.ply')
        scene.add_entity(gs.morphs.MeshSet(files=[loaded], fixed=True, collision=False, visualization=True,
                                           decimate=False, convexify=False, align=False,
                                           file_meshes_are_zup=True), name=name)

    # Flat floor-only Home (blue) and Goal (orange) target pads — no vertical poles so nothing ever clips the robot
    for morph, surf in (
        (gs.morphs.Cylinder(radius=0.38, height=0.008, pos=(*info['goal'], 0.004)), gs.surfaces.Emission(color=(1.0, 0.55, 0.12))),
        (gs.morphs.Cylinder(radius=0.26, height=0.010, pos=(*info['goal'], 0.005)), gs.surfaces.Default(color=(0.18, 0.14, 0.12))),
        (gs.morphs.Cylinder(radius=0.12, height=0.012, pos=(*info['goal'], 0.006)), gs.surfaces.Emission(color=(1.0, 0.65, 0.22))),
        (gs.morphs.Cylinder(radius=0.38, height=0.008, pos=(*info['home'], 0.004)), gs.surfaces.Emission(color=(0.28, 0.60, 1.0))),
        (gs.morphs.Cylinder(radius=0.26, height=0.010, pos=(*info['home'], 0.005)), gs.surfaces.Default(color=(0.12, 0.16, 0.22))),
    ):
        morph.fixed, morph.collision = True, False
        scene.add_entity(morph, surface=surf)

    # Moving walker cylinders
    walker_ents = []
    for k, (col, h_m) in enumerate(zip(info['walker_colours'], info['walker_heights'])):
        ent = scene.add_entity(
            gs.morphs.Cylinder(radius=0.175, height=h_m, pos=(float(wxy[0, k, 0]), float(wxy[0, k, 1]), h_m / 2),
                               fixed=False, collision=False),
            surface=gs.surfaces.Default(color=tuple(col)),
        )
        walker_ents.append((ent, h_m))

    robot = scene.add_entity(gs.morphs.URDF(file=str(go2_urdf()), pos=tuple(poses[0, :3]), fixed=False, collision=False))
    cam = scene.add_camera(res=(MAIN_W, MAIN_H), pos=(0.0, 0.0, 4.0), lookat=(0.0, 0.0, 0.0), fov=48, GUI=False, far=60.0)
    scene.build()
    jmap = {j.name: j for j in robot.joints}
    dofs = [int(np.asarray(jmap[n].dofs_idx_local).reshape(-1)[0]) for n in LEG_JOINTS]

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        'ffmpeg', '-y', '-f', 'rawvideo', '-vcodec', 'rawvideo', '-pix_fmt', 'rgb24',
        '-s', f'{W}x{H}', '-r', str(fps), '-i', '-',
        '-c:v', 'libx264', '-crf', '18', '-preset', 'medium', '-pix_fmt', 'yuv420p',
        '-movflags', '+faststart', str(out_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)

    cam_pos = cam_tgt = heading = None
    alpha = 0.14
    f_title = _font(True, 22)
    f_stat = _font(False, 18)
    f_badge = _font(True, 16)
    header_title = title_label or f"Unitree Go2 (500-Hz Genesis) · {info['walkers']} {info['kind']} walkers · Maze {info['maze']} Ep {info['episode']}"
    still_indices = {n_frames // 3, (2 * n_frames) // 3}

    t0 = time.time()
    for i in range(n_frames):
        p = poses[i]
        robot.set_pos(p[:3])
        robot.set_quat(p[3:7])
        robot.set_dofs_position(joints[i], dofs)
        for k, (ent, h_m) in enumerate(walker_ents):
            ent.set_pos([float(wxy[i, k, 0]), float(wxy[i, k, 1]), h_m / 2])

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

        # Top-right: Onboard Go2 RGB + VideoSAUR slot overlay
        ego_img = _overlay_slots(ego_rgb[i], slot_own[i], alpha=0.25)
        ego_img = ego_img.resize((RIGHT_W, EGO_H), Image.Resampling.BILINEAR)
        ed = ImageDraw.Draw(ego_img)
        ed.rectangle((0, 0, RIGHT_W, 32), fill=(12, 16, 22))
        ed.text((14, 6), 'Onboard Go2 RGB + Carried VideoSAUR s2 Slots', fill=(235, 240, 248), font=f_badge)
        canvas.paste(ego_img, (MAIN_W, BAR_H))

        # Bottom-right: Top-down counterfactual planning minimap
        mm = _draw_minimap(info, p[:2], yaw, poses[:i + 1, :2], wxy[i], lifted_xy[i], lifted_v[i], plan_r[i], plan_w[i])
        canvas.paste(mm, (MAIN_W, BAR_H + EGO_H))

        # Top bar
        cd = ImageDraw.Draw(canvas)
        cd.rectangle((0, 0, W, BAR_H), fill=(16, 22, 32))
        cd.line((0, BAR_H - 1, W, BAR_H - 1), fill=(48, 60, 78), width=2)
        cd.line((MAIN_W, BAR_H, MAIN_W, H), fill=(48, 60, 78), width=2)
        pf = info['per_frame'][i]
        phase = pf['phase']
        ph_col = (255, 165, 60) if phase == 'OUTBOUND' else (74, 222, 128)
        cd.text((20, 15), header_title, fill=(242, 246, 252), font=f_title)
        stat_txt = f"t = {pf['t_s']:5.1f}s (2×)   |   Clearance: {pf['clearance_m']:.2f} m   |   Plan: {pf['plan_ms']:.0f} ms   |   "
        cd.text((1120, 17), stat_txt, fill=(205, 214, 226), font=f_stat)
        cd.text((1740, 16), phase, fill=ph_col, font=f_title)

        raw = canvas.tobytes()
        proc.stdin.write(raw)
        if i in still_indices:
            canvas.save(out_mp4.with_name(f'{out_mp4.stem}_frame{i:04d}.png'))
        if (i + 1) % 100 == 0 or i + 1 == n_frames:
            print(f'  rendered {i + 1}/{n_frames} frames ({time.time() - t0:.1f}s)', flush=True)

    # Hold final result card for 2 seconds
    cd = ImageDraw.Draw(canvas)
    cd.rectangle((200, 420, 1060, 625), fill=(12, 18, 28), outline=(74, 222, 128), width=3)
    res_head = 'ROUND TRIP COMPLETE' if info['round_trip'] else f"EXIT: {info['exit'].upper()}"
    cd.text((240, 452), res_head, fill=(74, 222, 128) if info['round_trip'] else (248, 113, 113), font=_font(True, 34))
    c_txt = 'Contacts: 0' if info['round_trip'] else f"Exit: {info['exit']}"
    cd.text((240, 512), f"Simulated time: {info['simulated_s']} s   |   Min clearance: {info['minimum_clearance_m']:.2f} m   |   {c_txt}",
            fill=(235, 240, 248), font=_font(False, 22))
    tex_note = ('Live textured scene (Bricks097 walls + WoodFloor043 parquet; unseen in training)'
                if use_demo else 'Benchmark appearance (12.5-cm distinctive cells; matched live & 3rd-person)')
    cd.text((240, 558), tex_note, fill=(160, 176, 196), font=_font(False, 17))
    end_bytes = canvas.tobytes()
    for _ in range(fps * 2):
        proc.stdin.write(end_bytes)

    proc.stdin.close()
    proc.wait()
    mesh_tmp.cleanup()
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
        s.add_argument('--no-demo-textures', action='store_true')
    r = sub.add_parser('render')
    r.add_argument('--trace-dir', required=True, type=Path)
    r.add_argument('--out', required=True, type=Path)
    r.add_argument('--title', default='')
    r.add_argument('--fps', type=int, default=20)

    a = p.parse_args()
    if a.cmd == 'record':
        record_episode(a.trace_dir, set_name=a.set, maze=a.maze, episode_index=a.episode,
                       walkers=a.walkers, kind=a.kind, model=a.model,
                       demo_textures=not a.no_demo_textures)
    elif a.cmd == 'render':
        render_video(a.trace_dir, a.out, title_label=a.title, fps=a.fps)
    else:
        tdir = a.trace_dir or a.out.with_suffix('') / 'trace'
        rec_cmd = [sys.executable, '-m', 'go2nav.eval.p120_hero_video', 'record',
                   '--trace-dir', str(tdir), '--set', a.set, '--maze', str(a.maze),
                   '--episode', str(a.episode), '--walkers', str(a.walkers),
                   '--kind', a.kind, '--model', a.model]
        if a.no_demo_textures:
            rec_cmd.append('--no-demo-textures')
        subprocess.run(rec_cmd, check=True)
        subprocess.run([sys.executable, '-m', 'go2nav.eval.p120_hero_video', 'render',
                        '--trace-dir', str(tdir), '--out', str(a.out),
                        '--title', a.title, '--fps', str(a.fps)], check=True)


if __name__ == '__main__':
    main()

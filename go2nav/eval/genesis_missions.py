"""P120 (docs/dynamic/PLAN.md): full-physics Genesis Go2 round-trip missions aligned 1-to-1 with `eval.kinematic_missions`.

    python -m go2nav.eval.genesis_missions run --out DIR --kind polite|reactive|rude|none --walkers 1
        --horizon 6.4 --terminal walkers --model ring_velocity|lifted:PATH|lifted_mean:PATH [--mazes 10-19] [--workers 6]
    python -m go2nav.eval.genesis_missions summary DIR [DIR ...]

Replaces only the 2-D kinematic robot integration of `eval.kinematic_missions` with the full 500-Hz rigid-body
Unitree Go2 simulation (`sim.session.MissionSession`), the 50-Hz continuous PPO locomotion policy
(`outputs/locomotion/continuous_seed11/model_1499.pt`), real rigid-body contact stops (`PhysicalStop`), and onboard
2-D range scanning (plus optional live 640x480 primary-camera RGB rendering for visual-slot models). Keeps the exact
same maze episodes, seeded moving walkers, `RoundTripMission`, `planning.sampling.Planner`, and P22 frozen rule as
`eval.kinematic_missions`, removing the legacy static-maze exploration/0.45-m-disk harness friction measured in P24.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
import os
from pathlib import Path
import tempfile
import time

import numpy as np

from go2nav.eval.kinematic_missions import ARRIVAL_RADIUS_M, FRAMES, placement_for, span, summary

REPO = Path(__file__).resolve().parents[2]
CONTINUOUS_POLICY = REPO/'outputs/locomotion/continuous_seed11/model_1499.pt'
POLICY_STEPS_PER_FRAME = 5


def _contact_exit(session, exc):
    """Attribute a Genesis `PhysicalStop` to `contact_walker`, `contact_wall`, or `physical_stop`."""
    if str(exc) == 'DISALLOWED_CONTACT' and session.contact_events:
        dis = session.contact_events[-1].get('disallowed_contacts') or []
        objs = [str(r.get('object', '') or r.get('other_object', '') or r) for r in dis]
        if any('obstacle' in o.lower() or 'walker' in o.lower() or 'cyl' in o.lower() for o in objs):
            return 'contact_walker'
        if any('wall' in o.lower() for o in objs):
            return 'contact_wall'
        # Fallback: check proximity to walkers vs walls
        if session.obstacles is not None and session.base_xy is not None:
            wxy = np.array([w.xy for w in session.obstacles.walkers], float)
            if len(wxy) and float(np.linalg.norm(wxy-session.base_xy, axis=1).min()) < .62:
                return 'contact_walker'
        return 'contact_wall'
    return f'stop_{str(exc).lower()}'


def run_genesis_mission(set_name, maze, episode_index, *, walkers, kind, horizon_s, terminal, seed=0, frames=FRAMES,
                        model='ring_velocity', max_speed=None, cells=True, policy_path=CONTINUOUS_POLICY,
                        arrival_radius_m=ARRIVAL_RADIUS_M, render_rgb=False, demo_textures=False):
    """Run one full-physics 500-Hz Genesis Go2 round-trip mission under the P17 sampling planner."""
    import torch
    torch.set_num_threads(int(os.environ.get('GENESIS_TORCH_THREADS', '4')))
    from go2nav.eval.mission import episode_spec
    from go2nav.planning.mission import RoundTripMission
    from go2nav.planning.sampling import Planner
    from go2nav.sim import scene as maze_scene
    from go2nav.sim.dynamics import Dynamics
    from go2nav.sim.kinematic import FRAME_S, Geometry
    from go2nav.sim.session import MissionSession, PhysicalStop, render_primary

    spec, episode = episode_spec(set_name, maze, episode_index)
    maze_scene.init_genesis(episode['simulation_seed'])
    geometry = Geometry(spec)
    placed = placement_for(set_name, maze, episode_index, spec, episode, walkers, kind)
    dynamics = Dynamics(obstacles=placed) if placed else None

    with tempfile.TemporaryDirectory(prefix=f'gen_m{maze}_e{episode_index}_') as tmp:
        render_rgb = render_rgb or str(model).startswith(('lifted_visual', 'ibjepa_visual', 'cmpc_visual', 'sjepa_', 'mmjepa', 'mmrisk', 'mmprob'))
        session = MissionSession(spec, Path(tmp), policy_checkpoint=Path(policy_path), dynamics=dynamics,
                                 demo_textures=demo_textures, safety='continuous', range_sensor=True, noslip=True)
        session.settle(warm_renderer=render_rgb)
        mission = RoundTripMission(episode['beacon_xy_world'], episode['home_se2_world'][:2],
                                   arrival_radius_m=arrival_radius_m, navigation_frames=frames)
        from go2nav.planning.fields import Fields
        if str(model).startswith('pajepa_elm:'):
            from go2nav.planning.pajepa_planner import PoseAlignedJEPAPlanner
            planner = PoseAlignedJEPAPlanner(horizon_s=horizon_s, seed=seed, model=model, max_speed=max_speed)
            eval_fields = Fields(geometry)
            eval_cells = {c: np.asarray(c, float)*geometry.pitch for c in geometry.neighbours}
        elif str(model).startswith(('elm_hjepa:', 'elm_hjepa_nomem:', 'elm_hjepa_zeroact:')):
            from go2nav.planning.elm_hjepa import ELMHJEPAPlanner
            planner = ELMHJEPAPlanner(horizon_s=horizon_s, seed=seed, model=model, max_speed=max_speed)
            eval_fields = Fields(geometry)
            eval_cells = {c: np.asarray(c, float)*geometry.pitch for c in geometry.neighbours}
        elif str(model).startswith(('mapfree_hjepa:', 'mapfree_hjepa_zeroact:')):
            from go2nav.planning.mapfree_hjepa import MapFreeHJEPAPlanner
            planner = MapFreeHJEPAPlanner(horizon_s=horizon_s, seed=seed, model=model, max_speed=max_speed)
            eval_fields = Fields(geometry)
            eval_cells = {c: np.asarray(c, float)*geometry.pitch for c in geometry.neighbours}
        else:
            planner = Planner(geometry, horizon_s=horizon_s, terminal=terminal, seed=seed, model=model,
                              max_speed=max_speed, cells=cells)
            eval_fields = planner.fields
            eval_cells = planner.cells

        requested = np.zeros(3, np.float32)
        queue, plans, spent, chosen = [], 0, 0., {}
        path_m, prev_xy = 0., session.base_xy.copy()
        min_clear, waiting_frames, sealed_s = np.inf, 0, 0.
        exit_, frame, t_wall0 = 'timeout', 0, time.time()
        observes = hasattr(planner.model, 'observe')
        observes_rgb = hasattr(planner.model, 'observe_rgb')
        if observes_rgb:
            render_rgb = True

        try:
            while True:
                xy = session.base_xy.copy()
                yaw = float(session.base_yaw)
                path_m += float(np.linalg.norm(xy-prev_xy))
                prev_xy = xy.copy()

                w_xy = (np.array([w.xy for w in session.obstacles.walkers], float)
                        if session.obstacles is not None else np.zeros((0, 2)))
                if len(w_xy):
                    w_clear = float(geometry.wall_distance(xy[None])[0])
                    d_w = float(np.linalg.norm(w_xy-xy, axis=1).min())-.175-.14
                    min_clear = min(min_clear, d_w, w_clear)
                    if any(getattr(w, 'waiting', False) for w in session.obstacles.walkers):
                        waiting_frames += 1
                else:
                    min_clear = min(min_clear, float(geometry.wall_distance(xy[None])[0]))

                state = mission.advance(xy, frame=frame, requested=requested)
                if state['terminal'] is not None:
                    exit_ = 'round_trip' if state['terminal'] == 'OBSERVED_ROUND_TRIP_CANDIDATE' else 'timeout'
                    break

                # Onboard 2-D range scan (+ optional live RGB camera for visual-slot models)
                st = session._state()
                pos3 = np.asarray(st['pos'], np.float64).reshape(-1, 3)[0]
                wxyz = np.asarray(st['quat_wxyz'], np.float64).reshape(-1, 4)[0]
                heights = list(session.obstacles.heights) if session.obstacles is not None else []
                scan = session.range_sensor.scan(pos3, wxyz, list(w_xy), heights, frame=frame)
                if observes_rgb:
                    rgb, _ = render_primary(session.world.robot, session.world.camera)
                    planner.model.observe_rgb(frame*FRAME_S, rgb, scan, xy, yaw, geometry)
                elif observes:
                    planner.model.observe(frame*FRAME_S, scan, xy, yaw, geometry)

                if state['hold_required']:
                    requested, queue = np.zeros(3, np.float32), []
                else:
                    if not queue:
                        began = time.time()
                        snapshot = dict(
                            xy=xy.copy(), yaw=yaw, executed=session.last_executed[0].copy(),
                            walkers=list(session.obstacles.walkers) if session.obstacles is not None else [],
                            walkers_xy=w_xy.copy(),
                        )
                        tape, info = planner.plan(snapshot, mission.target())
                        spent, plans = spent+time.time()-began, plans+1
                        queue = list(tape)
                        kc = info['chosen'].split('@')[0].split('_wait')[0]
                        kc = 'cell' if kc.startswith('cell') else ('gaussian' if kc.startswith('gaussian') else kc)
                        chosen[kc] = chosen.get(kc, 0)+1
                    requested = np.asarray(queue.pop(0), np.float32)

                if hasattr(planner.model, 'record'):
                    planner.model.record(requested)

                for _ in range(POLICY_STEPS_PER_FRAME):
                    session.step(requested)

                if frame % 10 == 0 and len(w_xy):
                    walk = float(eval_fields.value(eval_fields.with_walkers(mission.target(), w_xy), xy[None])[0])
                    sealed_s = sealed_s+1. if not np.isfinite(walk) else 0.
                frame += 1
        except PhysicalStop as exc:
            exit_ = _contact_exit(session, exc)

        round_trip = exit_ == 'round_trip'
        reachable = None
        if exit_ == 'timeout' and session.obstacles is not None:
            w_xy = np.array([w.xy for w in session.obstacles.walkers], float)
            field = eval_fields.with_walkers(session.base_xy, w_xy)
            reachable = int(sum(np.isfinite(float(eval_fields.value(field, c[None])[0])) for c in eval_cells.values()))

    return dict(
        set=set_name, maze=int(maze), episode=int(episode_index), walkers=int(walkers), kind=kind,
        horizon_s=horizon_s, terminal=terminal, model=model, max_speed=max_speed, cells=cells, exit=exit_,
        round_trip=bool(round_trip),
        beacon=bool(any(a['phase'] == 'OUTBOUND' for a in state['arrivals'])),
        simulated_s=round(frame*FRAME_S, 1), path_m=round(path_m, 2),
        minimum_clearance_m=round(float(min_clear if np.isfinite(min_clear) else 0.), 3),
        waiting_s=round(waiting_frames*FRAME_S, 1), sealed_end_s=sealed_s, reachable_cells=reachable,
        plans=plans, plan_s=round(spent/max(plans, 1), 3), wall_s=round(time.time()-t_wall0, 1), chosen=chosen,
        demo_textures=bool(demo_textures), backend='genesis_500hz_continuous_ppo',
    )


def _job(args):
    out, key, kwargs = args
    target = Path(out)/f'{key[1]:02d}_{key[2]}_{key[3]}.json'
    if target.exists():
        return json.loads(target.read_text())
    row = run_genesis_mission(key[0], key[1], key[2], walkers=key[3], **kwargs)
    partial = target.with_suffix('.tmp')
    partial.write_text(json.dumps(row, indent=1)+'\n')
    partial.rename(target)
    return row


def run(out, *, set_name, mazes, episodes, walkers, kind, horizon_s, terminal, workers=4, seed=0,
        model='ring_velocity', max_speed=None, cells=True, demo_textures=False):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    config = dict(set=set_name, mazes=list(mazes), episodes=list(episodes), walkers=list(walkers), kind=kind,
                  horizon_s=horizon_s, terminal=terminal, seed=seed, model=model, max_speed=max_speed, cells=cells,
                  demo_textures=bool(demo_textures), backend='genesis_500hz_continuous_ppo')
    (out/'config.json').write_text(json.dumps(config, indent=1)+'\n')
    kwargs = dict(kind=kind, horizon_s=horizon_s, terminal=terminal, seed=seed, model=model, max_speed=max_speed,
                  cells=cells, demo_textures=demo_textures)
    jobs = [(str(out), (set_name, m, e, n), kwargs) for n in walkers for m in mazes for e in episodes]
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context('spawn'), max_tasks_per_child=1) as pool:
        rows = list(pool.map(_job, jobs))
    report = dict(config=config, summary=summary(rows))
    (out/'summary.json').write_text(json.dumps(report, indent=1)+'\n')
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='command', required=True)
    r = sub.add_parser('run')
    r.add_argument('--out', required=True, type=Path)
    r.add_argument('--set', default='validation')
    r.add_argument('--mazes', type=span, default=span('10-19'))
    r.add_argument('--episodes', type=int, nargs='+', default=[0, 1])
    r.add_argument('--walkers', type=int, nargs='+', required=True)
    r.add_argument('--kind', choices=('rude', 'polite', 'reactive', 'none'), required=True)
    r.add_argument('--horizon', type=float, default=6.4)
    r.add_argument('--terminal', choices=('static', 'walkers'), default='walkers')
    r.add_argument('--workers', type=int, default=6)
    r.add_argument('--seed', type=int, default=0)
    r.add_argument('--model', default='ring_velocity')
    r.add_argument('--max-speed', type=float)
    r.add_argument('--no-cells', action='store_true')
    r.add_argument('--demo-textures', action='store_true',
                   help='Render live Bricks097 walls + WoodFloor043 parquet inside Genesis for the onboard RGB camera.')
    s = sub.add_parser('summary')
    s.add_argument('folders', type=Path, nargs='+')
    a = p.parse_args()
    if a.command == 'summary':
        for folder in a.folders:
            rows = [json.loads(f.read_text()) for f in sorted(folder.glob('[0-9]*_*.json'))]
            print(folder.name, json.dumps(summary(rows)['all']))
        return
    report = run(a.out, set_name=a.set, mazes=a.mazes, episodes=a.episodes, walkers=a.walkers, kind=a.kind,
                 horizon_s=a.horizon, terminal=a.terminal, workers=a.workers, seed=a.seed, model=a.model,
                 max_speed=a.max_speed, cells=not a.no_cells, demo_textures=a.demo_textures)
    print(json.dumps(report['summary'], indent=1))


if __name__ == '__main__':
    main()

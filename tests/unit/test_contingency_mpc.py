"""Unit tests for 2-Stage Contingency / Branch MPC (`go2nav.planning.contingency`)."""
import math
import os

import numpy as np

from go2nav.eval.mission import episode_spec
from go2nav.locomotion.safety import BLOCKS
from go2nav.planning.contingency import _build_recourses, _prefix_executed, contingency_costs
from go2nav.planning.ib_jepa_planner import _expand_laplace_quadrature
from go2nav.planning.sampling import FRAME_S, Planner, integrate
from go2nav.sim.kinematic import World


def _setup_planner(maze=11):
    os.environ['GO2NAV_EXACT'] = '1'
    os.environ['GO2NAV_RECOVER'] = '1'
    os.environ['GO2NAV_WALKER_PRICE'] = '300'
    os.environ['GO2NAV_W_STILL'] = '0'
    spec, ep = episode_spec('validation', maze, 0)
    world = World(spec, ep['home_se2_world'], [])
    planner = Planner(world.geometry, horizon_s=6.4, terminal='walkers', seed=0, model='frozen')
    return world, ep, planner


def test_contingency_exact_equivalence_without_bailouts():
    """With `include_bailouts=False`, `contingency_costs` matches `expected_costs` on 1-walker scenes."""
    world, ep, planner = _setup_planner(maze=11)
    snap = world.snapshot()
    target = np.asarray(ep['beacon_xy_world'], float)
    requested, _ = planner.proposals(snap, target)
    xy, yaw = integrate(snap, requested)
    walls = planner.fields.wall_clearance(
        __import__('go2nav.sim.kinematic', fromlist=['body_points']).body_points(xy, yaw)
    ).min(-1)
    k_n, frames = xy.shape[:2]

    # Build a synthetic 1-walker 3-mode prediction (Mode 0 = static ahead, Modes 1-2 = shifted aside)
    w0 = snap['xy'] + np.array([1.2 * math.cos(snap['yaw']), 1.2 * math.sin(snap['yaw'])])
    frames_m = np.zeros((k_n, frames, 3, 2), dtype=np.float64)
    frames_m[:, :, 0] = w0[None, None]
    frames_m[:, :, 1] = w0[None, None] + np.array([0.0, 0.8])[None, None]
    frames_m[:, :, 2] = w0[None, None] + np.array([0.0, -0.8])[None, None]
    sig_frames = np.linspace(0.0, 0.25, frames)[None, :, None].repeat(k_n, 0).repeat(3, 2)
    post_pi = np.array([0.4, 0.35, 0.25], dtype=np.float64)
    qscale = math.sqrt(2.0)  # c = 2.0

    q_trajs, q_w = _expand_laplace_quadrature(frames_m, sig_frames, post_pi, xy, qscale, world.geometry)
    weights = np.broadcast_to(q_w[None], (k_n, len(q_w)))
    groups = np.zeros(len(q_w), dtype=np.int32)
    # Match terminal='static' to isolate pure survival/time/clearance/discard equivalence
    planner.terminal = 'static'
    ol_tot, ol_terms = planner.expected_costs(snap, target, xy, yaw, walls, q_trajs, weights, groups)
    info = dict(
        tb=8, frames_m=[frames_m], sig_frames=[sig_frames], post_pi=[post_pi],
        quad_scale=qscale, quad_tau_s=None, near=np.ones((1, k_n), dtype=bool),
    )
    c_tot, c_terms = contingency_costs(
        planner, snap, target, requested, xy, yaw, walls, q_trajs, weights, groups, info,
        include_bailouts=False,
    )
    np.testing.assert_allclose(c_tot, ol_tot, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(c_terms['clean'], ol_terms['clean'], rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(c_terms['time'], ol_terms['time'], rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(c_terms['clearance'], ol_terms['clearance'], rtol=1e-9, atol=1e-9)


def test_contingency_upper_bound_and_kinematic_continuity():
    """With bailouts enabled, CMPC cost is <= open-loop cost and all recourses obey `BLOCKS['continuous']`."""
    world, ep, planner = _setup_planner(maze=11)
    snap = world.snapshot()
    target = np.asarray(ep['beacon_xy_world'], float)
    requested, _ = planner.proposals(snap, target)
    xy, yaw = integrate(snap, requested)
    from go2nav.sim import kinematic as kin
    walls = planner.fields.wall_clearance(kin.body_points(xy, yaw)).min(-1)
    k_n, frames = xy.shape[:2]

    # Verify kinematic continuity of generated bailout recourses
    tb = 8
    exec_tb = _prefix_executed(snap, requested, tb)
    xy_all, yaw_all, _ = _build_recourses(planner, snap, xy, yaw, walls, exec_tb, tb, include_bailouts=True)
    assert xy_all.shape[1] >= 4  # continue + hold + rev_short + rev_full (+ cells)
    # Exact prefix match on [0, tb)
    np.testing.assert_allclose(xy_all[:, :, :tb], np.broadcast_to(xy[:, None, :tb], xy_all[:, :, :tb].shape), atol=1e-12)
    # Velocity magnitude on every suffix step must stay within physical robot speed bounds (+ tiny eps)
    lower, upper, _ = BLOCKS['continuous']
    max_v = float(max(abs(lower[0]), abs(upper[0])) + max(abs(lower[1]), abs(upper[1]))) + 1e-6
    step_dist = np.linalg.norm(np.diff(xy_all, axis=2), axis=-1) / FRAME_S
    assert float(step_dist.max()) <= max_v + 1e-3

    # Verify J_CMPC <= J_OL for every trunk when terminal='static'
    w0 = snap['xy'] + np.array([1.0 * math.cos(snap['yaw']), 1.0 * math.sin(snap['yaw'])])
    frames_m = np.zeros((k_n, frames, 3, 2), dtype=np.float64)
    frames_m[:, :, 0] = w0[None, None]
    frames_m[:, :, 1] = w0[None, None] + np.array([0.0, 1.0])[None, None]
    frames_m[:, :, 2] = w0[None, None] + np.array([0.0, -1.0])[None, None]
    sig_frames = np.linspace(0.0, 0.25, frames)[None, :, None].repeat(k_n, 0).repeat(3, 2)
    post_pi = np.array([0.5, 0.25, 0.25], dtype=np.float64)
    qscale = math.sqrt(2.0)
    q_trajs, q_w = _expand_laplace_quadrature(frames_m, sig_frames, post_pi, xy, qscale, world.geometry)
    weights = np.broadcast_to(q_w[None], (k_n, len(q_w)))
    groups = np.zeros(len(q_w), dtype=np.int32)
    planner.terminal = 'static'
    ol_tot, _ = planner.expected_costs(snap, target, xy, yaw, walls, q_trajs, weights, groups)
    info = dict(
        tb=tb, frames_m=[frames_m], sig_frames=[sig_frames], post_pi=[post_pi],
        quad_scale=qscale, quad_tau_s=None, near=np.ones((1, k_n), dtype=bool),
    )
    c_tot, _ = contingency_costs(
        planner, snap, target, requested, xy, yaw, walls, q_trajs, weights, groups, info,
        include_bailouts=True,
    )
    assert np.all(c_tot <= ol_tot + 1e-6)
    # At least one trunk strictly improves via contingency bailout
    assert float((ol_tot - c_tot).max()) > 10.0

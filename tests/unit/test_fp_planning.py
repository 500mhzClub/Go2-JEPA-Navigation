"""P114: the first-person planning harness's geometry and loop: the lift back to the world inverts the camera's
projection, the drive path is the robot's odometry, the size calibration, and the truth forecaster plans to the goal."""
import numpy as np

from go2nav.eval import fp_planning as fpp
from go2nav.sim import first_person as fp


def test_lift_inverts_the_projection():
    rng = np.random.default_rng(0)
    agent, heading = rng.uniform(10, 50, (5, 2)), rng.uniform(-np.pi, np.pi, 5)
    pts = agent[:, None]+rng.uniform(5, 20, (5, 3, 1))*np.stack((np.cos(heading[:, None]+rng.uniform(-.5, .5, (5, 3))),
                                                                  np.sin(heading[:, None]+rng.uniform(-.5, .5, (5, 3)))), -1)
    pts = pts.reshape(5, 3, 2)
    _, _, column = fp.project(agent, heading, pts)
    back = fpp.lift(agent[:, None], heading[:, None], column, np.linalg.norm(pts-agent[:, None], axis=-1))
    assert np.allclose(back, pts, atol=1e-6)


def test_drive_path_is_the_robot_s_odometry():
    rng = np.random.default_rng(1)
    agent, heading = rng.uniform(20, 40, (3, 2)), rng.uniform(-1, 1, 3)
    tapes = np.clip(rng.normal(size=(3, 2, 5, 3))*fpp.SPAN, -fpp.SPAN, fpp.SPAN)
    pos, head = fpp.drive_path(agent, heading, tapes)
    xy, hd = agent[:, None].repeat(2, 1).reshape(6, 2).copy(), np.repeat(heading, 2)
    for k in range(5):
        step, _, hd = fp.drive(tapes[:, :, k].reshape(6, 3), hd)
        xy = np.clip(xy+step, fpp.LOW, fpp.HIGH)
    assert np.allclose(pos[:, :, -1].reshape(6, 2), xy) and np.allclose(head[:, :, -1].reshape(6), hd)


def test_size_calibration_is_monotone():
    d = fpp.distance_of(np.array([4., 6., 8.]))
    assert np.all(np.diff(d) < 0) and 3 < d[-1] < d[0] < 100


def test_truth_plans_to_the_goal():
    state, goal, bars, heading, specks = fpp.tasks(0, 4)
    forecast = fpp.truth_forecaster(state)
    moment = dict(agent=state.agent.copy(), heading=heading.copy())
    a = fpp.plan(forecast, moment, goal, np.random.default_rng(0))
    assert a.shape == (4, 3) and np.all(np.abs(a) <= fpp.SPAN+1e-9)
    assert np.all(a[:, 0] > 0)                                   # heading for the goal straight ahead: forward


def test_executed_matches_the_drive():
    rng = np.random.default_rng(2)
    tapes = np.clip(rng.normal(size=(6, 3))*fpp.SPAN, -fpp.SPAN, fpp.SPAN)
    _, done, _ = fp.drive(tapes, np.zeros(6))
    assert np.allclose(fpp.executed(tapes), done)

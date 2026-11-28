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


def test_jepa_and_slots_cv_forecasters_shapes_and_mean():
    import torch
    from go2nav.models.slot_world import SlotWorldConfig, SlotWorldModel

    class FakePerceiver:
        def last(self, k):
            return torch.zeros(2, k, 4, 8), torch.full((2, k, 4, 2), 32.), torch.full((2, k, 4), 100.)

        def obstacles(self):
            return np.array([[True, False, True, False], [False, True, False, False]])

    per = FakePerceiver()
    poses = [(np.full((2, 2), 20.), np.zeros(2)), (np.full((2, 2), 21.), np.zeros(2))]
    moment = dict(agent=np.full((2, 2), 21.), heading=np.zeros(2))
    tapes = np.zeros((2, 5, 4, 3))
    tapes[:, 1:, :, 0] = 2.
    tapes[:, 2:, :, 2] = .1
    a_cv, o_cv = fpp.slots_cv_forecaster(per, poses)(moment, tapes)
    assert a_cv.shape == (2, 5, 4, 2) and o_cv.shape == (2, 5, 4, 4, 2)
    assert np.all(o_cv[0, :, :, 1] == fpp.FAR)

    model = SlotWorldModel(SlotWorldConfig(slot_dim=9, slots=4, raw_slots=True, loss='l1', relative=True,
                                           position_fourier=True, slot_identity=True, step_scale=True, action_dim=3,
                                           history=3, size_channel=True)).eval()
    a_j, o_j = fpp.jepa_forecaster(per, model, torch.device('cpu'), [np.zeros((2, 3))], mean=False)(moment, tapes)
    a_m, o_m = fpp.jepa_forecaster(per, model, torch.device('cpu'), [np.zeros((2, 3))], mean=True)(moment, tapes)
    assert a_j.shape == (2, 5, 4, 2) and o_j.shape == (2, 5, 4, 4, 2)
    assert np.allclose(a_j, a_m) and np.allclose(o_m[:, 0], o_m[:, 1])
    assert np.all(o_j[0, :, :, 1] == fpp.FAR)

    from go2nav.models.lifted_world import LiftedWorldConfig, LiftedWorldModel
    lifted = LiftedWorldModel(LiftedWorldConfig(slot_dim=8, slots=4, history=3, latent=32, depth=2, mlp=64)).eval()
    torch.nn.init.normal_(lifted.interaction[-1].weight, std=.1)
    a_l, o_l = fpp.lifted_jepa_forecaster(per, lifted, torch.device('cpu'), poses, mean=False)(moment, tapes)
    a_lm, o_lm = fpp.lifted_jepa_forecaster(per, lifted, torch.device('cpu'), poses, mean=True)(moment, tapes)
    assert a_l.shape == (2, 5, 4, 2) and o_l.shape == (2, 5, 4, 4, 2)
    assert np.allclose(a_l, a_lm) and np.allclose(o_lm[:, 0], o_lm[:, 1])
    assert np.all(o_l[0, :, :, 1] == fpp.FAR)


def test_active_mask_preserves_exact_plan_parity():
    import torch
    from go2nav.models.lifted_world import LiftedWorldConfig, LiftedWorldModel

    state, goal, _, heading, _ = fpp.tasks(0, 4, seed_tag=116)
    moment = dict(agent=state.agent.copy(), heading=heading.copy())
    active = np.array([True, False, True, False])
    a_all = fpp.plan(fpp.truth_forecaster(state), moment, goal, np.random.default_rng(7))
    a_sub = fpp.plan(fpp.truth_forecaster(state), moment, goal, np.random.default_rng(7), active=active)
    assert np.allclose(a_all[active], a_sub[active]) and np.all(a_sub[~active] == 0.)

    class FakePerceiver:
        def last(self, k):
            g = torch.Generator().manual_seed(0)
            return torch.randn(4, k, 4, 8, generator=g), torch.full((4, k, 4, 2), 32.), torch.full((4, k, 4), 100.)

        def obstacles(self):
            return np.ones((4, 4), bool)

    per = FakePerceiver()
    poses = [(state.agent.copy(), heading.copy()), (state.agent.copy(), heading.copy())]
    lifted = LiftedWorldModel(LiftedWorldConfig(slot_dim=8, slots=4, history=3, latent=32, depth=2, mlp=64)).eval()
    fc = fpp.lifted_jepa_forecaster(per, lifted, torch.device('cpu'), poses)
    l_all = fpp.plan(fc, moment, goal, np.random.default_rng(9))
    l_sub = fpp.plan(fc, moment, goal, np.random.default_rng(9), active=active)
    assert np.allclose(l_all[active], l_sub[active], atol=1e-6) and np.all(l_sub[~active] == 0.)

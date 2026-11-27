"""P97: the first-person toy's commands, projection and frames (`go2nav.sim.first_person`)."""
import math

import numpy as np
import pytest
import torch

from go2nav.sim import first_person as fp
from go2nav.sim.balls import RADIUS, SIZE
from go2nav.sim.reactive_balls import PARK

AGENT = np.array([[20., 32.]])
NO_BARS, NO_SPECKS = np.zeros((1, 0, 4)), np.zeros((1, 0, 2))


def scene(*obstacles, heading=0., bars=NO_BARS, specks=NO_SPECKS, agent=AGENT):
    k = max(len(obstacles), 1)
    obstacle = np.full((1, k, 2), PARK)
    active = np.zeros((1, k), bool)
    for i, o in enumerate(obstacles):
        obstacle[0, i], active[0, i] = o, True
    return fp.render(agent, np.array([heading]), obstacle, active, bars, specks, labels=True)


def ahead(distance, bearing=0., heading=0.):
    a = heading+bearing
    return AGENT[0]+distance*np.array((math.cos(a), math.sin(a)))


def test_commands_turn_back_into_the_world_steps():
    rng = np.random.default_rng(0)
    steps = rng.uniform(-3, 3, (5, 40, 2))
    steps[:, 10:14] = 0.                                                     # standing still
    command, heading = fp.commands(steps, rng.uniform(-np.pi, np.pi, 5))
    assert command.shape == (5, 40, 3) and heading.shape == (5, 41)
    assert np.allclose(fp.world_steps(command, heading[:, :-1]), steps)
    assert np.abs(command[..., 2]).max() <= fp.TURN+1e-12
    assert not command[:, 10:14, 2].any()                                    # still: no turn
    half, later = fp.commands(steps[:, :20], heading[:, 0]), fp.commands(steps[:, 20:], heading[:, 20])
    assert np.allclose(np.concatenate((half[0], later[0]), 1), command)      # a branch from frame 20 continues exactly


def test_the_robot_turns_to_face_a_steady_step():
    command, heading = fp.commands(np.tile([[0., 2.]], (1, 12, 1)), np.array([0.]))
    assert abs(heading[0, -1]-math.pi/2) < 1e-9                              # facing +y after 5 turns of 20 degrees
    assert np.allclose(command[0, -1], (2., 0., 0.))                         # then straight ahead


def test_an_obstacle_straight_ahead_is_centred_with_its_size_from_its_distance():
    image, lab = scene(ahead(20.))
    column, row = lab['centroid'][0, 0]
    assert abs(column-SIZE/2) < .05 and abs(row-fp.CY) < .1                  # the camera is at half its height
    half = fp.F*math.tan(math.asin(RADIUS/20.))                              # the silhouette's half width, in columns
    bright = (image[0, int(fp.CY)].astype(int).sum(-1) > 300).nonzero()[0]
    assert abs((bright.max()-bright.min()+1)-2*half) <= 1.5
    near = 20.-RADIUS                                                        # its nearest surface sets its rows
    rows = (image[0, :, SIZE//2].astype(int).sum(-1) > 300).nonzero()[0]
    assert abs(rows.min()-(fp.CY-fp.F*fp.H_CAM/near)) <= 1 and abs(rows.max()+1-(fp.CY+fp.F*fp.H_CAM/near)) <= 1


def test_an_obstacle_to_the_right_lands_at_its_bearing_and_the_heading_turns_it():
    for heading in (0., 1.3, -2.):
        _, lab = scene(ahead(25., math.radians(20.), heading), heading=heading)
        column = lab['centroid'][0, 0, 0]
        b, a = math.radians(20.), math.asin(RADIUS/25.)                      # the silhouette spans bearings b -+ a
        assert abs(column-(SIZE/2+fp.F*(math.tan(b+a)+math.tan(b-a))/2)) < .3
        assert lab['area'][0, 0] > 0 and abs(lab['area'][0, 0]/lab['alone'][0, 0]-1) < .25


def test_out_of_view_and_behind_are_not_drawn():
    for bearing in (60., -60., 180.):
        image, lab = scene(ahead(20., math.radians(bearing)))
        assert lab['area'][0, 0] == 0 and np.isnan(lab['centroid'][0, 0]).all()
        assert (image == scene()[0]).all()


def test_half_out_of_view_is_cut_at_the_edge():
    edge = fp.FOV/2
    _, lab = scene(ahead(20., edge))
    assert 0 < lab['area'][0, 0] < .75*lab['alone'][0, 0]
    assert lab['centroid'][0, 0, 0] > SIZE-6


def test_the_nearer_obstacle_hides_the_farther():
    _, lab = scene(ahead(12.), ahead(30.))
    assert lab['area'][0, 0] > 0 and lab['area'][0, 1] == 0
    _, lab = scene(ahead(12.), ahead(30., math.radians(12.)))                # beside it: partly hidden
    assert 0 < lab['area'][0, 1] < lab['alone'][0, 1]


def test_a_bar_hides_what_is_behind_it_and_not_when_the_camera_is_inside_it():
    bar = np.array([[[27., 26., 29., 38.]]])                                 # a low wall 7 px ahead, across the view
    _, lab = scene(ahead(25.), bars=bar)
    assert lab['area'][0, 0] < .2*lab['alone'][0, 0]                         # only its top shows over the wall
    inside = np.array([[[15., 26., 25., 38.]]])
    _, lab = scene(ahead(25.), bars=inside)
    assert abs(lab['area'][0, 0]/lab['alone'][0, 0]-1) < .25


def test_the_far_wall_and_the_floor():
    image, _ = scene()                                                       # facing +x: the wall 44 px ahead
    centre = image[0, :, SIZE//2].astype(float)
    top, bottom = fp.CY-fp.F*(fp.H_WALL-fp.H_CAM)/44., fp.CY+fp.F*fp.H_CAM/44.
    wall = centre[int(math.ceil(top)):int(bottom)]
    assert (np.abs(wall-centre[int(fp.CY)]).max(0) < 40).all() and wall.mean() > fp.FLOOR.mean()+30
    floor = centre[int(bottom)+2:]                                           # bare floor below the wall's base,
    assert (floor <= np.maximum(fp.FLOOR, fp.SKY)+1).all()                   # fading towards the sky with distance
    assert np.abs(centre[-8:]-fp.FLOOR).max() <= 1                           # and its own colour near the robot


def test_a_turn_in_place_moves_the_view_sideways():
    rng = np.random.default_rng(1)
    specks = rng.uniform(0, SIZE, (1, 300, 2))
    delta = math.atan(4/fp.F)                                                # 4 columns at the centre
    base, _ = scene(specks=specks)
    turned, _ = scene(specks=specks, heading=delta)                          # +: a turn to the right (y is down)
    a, b = base[0, :, 20:40].astype(float), turned[0, :, 16:36].astype(float)
    shifted, still = np.abs(a-b).mean(), np.abs(a-turned[0, :, 20:40].astype(float)).mean()
    assert shifted < .35*still


def test_the_labels_follow_the_frames_on_a_random_scene():
    rng = np.random.default_rng(2)
    agent = rng.uniform(8, 56, (64, 2))
    obstacle = rng.uniform(3, 61, (64, 3, 2))
    image, lab = fp.render(agent, rng.uniform(-np.pi, np.pi, 64), obstacle, np.ones((64, 3), bool), NO_BARS.repeat(64, 0),
                           rng.uniform(0, SIZE, (64, 40, 2)), labels=True)
    assert image.shape == (64, SIZE, SIZE, 3) and image.dtype == np.uint8
    shown = lab['area'] > 0
    assert shown.any() and np.isfinite(lab['centroid'][shown]).all() and np.isnan(lab['centroid'][~shown]).all()
    assert (lab['centroid'][shown] >= 0).all() and (lab['centroid'][shown] <= SIZE).all()


def test_striped_obstacles_alternate_across_the_silhouette_and_plain_is_unchanged():
    o = np.array([[ahead(10.)]]).reshape(1, 1, 2)
    args = (AGENT, np.array([0.]), o, np.ones((1, 1), bool), NO_BARS, NO_SPECKS)
    plain, striped = fp.render(*args), fp.render(*args, stripes=8)
    assert (fp.render(*args, stripes=0) == plain).all()
    row = striped[0, int(fp.CY)].astype(float).sum(-1)
    inside = row[SIZE//2-11:SIZE//2+11]                                      # the silhouette's half width is 12.4
    steps = np.abs(np.diff(inside))
    assert (steps > 60).sum() >= 3                                           # the stripe edges at 135, 180, 225 deg
    assert (striped[0, int(fp.CY)] <= plain[0, int(fp.CY)]).all()            # stripes only darken
    assert (striped[0, :, :5] == plain[0, :, :5]).all()                      # nothing else changes


def test_a_larger_image_is_the_same_camera_with_its_labels_in_64_px_units():
    o = np.array([[ahead(15., math.radians(10.))]]).reshape(1, 1, 2)
    args = (AGENT, np.array([0.]), o, np.ones((1, 1), bool), NO_BARS, NO_SPECKS)
    small, ls = fp.render(*args, labels=True)
    big, lb = fp.render(*args, labels=True, image=224, supersample=(2, 2), grid=16)
    assert big.shape == (1, 224, 224, 3)
    assert np.allclose(ls['centroid'], lb['centroid'], atol=.15)                # the same place, in 64-px units
    assert abs(lb['area'][0, 0]/ls['area'][0, 0]-1) < .03
    down = big[0].reshape(64, 224//64, 64, 224//64, 3) if 224 % 64 == 0 else None
    cover = lb['cover'][0, 0]                                                    # (16, 16): share of each 14-px patch
    assert cover.shape == (16, 16) and 0 <= cover.min() and cover.max() <= 1
    assert abs(cover.sum()*(224/16)**2*(64/224)**2-lb['area'][0, 0]) < .02*lb['area'][0, 0]


def test_episodes_are_p33s_world_driven_by_body_frame_commands():
    from go2nav.sim import reactive_balls as world
    ep, br = fp.episodes(np.random.default_rng(4), 6, 40, moments=2)
    assert ep['actions'].shape == (6, 39, 3) and ep['heading'].shape == (6, 40) and ep['obstacle'].shape == (6, 40, 3, 2)
    assert np.allclose(fp.world_steps(ep['actions'].astype(np.float64), ep['heading'][:, :-1].astype(np.float64)),
                       ep['steps'], atol=1e-4)                               # the commands as executed give the steps
    assert np.linalg.norm(ep['steps'], axis=-1).max() <= 3+1e-5 and np.abs(ep['actions'][..., 2]).max() <= fp.TURN+1e-6
    assert np.allclose(fp.wrap(ep['heading'][:, :-1]+ep['actions'][..., 2]), ep['heading'][:, 1:], atol=1e-5)
    rng = np.random.default_rng(4)                                           # the world's own dynamics, replayed
    state = world.reset(rng, 6, 3)
    fp.Interactive(rng, 6)
    world.harden(rng, state, (1, 3))
    for t in range(39):
        state = world.step(state, ep['steps'][:, t].astype(np.float64))
    assert np.allclose(state.agent, ep['agent'][:, -1], atol=1e-3) and np.allclose(state.obstacle, ep['obstacle'][:, -1], atol=1e-3)
    assert br['commands'].shape == (6, 2, 4, 16, 3) and br['heading'].shape == (6, 2, 4, 17)
    t0 = br['t0'].astype(int)
    assert np.allclose(br['heading'][..., 0], ep['heading'][np.arange(6)[:, None], t0][..., None])


def test_the_chasing_robot_turns_to_face_its_target_and_walks_at_it():
    from go2nav.sim import reactive_balls as world
    state = world.reset(np.random.default_rng(5), 1, 3)
    state.active = np.array([[True, False, False]])
    state.agent, state.obstacle = np.array([[20., 20.]]), np.array([[[40., 40.], [0, 0], [0, 0]]])
    policy = fp.Interactive(np.random.default_rng(5), 1)
    policy.left[:], policy.chase[:], policy.target[:] = 10, True, 0
    policy.speed[:] = 2.
    heading = np.array([-math.pi/2])                                         # facing away, the target at +45 degrees
    for _ in range(12):
        step, done, heading = fp.drive(policy(state, heading), heading)
    assert abs(fp.wrap(heading[0]-math.pi/4)) < math.radians(5)
    assert done[0, 0] > 1.


def test_a_wandering_robot_does_not_press_into_a_wall():
    from go2nav.sim import reactive_balls as world
    state = world.reset(np.random.default_rng(6), 1, 3)
    state.active = np.array([[True, False, False]])
    state.agent = np.array([[56., 20.]])                                    # 8 px from the wall at x = 64, facing it
    policy = fp.Interactive(np.random.default_rng(6), 1)
    policy.left[:], policy.chase[:], policy.hold[:] = 10, False, 10
    policy.wander[:] = (3., 0., 0.)
    command = policy(state, np.array([0.]))
    assert command[0, 0] <= 1. and command[0, 2] > 0                         # slows, and turns towards the middle (+y)
    assert abs(fp.wall_ahead(np.array([[56., 20.]]), np.array([0.]))[0]-8.) < 1e-9



def coverage_run(steps=400, batch=64, seed=3):
    from go2nav.sim import reactive_balls as world
    rng = np.random.default_rng(seed)
    state, policy = world.reset(rng, batch, 3), fp.Coverage(rng, batch)
    world.harden(rng, state, (1, 3))
    heading, commands, sources = rng.uniform(-np.pi, np.pi, batch), [], []
    for _ in range(steps):
        sources.append(policy.source.copy())
        step, executed, heading = fp.drive(policy(state, heading), heading)   # the commands as executed (and recorded)
        commands.append(executed)
        state = world.step(state, step)
    return np.stack(commands, 1), np.stack(sources, 1)


def test_coverage_commands_stay_in_range_and_the_mix_holds():
    c, source = coverage_run()
    assert np.all(np.linalg.norm(c[..., :2], axis=-1) <= 3.+1e-6) and np.all(np.abs(c[..., 2]) <= fp.TURN+1e-9)
    share = np.bincount(source.ravel(), minlength=4)/source.size
    assert np.all(np.abs(share-np.array(fp.Coverage.MIX)) < .05)
    switches = (np.diff(source, axis=1) != 0).sum(1)
    assert switches.mean() > 400/16*.5                                        # sources change within an episode


def test_coverage_reaches_what_the_chase_never_does():
    c, _ = coverage_run()
    a = c.reshape(-1, 3)
    assert np.mean(np.abs(a).max(1) < .05) > .03                              # standing still
    assert np.mean(np.abs(a[:, 1]) > 1.) > .05                                # sidesteps
    assert np.mean(a[:, 0] < -1.) > .01                                       # reversing


def test_coverage_is_deterministic():
    a, s = coverage_run(steps=50, seed=9)
    b, t = coverage_run(steps=50, seed=9)
    assert np.array_equal(a, b) and np.array_equal(s, t)


def test_coverage_does_not_walk_into_a_wall_outside_the_chase():
    from go2nav.sim import reactive_balls as world
    state = world.reset(np.random.default_rng(6), 1, 3)
    state.active = np.array([[True, False, False]])
    state.agent = np.array([[60., 20.]])                                    # 4 px from the wall at x = 64, facing it
    policy = fp.Coverage(np.random.default_rng(6), 1)
    policy.left[:], policy.source[:], policy.primitive[:] = 10, 2, (3., 0., 0.)   # a full-forward primitive, held
    command = policy(state, np.array([0.]))
    assert command[0, 0] <= 0.


def test_command_towards_is_one_step_of_commands():
    rng = np.random.default_rng(4)
    steps, heading = rng.uniform(-3, 3, (5, 6, 2)), rng.uniform(-np.pi, np.pi, 5)
    c, h = fp.commands(steps, heading)
    for i in range(6):
        np.testing.assert_allclose(fp.command_towards(steps[:, i], h[:, i]), c[:, i])

@pytest.mark.skipif(not torch.cuda.is_available(), reason='no GPU')
def test_the_gpu_renders_what_the_cpu_does():
    rng = np.random.default_rng(3)
    args = (rng.uniform(8, 56, (32, 2)), rng.uniform(-np.pi, np.pi, 32), rng.uniform(3, 61, (32, 3, 2)),
            np.ones((32, 3), bool), np.zeros((32, 0, 4)), rng.uniform(0, SIZE, (32, 40, 2)))
    (a, la), (b, lb) = fp.render(*args, labels=True), fp.render(*args, device='cuda', labels=True)
    assert np.abs(a.astype(int)-b).max() <= 1
    assert np.allclose(np.nan_to_num(la['centroid']), np.nan_to_num(lb['centroid']), atol=1e-2)

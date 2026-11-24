import numpy as np

from go2nav.eval.slot_planning import marginal_forecaster
from go2nav.eval.toy_planning import truth_forecaster
from go2nav.sim import reactive_balls as world


def _state():
    state = world.reset(np.random.default_rng(0), 2)
    state.active = np.ones((2, world.K), bool)          # as `hard_tasks` sets it
    state.kind[:] = world.YIELDING
    return state


def test_marginal_equals_truth_when_no_obstacle_comes_within_reach():
    state = _state()
    state.agent[:] = (4., 4.)
    state.obstacle[:] = np.array([(44., 44.), (52., 40.), (40., 54.)])
    state.cruise[:] = 0.
    tapes = np.zeros((2, 3, 5, 2))
    m_agent, m_obst = marginal_forecaster([state])(None, tapes)
    t_agent, t_obst = truth_forecaster([state])(None, tapes)
    assert np.allclose(m_agent, t_agent) and np.allclose(m_obst, t_obst)


def test_marginal_averages_the_three_kinds_and_leaves_the_task_alone():
    state = _state()
    state.agent[:] = (30., 32.)
    state.obstacle[:, 0] = (36., 32.)                    # within reach: the kinds differ here
    tapes = np.random.default_rng(1).uniform(-2, 2, (2, 4, 6, 2))
    _, m_obst = marginal_forecaster([state])(None, tapes)
    runs = []
    for kind in (world.INDIFFERENT, world.YIELDING, world.PAUSING):
        s = state.take(np.arange(2))
        s.kind[:] = kind
        runs.append(truth_forecaster([s])(None, tapes)[1])
    assert np.allclose(m_obst, np.mean(runs, 0))
    assert not np.allclose(m_obst, runs[1])              # not the yielding truth alone
    assert (state.kind == world.YIELDING).all()          # the task's own kinds untouched

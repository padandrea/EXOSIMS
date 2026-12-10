"""Static LIFE SLSQP dispatch regression tests."""
from types import SimpleNamespace
import astropy.units as u
import numpy as np
from EXOSIMS.util import LIFEScheduling as scheduling
from EXOSIMS.SurveySimulation.LIFESurveySimulation import LIFESurveySimulation


def test_slsqp_maximum_reward_not_rate():
    actions = [(0, 1., 1.5, .8), (1, .1, .6, .4)]
    assert actions[0][3] / actions[0][2] < actions[1][3] / actions[1][2]
    assert scheduling.select_slsqp_target(actions, {"slsqp_random_seed": 42}, set()) == actions[0]
    tiny = (2, (0.5*u.s).to_value(u.day), .5, 10.)
    assert scheduling.select_slsqp_target([tiny, *actions], {"slsqp_random_seed": 42}, set()) == actions[0]
    assert scheduling.select_slsqp_target([tiny], {"slsqp_random_seed": 42}, set()) is None


def test_slsqp_ties_reproducible_independent_of_action_order():
    actions = [(0, .1, .4, .8), (1, .2, .5, .8)]
    config = {"slsqp_random_seed": 42}
    a = scheduling.select_slsqp_target(actions, config, {3, 4})
    assert a in actions
    np.random.seed(1)
    b = scheduling.select_slsqp_target(actions[::-1], config, {4, 3})
    assert a == b


def test_slsqp_chronological_dispatch_uses_new_coverage_for_p():
    sim = LIFESurveySimulation.__new__(LIFESurveySimulation)
    # Star 0 covers two already-covered universes; star 1 covers a new one.
    thresholds = np.array([[.1, .1, np.inf], [np.inf, np.inf, .1]])
    options = [(np.array([.2]), np.array([2.]), np.array([5.])),
               (np.array([.2]), np.array([1.]), np.array([2.5]))]
    cfg = {"policy": "slsqp", "objective": "P", "grid": np.array([0., 1., 2.]),
           "end": 2., "overhead": .2, "multiplier": 1., "cutoff": 1.,
           "next_bad": np.full((2, 3), 3), "options": options,
           "coverage_thresholds": thresholds, "covered": np.array([True, True, False]),
           "slsqp_random_seed": 42}
    sim._life_lookahead_config = cfg
    a = scheduling._life_lookahead_search(sim, 0., frozenset())
    assert a[0] == 1
    assert a[3] == 1/3
    cfg["covered"][:] = True
    assert scheduling._life_lookahead_search(sim, 0., frozenset()) is None
    del cfg["covered"]
    cfg["objective"] = "E"
    assert scheduling._life_lookahead_search(sim, 0., frozenset())[0] == 0


def test_slsqp_configuration_preserves_aligned_p_thresholds():
    mode = {"timeMultiplier": 1.}
    matrices = [np.array([[.1], [np.inf]]), np.array([[np.inf], [.2]])]
    cfg = {"mode": mode, "end": 2., "overhead": .1, "multiplier": 1., "cutoff": 2.,
           "planning_matrices": matrices}
    sim = SimpleNamespace(
        TimeKeeping=SimpleNamespace(currentTimeNorm=0*u.day), starVisits=np.zeros(2),
        TargetList=SimpleNamespace(nStars=2),
        Completeness=SimpleNamespace(get_ppop_detection_statistics=lambda *args: {
            "expected_detections": np.array([.5, .5])}),
        _life_lookahead_config=cfg,
        configure_life_lookahead=lambda **kwargs: None,
        optimize_life_expected_yield=lambda *args, **kwargs: np.array([.1, .2])*u.day,
    )
    scheduling.configure_life_chronological_policy(sim, policy="slsqp", objective="P", random_seed=7,
                                                    slsqp_static_opt_times=True)
    np.testing.assert_array_equal(cfg["coverage_thresholds"], [[.1, np.inf], [np.inf, .2]])
    np.testing.assert_array_equal(cfg["covered"], [False, False])
    assert cfg["slsqp_random_seed"] == 7
    assert cfg["slsqp_static_opt_times"] is True

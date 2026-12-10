"""Dynamic SLSQP regression tests under fixed-reference LIFE planning."""
from types import SimpleNamespace
from unittest.mock import Mock

import astropy.units as u
import numpy as np

from EXOSIMS.util import LIFEScheduling as scheduling
from EXOSIMS.SurveySimulation.LIFESurveySimulation import LIFESurveySimulation


def make_config():
    matrices = [np.array([[.1], [.1], [np.inf]]),
                np.array([[np.inf], [np.inf], [.1]]),
                np.array([[.1], [.1], [.1]])]
    return {"policy": "slsqp", "objective": "E", "slsqp_static_opt_times": False,
            "slsqp_n_bins": 400, "slsqp_random_seed": 42,
            "mode": {}, "grid": np.array([0., 1., 2., 3.]), "end": 3.,
            "overhead": .2, "multiplier": 1., "cutoff": 2.,
            "next_bad": np.array([[4,4,4,4], [4,4,4,4], [0,4,4,4]]),
            "planning_matrices": matrices,
            "planned_allocation": np.array([.3,.3,.3]),
            "slsqp_warm_allocation": np.array([.3,.3,.3]),
            "slsqp_eligible": np.ones(3, dtype=bool)}


def test_slsqp_dynamic_visible_candidates_and_warm_start(monkeypatch):
    cfg = make_config()
    sim = LIFESurveySimulation.__new__(LIFESurveySimulation)
    sim._life_lookahead_config = cfg
    calls = []
    def refine(self, budget, mode, initial, **kwargs):
        calls.append((budget.to_value(u.day), initial.to_value(u.day).copy(), kwargs))
        np.testing.assert_array_equal(kwargs["candidate_indices"], [0,1])
        self._life_slsqp_optimization = {"dynamic": True}
        return np.array([.6,.2,0.])*u.day
    monkeypatch.setattr(scheduling, "refine_life_slsqp", refine)
    # At t=0 star 2 is not visible; preview must not update anything.
    actions = scheduling.slsqp_dynamic_actions(sim, 0., set())
    assert len(actions) == 2
    np.testing.assert_array_equal(cfg["slsqp_warm_allocation"], [.3,.3,.3])
    assert not hasattr(sim, "_life_slsqp_optimization")
    action = scheduling._life_lookahead_search(sim, 0., frozenset())
    assert action[0] == 0 and action[1] == .6
    np.testing.assert_array_equal(cfg["slsqp_warm_allocation"], [.6,.2,.3])
    np.testing.assert_array_equal(cfg["planned_allocation"], [.3,.3,.3])
    assert len(calls) == 2 and calls[0][0] == 3.
    assert sim._life_slsqp_optimization["dynamic"]


def test_slsqp_dynamic_future_preview_keeps_state(monkeypatch):
    cfg = make_config()
    cfg["slsqp_eligible"][:] = [False,False,True]
    sim = LIFESurveySimulation.__new__(LIFESurveySimulation)
    sim._life_lookahead_config = cfg
    def refine(self, budget, mode, initial, **kwargs):
        assert budget.to_value(u.day) == 2.
        np.testing.assert_array_equal(kwargs["candidate_indices"], [2])
        return np.array([0.,0.,.4])*u.day
    monkeypatch.setattr(scheduling, "refine_life_slsqp", refine)
    epoch, actions = sim._life_future_actions(0., frozenset())
    assert epoch == 1. and actions[0][0] == 2
    np.testing.assert_array_equal(cfg["slsqp_warm_allocation"], [.3,.3,.3])
    assert sim._life_future_actions(0., frozenset({2})) == (None, [])


def test_slsqp_dynamic_refines_subset_with_remaining_budget_and_marginal_p(monkeypatch):
    sim = LIFESurveySimulation.__new__(LIFESurveySimulation)
    mode = {"timeMultiplier": 1., "syst": {"ohTime": .1*u.day}}
    sim.TargetList = SimpleNamespace(nStars=3, filter_mode=mode)
    sim.Observatory = SimpleNamespace(settlingTime=.1*u.day)
    sim.OpticalSystem = SimpleNamespace(intCutoff=10*u.day)
    sim.Completeness = Mock()
    sim.initialize_life_slsqp = Mock(side_effect=AssertionError("BILP must not rerun"))
    thresholds = np.array([[.1, np.inf, np.inf], [.1, .2, np.inf], [np.inf,np.inf,.2]])
    def fake_minimize(fun, x0, **kwargs):
        # Warm start is intentionally too expensive after a wait.
        np.testing.assert_allclose(x0, [.6,.6])
        assert len(kwargs["bounds"]) == 2
        assert kwargs["constraints"]["fun"](x0) < 0
        np.testing.assert_allclose(kwargs["constraints"]["fun"](np.array([.25,.25])), .1)
        assert -fun(np.array([.3,.3]))[0] == 2/3
        return SimpleNamespace(success=True, x=np.array([.25,.25]), nit=1, message="test")
    monkeypatch.setattr(scheduling, "minimize", fake_minimize)
    out = scheduling.refine_life_slsqp(sim, 1*u.day, mode, np.array([.6,.6,.6])*u.day,
                objective="P", thresholds=thresholds, candidate_indices=np.array([1,2]),
                covered=np.array([True,False,False]))
    np.testing.assert_allclose(out.to_value(u.day), [0,.25,.25])
    assert not sim._life_slsqp_optimization["warm_start_feasible"]
    sim.initialize_life_slsqp.assert_not_called()


def test_slsqp_dynamic_end_keepout_and_visited(monkeypatch):
    cfg = make_config()
    cfg["next_bad"][0] = [1,1,4,4]  # visible only at first sample
    sim = LIFESurveySimulation.__new__(LIFESurveySimulation)
    sim._life_lookahead_config = cfg
    def refine(self, budget, mode, initial, **kwargs):
        np.testing.assert_array_equal(kwargs["candidate_indices"], [0])
        return np.array([.6,0.,0.])*u.day
    monkeypatch.setattr(scheduling, "refine_life_slsqp", refine)
    assert scheduling.slsqp_dynamic_actions(sim, 0., {1}) == []

"""Regression tests for upstream-style LIFE SLSQP continuous optimization."""
from types import SimpleNamespace
from unittest.mock import Mock
import astropy.units as u
import numpy as np
from EXOSIMS.util import LIFEScheduling as scheduling
from EXOSIMS.SurveySimulation.LIFESurveySimulation import LIFESurveySimulation


def test_slsqp_all_targets_active_overhead_and_upstream_defaults(monkeypatch):
    sim = LIFESurveySimulation.__new__(LIFESurveySimulation)
    mode = {"timeMultiplier": 2., "syst": {"ohTime": .125 * u.day}}
    sim.TargetList = SimpleNamespace(nStars=3, filter_mode=mode)
    sim.OpticalSystem = SimpleNamespace(intCutoff=10 * u.day)
    sim.Observatory = SimpleNamespace(settlingTime=.125 * u.day)
    sim.initialize_life_slsqp = Mock(return_value=np.array([1., 1., 0.]) * u.day)
    sim.Completeness = Mock()
    sim.Completeness._continuous_completeness_config = None
    weights = np.array([1., 2., 10.])

    def statistics(times, TL, indices, mode, *, continuous):
        days = times.to_value(u.day)
        return {"expected_detections": weights[indices] * (1-np.exp(-days)),
                "d_expected_detections_dt": weights[indices] * np.exp(-days) / u.day}
    sim.Completeness.get_ppop_detection_statistics.side_effect = statistics

    def fake_minimize(fun, x0, **kwargs):
        np.testing.assert_array_equal(x0, [1., 1., 0.])
        assert len(kwargs["bounds"]) == 3
        assert kwargs["options"] == {"maxiter": 60, "ftol": 1e-3}
        assert kwargs["method"] == "SLSQP"
        _, gradient = fun(np.array([1., 1., 0.]))
        assert gradient[2] == 0
        assert gradient[0] < 0
        constraint = kwargs["constraints"]["fun"]
        np.testing.assert_allclose(constraint(np.array([1., 1., 0.])), 2.)
        np.testing.assert_allclose(constraint(np.array([2., 0., 0.])), 2.25)
        np.testing.assert_allclose(constraint(np.array([1., 1., 1.])), -.25)
        np.testing.assert_array_equal(kwargs["constraints"]["jac"](x0), [-2., -2., -2.])
        # Verify a feasible optimizer output can include a formerly unselected target.
        return SimpleNamespace(success=True, x=np.array([0., 1., 2.]), nit=1, message="test")
    monkeypatch.setattr(scheduling, "minimize", fake_minimize)
    result = sim.optimize_life_expected_yield(6.5*u.day, mode)
    np.testing.assert_array_equal(result.to_value(u.day), [0., 1., 2.])
    assert sim._life_slsqp_optimization["n_variables"] == 3

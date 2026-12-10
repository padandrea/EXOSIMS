"""Tests of upstream-style LIFE two-stage SLSQP initialization."""
from types import SimpleNamespace
from unittest.mock import Mock

import astropy.units as u
import numpy as np
from scipy.interpolate import PchipInterpolator

from EXOSIMS.Completeness.LIFECompleteness import LIFECompleteness
from EXOSIMS.SurveySimulation.LIFESurveySimulation import LIFESurveySimulation
from EXOSIMS.util.LIFEScheduling import life_fixed_epsilon_times, exact_joint_probability


def test_fixed_epsilon_inverse_and_plateau():
    curve = PchipInterpolator(np.array([0., 1., 2., 3.]) * 86400,
                              [0., .5, 1., 1.], extrapolate=False)
    assert np.isclose(life_fixed_epsilon_times([curve], 0.)[0], 2.)
    assert life_fixed_epsilon_times([curve], 10.)[0] == 0.
    t = life_fixed_epsilon_times([curve], .25)[0]
    assert 1. < t < 2.
    assert np.isclose(curve.derivative()(t * 86400) * 86400, .25)


def test_two_stage_seed_improves_empty_fixed_time_for_E_and_P():
    sim = LIFESurveySimulation.__new__(LIFESurveySimulation)
    mode = {"timeMultiplier": 1., "syst": {"ohTime": .1 * u.day}}
    sim.TargetList = SimpleNamespace(nStars=3, filter_mode=mode,
                                    int_tmin=np.full(3, .01) * u.day)
    sim.Observatory = SimpleNamespace(settlingTime=0. * u.day)
    sim.OpticalSystem = SimpleNamespace(intCutoff=3. * u.day)
    arrays = [np.array([[.4], [.8], [np.inf], [np.inf]]),
              np.array([[np.inf], [np.inf], [.4], [.8]]),
              np.array([[2.8], [np.inf], [np.inf], [np.inf]])]
    comp = sim.Completeness = Mock()
    comp._fit_detection_curves.side_effect = LIFECompleteness._fit_detection_curves
    comp.get_ppop_detection_times.side_effect = lambda TL, i, mode: arrays[i] * u.day
    def stats(t, TL, indices, mode, *, continuous):
        assert not continuous
        return {"expected_detections": np.array([
            np.sum(arrays[i] <= ti) / 4 for ti, i in zip(t.to_value(u.day), indices)
        ])}
    comp.get_ppop_detection_statistics.side_effect = stats
    thresholds = np.stack([a[:, 0] for a in arrays])
    budget = 2.1 * u.day
    for objective in ("E", "P"):
        kw = dict(objective=objective, thresholds=thresholds if objective == "P" else None)
        fixed = sim.initialize_life_bilp(budget, mode, **kw)
        assert not np.any(fixed.value)
        chosen = sim.initialize_life_slsqp(budget, mode, n_bins=100, **kw)
        t = chosen.to_value(u.day)
        assert t.sum() + .1 * np.count_nonzero(t) <= 2.1 + 1e-10
        assert sim._life_slsqp_initialization["selected_seed"] == "fixed_epsilon"
        assert sim._life_slsqp_initialization["selected_reward"] > 0
        if objective == "P":
            assert exact_joint_probability(t, thresholds) > 0

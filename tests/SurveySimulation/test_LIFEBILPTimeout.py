"""Regression tests for verified time-limited LIFE BILP initialization."""
from types import SimpleNamespace
from unittest.mock import Mock

import astropy.units as u
import numpy as np
import pytest
from EXOSIMS.util import LIFEScheduling as sched
from EXOSIMS.SurveySimulation.LIFESurveySimulation import LIFESurveySimulation
from EXOSIMS.Completeness.LIFECompleteness import LIFECompleteness


def make_sim():
    sim = LIFESurveySimulation.__new__(LIFESurveySimulation)
    mode = {"timeMultiplier": 1., "syst": {"ohTime": .1 * u.day}}
    sim.TargetList = SimpleNamespace(nStars=2, filter_mode=mode,
                                    int_tmin=np.ones(2)*u.day)
    sim.Observatory = SimpleNamespace(settlingTime=0*u.day)
    sim.OpticalSystem = SimpleNamespace(intCutoff=3*u.day)
    thresholds = np.array([[.5, np.inf], [np.inf, .5]])
    sim.Completeness = Mock()
    sim.Completeness._fit_detection_curves.side_effect = LIFECompleteness._fit_detection_curves
    sim.Completeness.get_ppop_detection_times.side_effect = lambda TL, i, mode: thresholds[i, :, None]*u.day
    return sim, mode, thresholds


def test_life_bilp_feasible_incumbent(monkeypatch):
    sim, mode, thresholds = make_sim()
    real = sched.pywraplp.Solver
    # Run a real CBC solve, then simulate the FEASIBLE return code. This
    # tests acceptance/verification independently of machine-dependent timeouts.
    class Proxy:
        def __init__(self, *args):
            self.inner = real(*args)
        def __getattr__(self, name):
            return getattr(self.inner, name)
        def Solve(self):
            assert self.inner.Solve() == real.OPTIMAL
            return real.FEASIBLE
    for name in ("CBC_MIXED_INTEGER_PROGRAMMING", "OPTIMAL", "FEASIBLE", "INFEASIBLE",
                 "UNBOUNDED", "ABNORMAL", "NOT_SOLVED"):
        setattr(Proxy, name, getattr(real, name))
    monkeypatch.setattr(sched.pywraplp, "Solver", Proxy)
    t = sim.initialize_life_bilp(2.2*u.day, mode, objective="P", thresholds=thresholds)
    assert sched.exact_joint_probability(t.to_value(u.day), thresholds) == 1.
    row = sim._life_bilp_diagnostics[-1]
    assert row["status"] == "FEASIBLE" and row["incumbent"] == 1.
    assert row["absolute_gap"] == 0.
    assert row["solve_seconds"] >= 0 and row["solve_cpu_seconds"] >= 0


def test_life_bilp_initialization_stops_at_exact_probability_upper_bound():
    sim, mode, thresholds = make_sim()
    t = sim.initialize_life_slsqp(2.2*u.day, mode, n_bins=100,
                                 objective="P", thresholds=thresholds)
    assert sched.exact_joint_probability(t.to_value(u.day), thresholds) == 1.
    info = sim._life_slsqp_initialization
    assert info["termination"] == "probability_saturated"
    assert len(info["bilp_calls"]) == 1
    assert info["initialization_limit_seconds"] == 300.
    assert sim._life_bilp_deadline is None


def test_life_bilp_deadline_rejects_new_solver():
    sim, mode, thresholds = make_sim()
    sim._life_bilp_deadline = sched.perf_counter() - 1.
    with pytest.raises(sched._LIFEBILPDeadline):
        sim.initialize_life_bilp(2.2*u.day, mode, objective="P", thresholds=thresholds)


def test_life_initialization_retains_fixed_seed_when_search_deadline_reached(monkeypatch):
    sim, mode, thresholds = make_sim()
    sim.TargetList.int_tmin = np.array([1., .01])*u.day
    def deadline(*args, **kwargs):
        raise sched._LIFEBILPDeadline("test")
    monkeypatch.setattr(sched, "life_fixed_epsilon_times", deadline)
    t = sim.initialize_life_slsqp(2.2*u.day, mode, n_bins=100,
                                 objective="P", thresholds=thresholds)
    assert sched.exact_joint_probability(t.to_value(u.day), thresholds) == .5
    assert sim._life_slsqp_initialization["termination"] == "time_budget"
    assert sim._life_slsqp_initialization["selected_seed"] == "fixed_time"


def test_life_p_fixed_epsilon_solver_has_individual_time_limit():
    sim, mode, thresholds = make_sim()
    sim.initialize_life_bilp(2.2*u.day, mode, objective="P", thresholds=thresholds,
                             reference_times=np.ones(2)*u.day)
    assert sim._life_bilp_diagnostics[-1]["time_limit_seconds"] == 15.
    sim.initialize_life_bilp(2.2*u.day, mode, objective="P", thresholds=thresholds)
    assert sim._life_bilp_diagnostics[-1]["time_limit_seconds"] == 300.


def test_life_p_epsilon_search_starts_inside_interval(monkeypatch):
    sim, mode, thresholds = make_sim()
    sim.TargetList.int_tmin = np.array([1., .01])*u.day
    real = sched.life_fixed_epsilon_times
    trials = []
    def capture(curves, epsilon):
        trials.append(epsilon)
        return real(curves, epsilon)
    monkeypatch.setattr(sched, "life_fixed_epsilon_times", capture)
    t = sim.initialize_life_slsqp(2.2*u.day, mode, n_bins=100,
                                 objective="P", thresholds=thresholds)
    info = sim._life_slsqp_initialization
    assert trials and 0. < trials[0] < info["epsilon_max_per_day"]
    assert info["fixed_epsilon_p_solve_limit_seconds"] == 15.
    assert sched.exact_joint_probability(t.to_value(u.day), thresholds) >= .5
    for row in info["bilp_calls"]:
        if row["stage"] == "fixed_epsilon":
            assert row["time_limit_seconds"] <= 15.

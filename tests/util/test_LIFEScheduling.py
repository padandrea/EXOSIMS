"""Unit tests for LIFE scheduling algorithms."""

import unittest

from types import SimpleNamespace
from unittest.mock import Mock, patch

import astropy.units as u
from scipy.interpolate import PchipInterpolator

from EXOSIMS.Completeness.LIFECompleteness import LIFECompleteness
from EXOSIMS.SurveySimulation.LIFESurveySimulation import LIFESurveySimulation
from EXOSIMS.util import LIFEScheduling as scheduling
from EXOSIMS.util.LIFEScheduling import life_fixed_epsilon_times
from EXOSIMS.util.LIFEDetectionCache import TemporalStar, TemporalWindow
from EXOSIMS.util.LIFEScheduling import allocate_temporal_mgg, _validate_specs

import numpy as np

from EXOSIMS.util.LIFEScheduling import (
    allocate_ayo,
    allocate_greedy,
    allocate_windowed_greedy,
    windows_from_keepout,
    exact_joint_probability,
    mission_reward,
    smooth_joint_probability,
    linearj_joint_probability_choice,
    allocate_linearj_flexible,
    pack_window_order,
)


class TestLinearJJointProbability(unittest.TestCase):

    def test_previously_covered_universes(self):
        candidates = np.array([1, 2])

        masks = np.array([
            [1, 1, 1, 1, 0, 0],
            [0, 0, 0, 0, 1, 1],
        ], dtype=bool)

        covered = np.array(
            [1, 1, 1, 0, 0, 0], dtype=bool
        )

        selected = linearj_joint_probability_choice(
            candidates,
            masks,
            covered,
            False,
            np.random.default_rng(42),
        )

        self.assertEqual(selected, 2)

    def test_two_step_joint_probability(self):
        candidates = np.array([0, 1, 2])

        masks = np.array([
            [1, 1, 1, 1, 0, 0],
            [1, 1, 0, 0, 1, 0],
            [0, 0, 1, 1, 0, 1],
        ], dtype=bool)

        selected = linearj_joint_probability_choice(
            candidates,
            masks,
            np.zeros(6, dtype=bool),
            False,
            np.random.default_rng(42),
        )

        self.assertIn(selected, [1, 2])


class TestLinearJFlexible(unittest.TestCase):

    def test_mission_probability(self):
        reference = np.ones(3)

        windows = [
            np.array([[0.0, 1.0]]),
            np.array([[1.0, 2.0]]),
            np.array([[1.0, 2.0]]),
        ]

        matrices = [
            np.array([[1], [1], [1], [np.inf], [np.inf], [np.inf]]),
            np.array([[1], [1], [1], [1], [np.inf], [np.inf]]),
            np.array([[np.inf], [np.inf], [np.inf], [np.inf], [1], [1]]),
        ]

        _, visits, records, allocation = allocate_linearj_flexible(
            reference, windows, matrices,
            2.0, 0.0, 1.0, 1.0, "P",
        )

        self.assertEqual([v.star for v in visits], [0, 2])

        self.assertAlmostEqual(
            records[-1]["mission_probability"], 5.0 / 6.0
        )

        self.assertAlmostEqual(allocation.sum(), 2.0)

    def test_expected_yield(self):
        reference = np.ones(3)

        windows = [
            np.array([[0.0, 1.0]]),
            np.array([[1.0, 2.0]]),
            np.array([[1.0, 2.0]]),
        ]

        matrices = [
            np.array([[1], [1], [1], [np.inf], [np.inf], [np.inf]]),
            np.array([[1], [1], [1], [1], [np.inf], [np.inf]]),
            np.array([[np.inf], [np.inf], [np.inf], [np.inf], [1], [1]]),
        ]

        _, visits, records, allocation = allocate_linearj_flexible(
            reference, windows, matrices,
            2.0, 0.0, 1.0, 1.0, "E",
        )

        self.assertEqual([v.star for v in visits], [0, 1])

        self.assertAlmostEqual(
            sum(r["expected_yield"] for r in records),
            7.0 / 6.0,
        )


class TestLIFEScheduling(unittest.TestCase):

    def test_mission_objectives(self):
        a = np.array([1, 1, 0, 0, 0])
        b = np.array([1, 1, 0, 0, 0])
        c = np.array([0, 0, 1, 1, 0])

        self.assertAlmostEqual(mission_reward(a + b, "E"), 0.8)
        self.assertAlmostEqual(mission_reward(a + c, "E"), 0.8)

        self.assertAlmostEqual(mission_reward(a + b, "P"), 0.4)
        self.assertAlmostEqual(mission_reward(a + c, "P"), 0.8)

    def test_marginal_rewards(self):
        covered = np.array([True, True, False, False, False])

        b = np.array([1, 1, 0, 0, 0])
        c = np.array([0, 0, 1, 1, 0])

        self.assertAlmostEqual(mission_reward(b, "E", covered), 0.4)
        self.assertAlmostEqual(mission_reward(c, "E", covered), 0.4)

        self.assertAlmostEqual(mission_reward(b, "P", covered), 0.0)
        self.assertAlmostEqual(mission_reward(c, "P", covered), 0.4)

    def test_zero_and_multiple_detections(self):
        self.assertEqual(mission_reward(np.zeros(5, dtype=int), "P"), 0.0)

        counts = np.array([3, 2, 0, 0, 0])

        self.assertAlmostEqual(mission_reward(counts, "E"), 1.0)
        self.assertAlmostEqual(mission_reward(counts, "P"), 0.4)

    def test_invalid_inputs(self):
        for counts in (
            np.array([]),
            np.array([-1, 0]),
            np.array([[1, 0]]),
            np.array([np.nan, 0]),
        ):
            with self.subTest(counts=counts):
                with self.assertRaises(ValueError):
                    mission_reward(counts)

        with self.assertRaises(ValueError):
            mission_reward([1, 0], "invalid")

        with self.assertRaises(ValueError):
            mission_reward([1, 0], "P", [True])


class TestLIFEGreedy(unittest.TestCase):

    def test_distinct_E_and_P_allocations(self):
        matrices = [
            np.array([[1], [1], [np.inf], [np.inf]]),
            np.array([[1], [1], [np.inf], [np.inf]]),
            np.array([[np.inf], [np.inf], [1], [1]]),
        ]

        e = allocate_greedy(matrices, 2.0, "E")
        p = allocate_greedy(matrices, 2.0, "P")

        np.testing.assert_array_equal(e, [1, 1, 0])
        np.testing.assert_array_equal(p, [1, 0, 1])

    def test_incremental_exposure_and_E_fallback(self):
        matrices = [
            np.array([[1, 2], [np.inf, np.inf]]),
            np.array([[np.inf], [1]]),
        ]

        allocation = allocate_greedy(matrices, 3.0, "P")

        np.testing.assert_array_equal(allocation, [2, 1])

    def test_overhead_charged_only_once(self):
        matrices = [
            np.array([[1, 2], [np.inf, np.inf]]),
            np.array([[np.inf], [1]]),
        ]

        allocation = allocate_greedy(
            matrices,
            5.5,
            "P",
            overhead=0.5,
            multiplier=1.5,
        )

        np.testing.assert_array_equal(allocation, [2, 1])

    def test_original_star_ID_tie_breaking(self):
        matrices = [
            np.array([[1]]),
            np.array([[1]]),
        ]

        allocation = allocate_greedy(
            matrices,
            1.0,
            "E",
            star_ids=[20, 10],
        )

        np.testing.assert_array_equal(allocation, [0, 1])

    def test_cutoff_and_empty_populations(self):
        matrices = [
            np.array([[1, 2]]),
            np.empty((1, 0)),
        ]

        allocation = allocate_greedy(matrices, 10.0, "E", cutoff=1.5)

        np.testing.assert_array_equal(allocation, [1, 0])

        allocation = allocate_greedy(matrices, 0.0, "E")
        np.testing.assert_array_equal(allocation, [0, 0])

    def test_invalid_population(self):
        with self.assertRaises(ValueError):
            allocate_greedy(
                [np.ones((2, 1)), np.ones((3, 1))],
                10.0,
            )

        with self.assertRaises(ValueError):
            allocate_greedy([np.array([[0]])], 10.0)


class TestLIFEJointProbability(unittest.TestCase):

    def test_exact_joint_coverage(self):
        thresholds = np.array(
            [
                [1, 1, np.inf, np.inf],
                [1, 1, np.inf, np.inf],
                [np.inf, np.inf, 1, 1],
            ]
        )

        self.assertEqual(
            exact_joint_probability([1, 1, 0], thresholds),
            0.5,
        )

        self.assertEqual(
            exact_joint_probability([1, 0, 1], thresholds),
            1.0,
        )

    def test_analytical_probability_and_gradient(self):
        thresholds = np.array([[2.0], [2.0]])

        p, gradient, losses = smooth_joint_probability(
            [2.0, 2.0], thresholds, width=1.0
        )

        self.assertAlmostEqual(p, 0.75)

        np.testing.assert_allclose(gradient, [0.75, 0.75])

        np.testing.assert_allclose(losses, [0.25, 0.25])

    def test_gradient_against_finite_differences(self):
        thresholds = np.array(
            [
                [1.0, 2.0, np.inf],
                [1.4, 1.6, 2.5],
                [2.1, np.inf, 1.9],
            ]
        )

        t = np.array([1.2, 1.7, 2.0])
        width = 1.0
        eps = 1e-6

        p, gradient, losses = smooth_joint_probability(t, thresholds, width)

        numerical = np.zeros(t.size)

        for i in range(t.size):
            plus = t.copy()
            minus = t.copy()

            plus[i] += eps
            minus[i] -= eps

            p_plus = smooth_joint_probability(plus, thresholds, width)[0]

            p_minus = smooth_joint_probability(minus, thresholds, width)[0]

            numerical[i] = (p_plus - p_minus) / (2.0 * eps)

            removed = t.copy()
            removed[i] = 0.0

            p_removed = smooth_joint_probability(removed, thresholds, width)[0]

            self.assertAlmostEqual(losses[i], p - p_removed)

        np.testing.assert_allclose(
            gradient,
            numerical,
            rtol=1e-6,
            atol=1e-8,
        )

    def test_saturation_and_zero_survival(self):
        thresholds = np.array([[1.0], [2.0]])

        p, gradient, losses = smooth_joint_probability(
            [3.0, 2.0], thresholds, width=1.0
        )

        self.assertAlmostEqual(p, 1.0)

        np.testing.assert_allclose(gradient, [0.0, 0.0])

        np.testing.assert_allclose(losses, [0.5, 0.0])

        p, gradient, losses = smooth_joint_probability(
            [3.0, 3.0], thresholds, width=1.0
        )

        self.assertAlmostEqual(p, 1.0)

        np.testing.assert_allclose(losses, [0, 0])

    def test_exact_limit_and_empty_populations(self):
        thresholds = np.array(
            [
                [1.0, 2.0, np.inf],
                [np.inf, 0.5, 2.0],
            ]
        )

        t = np.array([1.25, 0.75])

        p, gradient, losses = smooth_joint_probability(t, thresholds, width=0.1)

        self.assertAlmostEqual(p, exact_joint_probability(t, thresholds))

        p, gradient, losses = smooth_joint_probability([0, 0], thresholds, width=1.0)

        self.assertEqual(p, 0.0)
        np.testing.assert_array_equal(gradient, [0, 0])

        p, gradient, losses = smooth_joint_probability([], np.empty((0, 3)), width=1.0)

        self.assertEqual(p, 0.0)
        self.assertEqual(gradient.size, 0)
        self.assertEqual(losses.size, 0)

    def test_invalid_joint_probability_inputs(self):
        for t, thresholds in (
            ([-1], [[1]]),
            ([1], [[0]]),
            ([1], [[np.nan]]),
            ([1], [[-np.inf]]),
            ([1], [[1], [2]]),
            ([1], np.empty((1, 0))),
        ):
            with self.subTest(t=t, thresholds=thresholds):
                with self.assertRaises(ValueError):
                    exact_joint_probability(t, thresholds)

        for width in (0, -1, np.inf, np.nan):
            with self.subTest(width=width):
                with self.assertRaises(ValueError):
                    smooth_joint_probability([1], [[1]], width)


class TestLIFEAYO(unittest.TestCase):

    @staticmethod
    def make_inputs(thresholds):
        """Build aligned single-planet completeness curves."""
        from scipy.interpolate import PchipInterpolator

        edges = np.linspace(0.0, 3.0, 13)

        curves = []
        options = []

        for row in thresholds:
            times = np.sort(row[np.isfinite(row)])

            rewards = np.arange(1, times.size + 1) / row.size

            cumulative = np.searchsorted(times, edges, side="right") / row.size

            curves.append(
                PchipInterpolator(
                    edges * 86400.0,
                    cumulative,
                    extrapolate=False,
                )
            )

            options.append((times, rewards, rewards / times))

        return curves, options

    def test_ayo_joint_probability_sacrifice(self):
        """Sacrifice redundant rather than complementary targets."""
        thresholds = np.array(
            [
                [np.inf, np.inf, 1.1, 1.1],
                [1.1, 1.1, np.inf, np.inf],
                [1.1, 1.1, np.inf, np.inf],
            ]
        )

        curves, options = self.make_inputs(thresholds)

        e = allocate_ayo(
            curves,
            options,
            budget=2.7,
            overhead=0.05,
            multiplier=1.0,
        )

        p = allocate_ayo(
            curves,
            options,
            budget=2.7,
            overhead=0.05,
            multiplier=1.0,
            objective="P",
            thresholds=thresholds,
        )

        self.assertEqual(np.count_nonzero(e), 2)

        self.assertEqual(np.count_nonzero(p), 2)

        self.assertAlmostEqual(
            exact_joint_probability(e, thresholds),
            0.5,
        )

        self.assertAlmostEqual(
            exact_joint_probability(p, thresholds),
            1.0,
        )

        self.assertGreater(p[0], 0)

        for allocation in (e, p):
            charged = np.sum(allocation) + 0.05 * np.count_nonzero(allocation)

            self.assertLessEqual(charged, 2.7 + 1e-9)

    def test_ayo_expected_yield_fallback(self):
        """Extend exposures without reducing joint probability."""
        for thresholds, expected_probability in (
            (np.array([[1.1, 1.1]]), 1.0),
            (np.array([[1.1, np.inf]]), 0.5),
        ):
            with self.subTest(probability=expected_probability):
                curves, options = self.make_inputs(thresholds)

                times = np.array([1.1, 2.0])

                rewards = np.array(
                    [
                        expected_probability,
                        2.0 * expected_probability,
                    ]
                )

                options[0] = (
                    times,
                    rewards,
                    rewards / times,
                )

                allocation = allocate_ayo(
                    curves,
                    options,
                    budget=2.4,
                    overhead=0.1,
                    multiplier=1.0,
                    objective="P",
                    thresholds=thresholds,
                )

                self.assertAlmostEqual(allocation[0], 2.0)

                self.assertAlmostEqual(
                    exact_joint_probability(allocation, thresholds),
                    expected_probability,
                )

                charged = np.sum(allocation) + 0.1 * np.count_nonzero(allocation)

                self.assertLessEqual(charged, 2.4)

    def test_ayo_gradient_plateau(self):
        """Do not terminate before reachable detection thresholds."""
        thresholds = np.array([[0.25, 2.0]])

        curves, options = self.make_inputs(thresholds)

        for objective in ("E", "P"):
            for budget, expected_probability in (
                (3.4, 1.0),
                (1.4, 0.5),
            ):
                with self.subTest(
                    objective=objective,
                    budget=budget,
                ):
                    allocation = allocate_ayo(
                        curves,
                        options,
                        budget=budget,
                        overhead=0.1,
                        multiplier=1.5,
                        objective=objective,
                        thresholds=(thresholds if objective == "P" else None),
                    )

                    self.assertAlmostEqual(
                        exact_joint_probability(allocation, thresholds),
                        expected_probability,
                    )

                    charged = 1.5 * allocation.sum() + 0.1 * np.count_nonzero(
                        allocation
                    )

                    self.assertLessEqual(charged, budget + 1e-9)

    def test_ayo_probability_empty_population(self):
        thresholds = np.full((3, 4), np.inf)

        curves, options = self.make_inputs(thresholds)

        allocation = allocate_ayo(
            curves,
            options,
            budget=2.0,
            overhead=0.1,
            multiplier=1.0,
            objective="P",
            thresholds=thresholds,
        )

        np.testing.assert_array_equal(allocation, np.zeros(3))

    def test_ayo_probability_overhead_and_multiplier(self):
        thresholds = np.array(
            [
                [1.1, np.inf],
                [np.inf, 1.1],
            ]
        )

        curves, options = self.make_inputs(thresholds)

        allocation = allocate_ayo(
            curves,
            options,
            budget=4.2,
            overhead=0.2,
            multiplier=1.5,
            objective="P",
            thresholds=thresholds,
        )

        charged = 1.5 * np.sum(allocation) + 0.2 * np.count_nonzero(allocation)

        self.assertLessEqual(charged, 4.2 + 1e-9)

        self.assertAlmostEqual(
            exact_joint_probability(allocation, thresholds),
            1.0,
        )

    def test_ayo_probability_invalid_inputs(self):
        thresholds = np.array([[1.0], [2.0]])

        curves, options = self.make_inputs(thresholds)

        with self.assertRaises(ValueError):
            allocate_ayo(
                curves,
                options,
                2.0,
                0.0,
                1.0,
                objective="P",
            )

        with self.assertRaises(ValueError):
            allocate_ayo(
                curves,
                options,
                2.0,
                0.0,
                1.0,
                objective="invalid",
            )


def check_witness(allocation, visits, windows, budget, overhead=0, multiplier=1):
    assert len(visits) == np.count_nonzero(allocation)
    assert len({v.star for v in visits}) == len(visits)
    last = 0
    for v in visits:
        assert v.departure >= last - 1e-10
        assert abs(v.start - (v.departure + overhead)) <= max(
            1e-12, 1e-6 * abs(v.departure + overhead)
        )
        assert abs(v.end - (v.start + multiplier * v.exposure)) <= max(
            1e-12, 1e-6 * abs(v.start + multiplier * v.exposure)
        )
        assert v.exposure == allocation[v.star]
        assert any(
            a <= v.start + 1e-10 and v.end <= b + 1e-10 for a, b in windows[v.star]
        )
        last = v.end
    assert last <= budget + 1e-10


class TestLIFEWindowedScheduling(unittest.TestCase):
    """Regression tests for visibility-constrained LIFE scheduling."""

    def test_competing_windows_and_later_insertion(self):
        # A is most efficient, but B cannot share its 4-hour window.
        # C can be placed in a later window instead.
        matrices = [np.full((4, 1), 4.0), np.full((3, 1), 3.0), np.full((2, 1), 2.0)]
        # Aligned planning universe count.
        matrices[1] = np.r_[matrices[1], [[np.inf]]]
        matrices[2] = np.r_[matrices[2], [[np.inf], [np.inf]]]
        windows = [[(0, 4)], [(0, 4)], [(6, 10)]]
        a, v = allocate_windowed_greedy(matrices, windows, 10)
        # Tied efficiency: larger gain wins, as in original aHGS.
        np.testing.assert_array_equal(a, [4, 0, 2])
        check_witness(a, v, windows, 10)

    def test_extension_is_one_visit_and_repacking_shifts_other_star(self):
        matrices = [np.array([[1, 3], [1, 3]]), np.array([[2], [2]])]
        windows = [[(0, 5)], [(0, 5)]]
        a, v = allocate_windowed_greedy(matrices, windows, 5)
        np.testing.assert_array_equal(a, [3, 2])
        check_witness(a, v, windows, 5)

    def test_p_coverage_and_fallback(self):
        matrices = [
            np.array([[1, 2], [np.inf, np.inf]]),
            np.array([[1], [np.inf]]),
            np.array([[np.inf], [1]]),
        ]
        windows = [[(0, 3)]] * 3
        a, v = allocate_windowed_greedy(matrices, windows, 3, "P")
        np.testing.assert_array_equal(a, [2, 0, 1])
        check_witness(a, v, windows, 3)

    def test_overhead_multiplier_and_cutoff(self):
        matrices = [np.array([[2, 3]]), np.array([[1]])]
        windows = [[(1, 5)], [(6, 9)]]
        a, v = allocate_windowed_greedy(
            matrices, windows, 9, overhead=1, multiplier=2, cutoff=2
        )
        np.testing.assert_array_equal(a, [2, 1])
        check_witness(a, v, windows, 9, 1, 2)

    def test_keepout_conversion(self):
        w = windows_from_keepout(
            np.arange(7.0), np.array([[1, 1, 0, 1, 1, 0, 1]], dtype=bool), margin=0.01
        )
        np.testing.assert_allclose(w[0], [[0, 0.99], [3.01, 3.99]])

    def test_randomized_feasible_witnesses(self):
        rng = np.random.default_rng(42)
        for objective in ["E", "P"]:
            for _ in range(100):
                matrices = rng.integers(1, 9, (6, 8, 3)).astype(float)
                windows = [
                    [(int(s), int(s + 4)), (int(s + 6), int(s + 10))]
                    for s in rng.integers(0, 5, 6)
                ]
                a, v = allocate_windowed_greedy(
                    matrices, windows, 15, objective, overhead=1, multiplier=1.5
                )
                check_witness(a, v, windows, 15, 1, 1.5)

    def test_insert_urgent_star_before_existing_late_visit(self):
        matrices = [np.array([[2, 2], [2, 2]]), np.array([[2], [np.inf]])]
        windows = [[(6, 10)], [(0, 2)]]
        a, v = allocate_windowed_greedy(matrices, windows, 10)
        np.testing.assert_array_equal(a, [2, 2])
        assert [x.star for x in v] == [1, 0]
        check_witness(a, v, windows, 10)

    def test_original_ahgs_parity_with_unrestricted_visibility(self):
        rng = np.random.default_rng(31)
        for objective in ["E", "P"]:
            for _ in range(50):
                matrices = rng.integers(1, 9, (6, 8, 3)).astype(float)
                budget = 15
                windows = [[(0, budget)]] * len(matrices)
                expected = allocate_greedy(
                    matrices, budget, objective, overhead=1, multiplier=1.5
                )
                a, v = allocate_windowed_greedy(
                    matrices, windows, budget, objective, overhead=1, multiplier=1.5
                )
                np.testing.assert_array_equal(a, expected)
                check_witness(a, v, windows, budget, 1, 1.5)

    def test_windowed_ayo_and_slsqp_witness_E(self):
        """Verify feasible AYO and SLSQP schedules for expected yield."""
        self._check_windowed_ayo_and_slsqp_witness("E")

    def test_windowed_ayo_and_slsqp_witness_P(self):
        """Verify feasible AYO and SLSQP schedules for joint probability."""
        self._check_windowed_ayo_and_slsqp_witness("P")

    def _check_windowed_ayo_and_slsqp_witness(self, objective):
        from scipy.interpolate import PchipInterpolator
        from EXOSIMS.util.LIFEScheduling import (
            repair_window_seed,
            refine_windowed_slsqp,
            exact_window_score,
        )

        matrices = [
            np.array([[1.0, 2.0], [1.0, 3.0], [np.inf, np.inf]]),
            np.array([[1.0, 2.0], [np.inf, np.inf], [1.0, 3.0]]),
            np.array([[np.inf], [2.0], [1.0]]),
        ]
        windows = [
            np.array([[0.0, 3.0]]),
            np.array([[0.0, 3.0]]),
            np.array([[5.0, 8.0]]),
        ]
        thresholds = np.stack([m.min(axis=1) for m in matrices])
        x = np.linspace(0, 6, 61)
        e_curves = [
            PchipInterpolator(x * 86400.0, [np.count_nonzero(m <= t) / 3 for t in x])
            for m in matrices
        ]
        p_curves = [
            PchipInterpolator(x * 86400.0, [(r <= t).mean() for t in x])
            for r in thresholds
        ]
        options = []
        for m in matrices:
            ts = np.unique(m[np.isfinite(m)])
            rewards = np.array([np.count_nonzero(m <= t) / 3 for t in ts])
            options.append((ts, rewards, rewards / (0.2 + 1.5 * ts)))
        a, v = allocate_ayo(
            e_curves if objective == "E" else p_curves,
            options,
            8.0,
            0.2,
            1.5,
            objective=objective,
            thresholds=thresholds,
            windows=windows,
        )
        check_witness(a, v, windows, 8.0, 0.2, 1.5)
        assert np.any(a > 0)
        seed, order = repair_window_seed(
            np.array([2.0, 2.0, 1.0]),
            matrices,
            windows,
            8.0,
            0.2,
            1.5,
            6.0,
            objective,
            thresholds,
        )
        a, v, records = refine_windowed_slsqp(
            seed,
            order,
            matrices,
            e_curves,
            windows,
            8.0,
            0.2,
            1.5,
            6.0,
            objective,
            thresholds,
        )
        check_witness(a, v, windows, 8.0, 0.2, 1.5)
        assert records
        assert exact_window_score(
            a, matrices, objective, thresholds
        ) >= exact_window_score(seed, matrices, objective, thresholds)

    def test_windowed_ayo_empty_windows(self):
        from scipy.interpolate import PchipInterpolator

        c = PchipInterpolator([0.0, 86400.0, 172800.0], [0.0, 1.0, 1.0])
        a, v = allocate_ayo(
            [c],
            [(np.array([1.0]), np.array([1.0]), np.array([1.0]))],
            2.0,
            0.0,
            1.0,
            windows=[np.empty((0, 2))],
        )
        np.testing.assert_array_equal(a, [0.0])
        assert v == ()

    def test_ordered_window_caps_saturated_boundary_roundoff(self):
        from EXOSIMS.util.LIFEScheduling import (
            ordered_window_caps,
            pack_window_order,
        )

        overhead = 0.3
        multiplier = 1.5
        budget = 10.0

        start = 4.292989599556912
        exposure = 3.4898664650062257
        end = start + multiplier * exposure

        windows = [
            np.array([[0.0, 4.0]]),
            np.array([[start, end]]),
        ]

        t = np.array([1.0, exposure])
        order = [0, 1]

        assert (
            pack_window_order(t, order, windows, budget, overhead, multiplier)
            is not None
        )

        caps = ordered_window_caps(
            t, order, windows, budget, overhead, multiplier, cutoff=10.0
        )

        candidate = t.copy()
        candidate[0] = 2.0

        assert (
            pack_window_order(candidate, order, windows, budget, overhead, multiplier)
            is not None
        )

        assert caps[0] >= candidate[0]
        assert abs(caps[1] - (exposure)) <= max(1e-12, 1e-6 * abs(exposure))

    def test_saturated_probability_secondary_acceptance(self):
        from EXOSIMS.util.LIFEScheduling import (
            accept_saturated_probability_secondary,
            exact_window_score,
        )

        matrices = [
            np.array([[1.0, np.inf], [1.0, np.inf]]),
            np.array([[1.0, 2.0], [np.inf, np.inf]]),
            np.array([[np.inf, np.inf], [1.0, 2.0]]),
            np.array([[1.0, 1.0], [1.0, 1.0]]),
        ]

        thresholds = np.stack([m.min(axis=1) for m in matrices])

        primary = np.array([1.0, 0.0, 0.0, 0.0])
        improved = np.array([0.0, 0.0, 0.0, 1.0])
        equal = primary.copy()
        lower_p = np.array([0.0, 2.0, 0.0, 0.0])
        unsaturated = np.array([0.0, 1.0, 0.0, 0.0])

        assert exact_window_score(primary, matrices, "P", thresholds) == (1.0, 1.0)

        assert exact_window_score(improved, matrices, "P", thresholds) == (1.0, 2.0)

        assert accept_saturated_probability_secondary(
            primary, improved, matrices, thresholds
        )

        assert not accept_saturated_probability_secondary(
            primary, equal, matrices, thresholds
        )

        assert not accept_saturated_probability_secondary(
            primary, lower_p, matrices, thresholds
        )

        assert not accept_saturated_probability_secondary(
            unsaturated, improved, matrices, thresholds
        )


def _make_slsqp_test_sim():
    sim = LIFESurveySimulation.__new__(LIFESurveySimulation)
    mode = {"timeMultiplier": 1.0, "syst": {"ohTime": 0.1 * u.day}}
    sim.TargetList = SimpleNamespace(
        nStars=2, filter_mode=mode, int_tmin=np.ones(2) * u.day
    )
    sim.Observatory = SimpleNamespace(settlingTime=0 * u.day)
    sim.OpticalSystem = SimpleNamespace(intCutoff=3 * u.day)
    thresholds = np.array([[0.5, np.inf], [np.inf, 0.5]])
    sim.Completeness = Mock()
    sim.Completeness._fit_detection_curves.side_effect = (
        LIFECompleteness._fit_detection_curves
    )
    sim.Completeness.get_ppop_detection_times.side_effect = (
        lambda TL, i, mode: thresholds[i, :, None] * u.day
    )
    return sim, mode, thresholds


class TestLIFEBILPTimeout(unittest.TestCase):

    def test_life_bilp_feasible_incumbent(self):
        sim, mode, thresholds = _make_slsqp_test_sim()
        real = scheduling.pywraplp.Solver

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

        for name in (
            "CBC_MIXED_INTEGER_PROGRAMMING",
            "OPTIMAL",
            "FEASIBLE",
            "INFEASIBLE",
            "UNBOUNDED",
            "ABNORMAL",
            "NOT_SOLVED",
        ):
            setattr(Proxy, name, getattr(real, name))
        self.enterContext(patch.object(scheduling.pywraplp, "Solver", Proxy))
        t = sim.initialize_life_bilp(
            2.2 * u.day, mode, objective="P", thresholds=thresholds
        )
        assert scheduling.exact_joint_probability(t.to_value(u.day), thresholds) == 1.0
        row = sim._life_bilp_diagnostics[-1]
        assert row["status"] == "FEASIBLE" and row["incumbent"] == 1.0
        assert row["absolute_gap"] == 0.0
        assert row["solve_seconds"] >= 0 and row["solve_cpu_seconds"] >= 0

    def test_life_bilp_initialization_stops_at_exact_probability_upper_bound(self):
        sim, mode, thresholds = _make_slsqp_test_sim()
        t = sim.initialize_life_slsqp(
            2.2 * u.day, mode, n_bins=100, objective="P", thresholds=thresholds
        )
        assert scheduling.exact_joint_probability(t.to_value(u.day), thresholds) == 1.0
        info = sim._life_slsqp_initialization
        assert info["termination"] == "probability_saturated"
        assert len(info["bilp_calls"]) == 1
        assert info["initialization_limit_seconds"] == 300.0
        assert sim._life_bilp_deadline is None

    def test_life_bilp_deadline_rejects_new_solver(self):
        sim, mode, thresholds = _make_slsqp_test_sim()
        sim._life_bilp_deadline = scheduling.perf_counter() - 1.0
        with self.assertRaises(scheduling._LIFEBILPDeadline):
            sim.initialize_life_bilp(
                2.2 * u.day, mode, objective="P", thresholds=thresholds
            )

    def test_life_initialization_retains_fixed_seed_when_search_deadline_reached(self):
        sim, mode, thresholds = _make_slsqp_test_sim()
        sim.TargetList.int_tmin = np.array([1.0, 0.01]) * u.day

        def deadline(*args, **kwargs):
            raise scheduling._LIFEBILPDeadline("test")

        self.enterContext(patch.object(scheduling, "life_fixed_epsilon_times", deadline))
        t = sim.initialize_life_slsqp(
            2.2 * u.day, mode, n_bins=100, objective="P", thresholds=thresholds
        )
        assert scheduling.exact_joint_probability(t.to_value(u.day), thresholds) == 0.5
        assert sim._life_slsqp_initialization["termination"] == "time_budget"
        assert sim._life_slsqp_initialization["selected_seed"] == "fixed_time"

    def test_life_p_fixed_epsilon_solver_has_individual_time_limit(self):
        sim, mode, thresholds = _make_slsqp_test_sim()
        sim.initialize_life_bilp(
            2.2 * u.day,
            mode,
            objective="P",
            thresholds=thresholds,
            reference_times=np.ones(2) * u.day,
        )
        assert sim._life_bilp_diagnostics[-1]["time_limit_seconds"] == 15.0
        sim.initialize_life_bilp(
            2.2 * u.day, mode, objective="P", thresholds=thresholds
        )
        assert sim._life_bilp_diagnostics[-1]["time_limit_seconds"] == 300.0

    def test_life_p_epsilon_search_starts_inside_interval(self):
        sim, mode, thresholds = _make_slsqp_test_sim()
        sim.TargetList.int_tmin = np.array([1.0, 0.01]) * u.day
        real = scheduling.life_fixed_epsilon_times
        trials = []

        def capture(curves, epsilon):
            trials.append(epsilon)
            return real(curves, epsilon)

        self.enterContext(patch.object(scheduling, "life_fixed_epsilon_times", capture))
        t = sim.initialize_life_slsqp(
            2.2 * u.day, mode, n_bins=100, objective="P", thresholds=thresholds
        )
        info = sim._life_slsqp_initialization
        assert trials and 0.0 < trials[0] < info["epsilon_max_per_day"]
        assert info["fixed_epsilon_p_solve_limit_seconds"] == 15.0
        assert scheduling.exact_joint_probability(t.to_value(u.day), thresholds) >= 0.5
        for row in info["bilp_calls"]:
            if row["stage"] == "fixed_epsilon":
                assert row["time_limit_seconds"] <= 15.0


class TestLIFESLSQPInitialization(unittest.TestCase):

    def test_fixed_epsilon_inverse_and_plateau(self):
        curve = PchipInterpolator(
            np.array([0.0, 1.0, 2.0, 3.0]) * 86400,
            [0.0, 0.5, 1.0, 1.0],
            extrapolate=False,
        )
        assert np.isclose(life_fixed_epsilon_times([curve], 0.0)[0], 2.0)
        assert life_fixed_epsilon_times([curve], 10.0)[0] == 0.0
        t = life_fixed_epsilon_times([curve], 0.25)[0]
        assert 1.0 < t < 2.0
        assert np.isclose(curve.derivative()(t * 86400) * 86400, 0.25)

    def test_two_stage_seed_improves_empty_fixed_time_for_E_and_P(self):
        sim = LIFESurveySimulation.__new__(LIFESurveySimulation)
        mode = {"timeMultiplier": 1.0, "syst": {"ohTime": 0.1 * u.day}}
        sim.TargetList = SimpleNamespace(
            nStars=3, filter_mode=mode, int_tmin=np.full(3, 0.01) * u.day
        )
        sim.Observatory = SimpleNamespace(settlingTime=0.0 * u.day)
        sim.OpticalSystem = SimpleNamespace(intCutoff=3.0 * u.day)
        arrays = [
            np.array([[0.4], [0.8], [np.inf], [np.inf]]),
            np.array([[np.inf], [np.inf], [0.4], [0.8]]),
            np.array([[2.8], [np.inf], [np.inf], [np.inf]]),
        ]
        comp = sim.Completeness = Mock()
        comp._fit_detection_curves.side_effect = LIFECompleteness._fit_detection_curves
        comp.get_ppop_detection_times.side_effect = (
            lambda TL, i, mode: arrays[i] * u.day
        )

        def stats(t, TL, indices, mode, *, continuous):
            assert not continuous
            return {
                "expected_detections": np.array(
                    [
                        np.sum(arrays[i] <= ti) / 4
                        for ti, i in zip(t.to_value(u.day), indices)
                    ]
                )
            }

        comp.get_ppop_detection_statistics.side_effect = stats
        thresholds = np.stack([a[:, 0] for a in arrays])
        budget = 2.1 * u.day
        for objective in ("E", "P"):
            kw = dict(
                objective=objective, thresholds=thresholds if objective == "P" else None
            )
            fixed = sim.initialize_life_bilp(budget, mode, **kw)
            assert not np.any(fixed.value)
            chosen = sim.initialize_life_slsqp(budget, mode, n_bins=100, **kw)
            t = chosen.to_value(u.day)
            assert t.sum() + 0.1 * np.count_nonzero(t) <= 2.1 + 1e-10
            assert sim._life_slsqp_initialization["selected_seed"] == "fixed_epsilon"
            assert sim._life_slsqp_initialization["selected_reward"] > 0
            if objective == "P":
                assert exact_joint_probability(t, thresholds) > 0


class TestLIFESLSQPContinuous(unittest.TestCase):

    def test_slsqp_all_targets_active_overhead_and_upstream_defaults(self):
        sim = LIFESurveySimulation.__new__(LIFESurveySimulation)
        mode = {"timeMultiplier": 2.0, "syst": {"ohTime": 0.125 * u.day}}
        sim.TargetList = SimpleNamespace(nStars=3, filter_mode=mode)
        sim.OpticalSystem = SimpleNamespace(intCutoff=10 * u.day)
        sim.Observatory = SimpleNamespace(settlingTime=0.125 * u.day)
        sim.initialize_life_slsqp = Mock(return_value=np.array([1.0, 1.0, 0.0]) * u.day)
        sim.Completeness = Mock()
        sim.Completeness._continuous_completeness_config = None
        weights = np.array([1.0, 2.0, 10.0])

        def statistics(times, TL, indices, mode, *, continuous):
            days = times.to_value(u.day)
            return {
                "expected_detections": weights[indices] * (1 - np.exp(-days)),
                "d_expected_detections_dt": weights[indices] * np.exp(-days) / u.day,
            }

        sim.Completeness.get_ppop_detection_statistics.side_effect = statistics

        def fake_minimize(fun, x0, **kwargs):
            np.testing.assert_array_equal(x0, [1.0, 1.0, 0.0])
            assert len(kwargs["bounds"]) == 3
            assert kwargs["options"] == {"maxiter": 60, "ftol": 1e-3}
            assert kwargs["method"] == "SLSQP"
            _, gradient = fun(np.array([1.0, 1.0, 0.0]))
            assert gradient[2] == 0
            assert gradient[0] < 0
            constraint = kwargs["constraints"]["fun"]
            np.testing.assert_allclose(constraint(np.array([1.0, 1.0, 0.0])), 2.0)
            np.testing.assert_allclose(constraint(np.array([2.0, 0.0, 0.0])), 2.25)
            np.testing.assert_allclose(constraint(np.array([1.0, 1.0, 1.0])), -0.25)
            np.testing.assert_array_equal(
                kwargs["constraints"]["jac"](x0), [-2.0, -2.0, -2.0]
            )
            # Verify a feasible optimizer output can include a formerly unselected target.
            return SimpleNamespace(
                success=True, x=np.array([0.0, 1.0, 2.0]), nit=1, message="test"
            )

        self.enterContext(patch.object(scheduling, "minimize", fake_minimize))
        result = sim.optimize_life_expected_yield(6.5 * u.day, mode)
        np.testing.assert_array_equal(result.to_value(u.day), [0.0, 1.0, 2.0])
        assert sim._life_slsqp_optimization["n_variables"] == 3


def _temporal_test_star(sid, rates, window=(0., 10.)):
    rates = np.asarray(rates, float)
    n = rates.shape[1]
    return TemporalStar(sid, sid, str(sid), np.arange(n), np.arange(n + 1),
                        np.arange(n), np.zeros(n, dtype=int),
                        (TemporalWindow(np.array(window), rates / 86400),))


class TestTemporalMGG(unittest.TestCase):
    def test_mission_probability_not_star_local(self):
        stars = [_temporal_test_star(0, [[10, 0], [10, 0]]),
                 _temporal_test_star(1, [[5, 0], [5, 0]]),
                 _temporal_test_star(2, [[0, 4], [0, 4]])]
        windows = [[[0, 10]]] * 3
        _, ve, ce, de = allocate_temporal_mgg(stars, windows, .36, snr=1, objective="E")
        _, vp, cp, dp = allocate_temporal_mgg(stars, windows, .36, snr=1, objective="P")
        self.assertEqual({v.star for v in ve}, {0, 1})
        self.assertEqual({v.star for v in vp}, {0, 2})
        self.assertEqual(de["planned_P"], .5)
        self.assertEqual(dp["planned_P"], 1.)
        self.assertEqual(ce.sum(), cp.sum())

    def test_native_keepout_overhead_and_multiplier(self):
        stars = [_temporal_test_star(0, [[1], [1]], (0., 5.))]
        a, visits, counts, _ = allocate_temporal_mgg(
            stars, [[[2., 4.5]]], 5., snr=1., overhead=.5, multiplier=2.)
        self.assertEqual(len(visits), 1)
        self.assertAlmostEqual(a[0], 1.)
        self.assertEqual(visits[0].start, 2.)
        self.assertEqual(visits[0].departure, 1.5)
        self.assertAlmostEqual(visits[0].end, 4.)
        self.assertEqual(counts[0, 0], 1)
        _, v, _, _ = allocate_temporal_mgg(
            stars, [[[2., 3.9]]], 5., snr=1., overhead=.5, multiplier=2.)
        self.assertFalse(v)

    def test_epoch_specific_threshold(self):
        stars = [_temporal_test_star(0, [[0], [4]], (0., 4.))]
        _, early, _, _ = allocate_temporal_mgg(stars, [[[0., 4.]]], 4., snr=1.)
        _, late, _, _ = allocate_temporal_mgg(stars, [[[2., 4.]]], 4., snr=1.)
        self.assertAlmostEqual(early[0].exposure, np.sqrt(2))
        self.assertAlmostEqual(late[0].exposure, np.sqrt(6.) - 2)

    def test_no_revisits_and_chronological_feasibility(self):
        stars = [_temporal_test_star(0, [[4, 1], [4, 1]], (2., 6.)),
                 _temporal_test_star(1, [[2, 0], [2, 0]], (0., 5.))]
        _, visits, _, _ = allocate_temporal_mgg(stars, [[[2, 6]], [[0, 5]]],
                                               6., snr=1., overhead=.1)
        self.assertEqual(len({v.star for v in visits}), len(visits))
        for a, b in zip(visits, visits[1:]):
            self.assertLessEqual(a.end, b.departure + 1e-10)

    def test_specs_gate(self):
        _validate_specs({"missionLife": 1, "seed": 2}, {"missionLife": 1, "seed": 3})
        with self.assertRaises(ValueError):
            _validate_specs({"missionLife": 1}, {"missionLife": 2})


class TestTemporalMGGDispatch(unittest.TestCase):
    def test_real_scheduler_configuration_and_selection(self):
        from types import SimpleNamespace
        import astropy.units as u
        from EXOSIMS.util import LIFEScheduling as scheduling

        stars = [_temporal_test_star(0, [[10, 0], [10, 0]], (0., 1.)),
                 _temporal_test_star(1, [[0, 4], [0, 4]], (0., 1.))]
        mode = {"SNR": 1., "syst": {"name": "life"}}
        config = dict(mode=mode, grid=np.array([0., 1.]), end=.5,
                      overhead=0., multiplier=1., cutoff=1.)
        sim = SimpleNamespace(
            TimeKeeping=SimpleNamespace(currentTimeNorm=0 * u.day),
            starVisits=np.zeros(2, dtype=int),
            koMaps={"life": np.ones((2, 2), dtype=bool)},
            _life_scheduling_config=config,
        )

        def initialize(*, ayo_candidate_limit, temporal_only):
            self.assertTrue(temporal_only)

        sim._initialize_life_planning = initialize
        scheduling.configure_life_chronological_policy(
            sim, policy="mgg", objective="P", _temporal_mgg=(stars, "hash", None))
        self.assertEqual(config["temporal_cache_config_hash"], "hash")
        self.assertEqual(config["temporal_mgg_diagnostics"]["planned_P"], 1.)
        visits = config["windowed_visits"]
        first = scheduling._select_life_action(sim, visits[0].departure, frozenset())
        self.assertEqual(first[0], visits[0].star)
        config["covered"] |= config["temporal_counts"][first[0]] > 0
        second = scheduling._select_life_action(
            sim, visits[1].departure, frozenset({first[0]}))
        self.assertEqual(second[0], visits[1].star)
        self.assertEqual(second[3], .5)


class TestLocalZodiPlanningSelector(unittest.TestCase):
    def test_default_static_and_validation(self):
        with patch("EXOSIMS.Prototypes.SurveySimulation.SurveySimulation.__init__",
                   autospec=True) as parent:
            def initialize(obj, **kwargs):
                obj._outspec = {}
            parent.side_effect = initialize
            ss = LIFESurveySimulation()
        self.assertEqual(ss.LIFE_local_zodi_planning, "static")
        self.assertEqual(ss._outspec["LIFE_local_zodi_planning"], "static")
        self.assertIsNone(ss._life_temporal_input_specs)
        for mode in ("invalid", "dynamic"):
            with self.assertRaises(ValueError):
                LIFESurveySimulation(LIFE_local_zodi_planning=mode)

    def test_dynamic_input_and_dispatch(self):
        with patch("EXOSIMS.Prototypes.SurveySimulation.SurveySimulation.__init__",
                   autospec=True) as parent:
            def initialize(obj, **kwargs):
                obj._outspec = {}
            parent.side_effect = initialize
            ss = LIFESurveySimulation(
                LIFE_local_zodi_planning="dynamic",
                life_temporal_cache_dir="/tmp/temporal",
                life_temporal_cache_config_hash="a" * 64,
                missionLife=1,
            )
        self.assertEqual(ss._life_temporal_input_specs["missionLife"], 1)
        self.assertEqual(ss._outspec["LIFE_local_zodi_planning"], "dynamic")
        for policy in ("ayo", "slsqp", "linearj"):
            with self.assertRaises(NotImplementedError):
                ss.configure_life_chronological_policy(policy=policy)
        with patch.object(scheduling, "_load_temporal_planning", return_value="binding") as load, \
                patch.object(scheduling, "configure_life_chronological_policy") as configure:
            ss.configure_life_chronological_policy(policy="mgg", objective="P")
        load.assert_called_once()
        self.assertEqual(configure.call_args.kwargs["_temporal_mgg"], "binding")
        self.assertEqual(configure.call_args.kwargs["objective"], "P")
        with self.assertRaisesRegex(RuntimeError, "Configure temporal MGG"):
            ss.run_sim()

    def test_static_dispatch_does_not_load_temporal_cache(self):
        ss = LIFESurveySimulation.__new__(LIFESurveySimulation)
        ss.LIFE_local_zodi_planning = "static"
        with patch.object(scheduling, "_load_temporal_planning") as load, \
                patch.object(scheduling, "configure_life_chronological_policy") as configure:
            ss.configure_life_chronological_policy(policy="ayo")
        load.assert_not_called()
        self.assertNotIn("_temporal_mgg", configure.call_args.kwargs)

    def test_specs_gate_allows_only_nonphysical_selector_and_defaults(self):
        original = {"missionLife": 1, "modules": {"SurveyEnsemble": "parallel"}}
        current = {"missionLife": 1, "modules": {"SurveyEnsemble": " "},
                   "nopar": True, "ntFlux": 1, "LIFE_local_zodi_planning": "dynamic"}
        _validate_specs(original, current)
        current["ntFlux"] = 2
        with self.assertRaises(ValueError):
            _validate_specs(original, current)


class TestFlexibleTemporalMGG(unittest.TestCase):
    @staticmethod
    def star(sid, rates, times, owners=None, n=3):
        rates = np.asarray(rates, float)
        owners = np.arange(n) if owners is None else np.asarray(owners, dtype=int)
        sizes = np.bincount(owners, minlength=n)
        offsets = np.r_[0, np.cumsum(sizes)]
        slots = np.arange(len(owners))-np.repeat(offsets[:-1], sizes)
        return TemporalStar(sid, sid, str(sid), np.arange(n), offsets, owners,
                            slots, (TemporalWindow(np.array(times), rates/86400),))

    def test_constant_reference_original_parity(self):
        # Actual generalized candidate search, not delegation to static MGG.
        rng = np.random.default_rng(731)
        for objective in ("E", "P"):
            for trial in range(12):
                matrices = [rng.uniform(.1, 2., (3, 2)) for _ in range(4)]
                for m in matrices:
                    m[rng.random(m.shape) < .3] = np.inf
                windows = [np.array([[0., 4.]]), np.array([[.4, 2.7]]),
                           np.array([[0., 3.5]]), np.array([[1., 4.]])]
                stars = []
                for i, m in enumerate(matrices):
                    rates = np.divide(1., m.ravel(), out=np.zeros(6),
                                      where=np.isfinite(m.ravel()))
                    stars.append(self.star(i, [rates, rates], windows[i][0],
                                           owners=[0, 0, 1, 1, 2, 2]))
                common = dict(overhead=.17, multiplier=1.3, cutoff=2.)
                a, va = allocate_windowed_greedy(
                    [m+1e-10 for m in matrices], windows, 3.9,
                    objective=objective, **common)
                b, vb, cb, diag = allocate_temporal_mgg(
                    stars, windows, 3.9, snr=1., objective=objective,
                    constant_reference_matrices=matrices, **common)
                np.testing.assert_array_equal(a, b)
                self.assertEqual(va, vb)
                for i, m in enumerate(matrices):
                    np.testing.assert_array_equal(cb[i], np.count_nonzero(m<=a[i], axis=1))
                self.assertEqual(diag["planned_E"], cb.sum()/3)
                self.assertEqual(diag["planned_P"], np.mean(np.any(cb>0, axis=0)))

    def test_repacking_loses_previous_detection_and_recomputes_joint_coverage(self):
        a = self.star(0, [[40,0,0],[0,0,0],[0,0,0]], [0,.1,.24])
        b = self.star(1, [[0,1/.18,1/.18]]*2, [0,.2])
        windows = [[[0,.24]], [[0,.2]]]
        for objective in ("E", "P"):
            _, visits, counts, diag = allocate_temporal_mgg(
                [a,b], windows, .24, snr=1., objective=objective)
            self.assertEqual([v.star for v in visits], [1,0])
            np.testing.assert_array_equal(counts, [[0,0,0],[0,1,1]])
            trace = diag["accepted_trace"]
            self.assertEqual(trace[0]["star"], 0)
            self.assertEqual(trace[1]["shifted_visits"], 1)
            self.assertEqual(trace[1]["delta_E_count"], 1)
            self.assertEqual(trace[1]["delta_P_universes"], 1)
            self.assertEqual(diag["planned_P"], 2/3)
            for v in visits:
                np.testing.assert_array_equal(counts[v.star], [a,b][v.star].counts(v.start,v.exposure,1.))

    def test_probability_never_traded_for_extra_planets(self):
        a = self.star(0, [[40,40,0],[0,0,0],[0,0,0]], [0,.1,.24])
        b = self.star(1, [[1/.18]*3]*2, [0,.2], owners=[2,2,2])
        windows = [[[0,.24]], [[0,.2]]]
        _, ve, ce, _ = allocate_temporal_mgg([a,b], windows, .24, snr=1., objective="E")
        _, vp, cp, _ = allocate_temporal_mgg([a,b], windows, .24, snr=1., objective="P")
        self.assertEqual([v.star for v in ve], [1,0])
        self.assertEqual(ce.sum(), 3)
        self.assertEqual([v.star for v in vp], [0])
        self.assertEqual(np.count_nonzero(cp.sum(axis=0)), 2)

    def test_later_window_and_charged_exposure(self):
        # No detection in the first short window; use a later one.
        star = self.star(0, [[0,0,0],[0,0,0]], [0,.2])
        later = TemporalWindow(np.array([1.,3.]), np.array([[4.,0.,0.]]*2)/86400)
        from dataclasses import replace
        star = replace(star, windows=star.windows+(later,))
        _, visits, counts, _ = allocate_temporal_mgg(
            [star], [[[0,.2],[1,3]]], 2., snr=1., overhead=.1, multiplier=1.5)
        self.assertEqual(len(visits),1)
        self.assertEqual(visits[0].start,1.)
        self.assertLessEqual(visits[0].end,2.)
        np.testing.assert_array_equal(counts, [[1,0,0]])

    def test_deadline_has_no_successful_partial_plan(self):
        star = self.star(0, [[4,0,0]]*2, [0.,1.])
        with self.assertRaises(TimeoutError) as cm:
            allocate_temporal_mgg([star], [[[0,1]]], 1., snr=1., max_seconds=1e-12)
        self.assertIn("candidate_evaluations", cm.exception.diagnostics)

    def test_invalid_parity_reference_rejected(self):
        star = self.star(0, [[4,0,0]]*2, [0.,1.])
        with self.assertRaisesRegex(ValueError, "do not match"):
            allocate_temporal_mgg([star], [[[0,1]]], 1., snr=1.,
                                  constant_reference_matrices=[np.ones((3,1))])


class TestGuidedTemporalSwap(unittest.TestCase):
    @staticmethod
    def star(fn):
        return SimpleNamespace(universe_ids=np.arange(4), counts=fn)

    def run_case(self, objective="E", top_k=3, native_check=None):
        # Unequal fixed durations, compact schedule; swapping changes both starts.
        stars = [
            self.star(lambda t,e,s: np.array([0,1,0,0] if t < 2 else [1,1,1,0])),
            self.star(lambda t,e,s: np.array([1,0,0,0])),
        ]
        windows = [np.array([[0., 5.]])]*2
        alloc = np.array([1., 2.])
        start = scheduling.pack_window_order(alloc, [0,1], windows, 5., .25, 1.)
        result = scheduling.guided_swap_refinement(
            start, stars, windows, 5., snr=5., objective=objective,
            overhead=.25, top_k=top_k, native_check=native_check)
        return start, result

    def test_unequal_duration_swap_and_exact_score(self):
        for objective in ("E","P"):
            for top_k in (3,5):
                start, (plan,total,metrics,trace) = self.run_case(objective, top_k)
                self.assertEqual([v.star for v in plan], [1,0])
                self.assertEqual({v.star:v.exposure for v in plan},
                                 {v.star:v.exposure for v in start})
                np.testing.assert_array_equal(total,[2,1,1,0])
                self.assertEqual(metrics["accepted"],1)
                self.assertEqual(metrics["attempted_targets"],6)
                self.assertLessEqual(metrics["full_swap_trials"],6*top_k)
                self.assertEqual(len(trace),1)

    def test_native_rejection(self):
        start,(plan,total,metrics,_) = self.run_case(
            native_check=lambda v: v.star != 0 or v.start < 2.)
        self.assertEqual(start,plan)
        self.assertGreater(metrics["native_rejections"],0)

    def test_probability_uses_joint_not_local_counts(self):
        # A gets more local detections late, but those universes are already
        # covered by B. The swap would lose mission-wide coverage.
        stars = [self.star(lambda t,e,s: np.array([0,0,1,0] if t < 1 else [1,1,0,0])),
                 self.star(lambda t,e,s: np.array([1,1,0,0]))]
        windows = [np.array([[0.,3.]])]*2
        visits = scheduling.pack_window_order(np.ones(2),[0,1],windows,3.,0.,1.)
        for objective,expected in (("E",[1,0]),("P",[0,1])):
            plan,_,_,_ = scheduling.guided_swap_refinement(
                visits,stars,windows,3.,snr=5.,objective=objective)
            self.assertEqual([v.star for v in plan],expected)

    def test_infeasible_order_and_identity(self):
        stars = [self.star(lambda t,e,s: np.ones(4,dtype=int)) for _ in range(2)]
        windows = [np.array([[0.,1.]]),np.array([[1.,2.]])]
        visits = scheduling.pack_window_order(np.ones(2),[0,1],windows,2.,0.,1.)
        plan,_,metrics,_ = scheduling.guided_swap_refinement(
            visits,stars,windows,2.,snr=5.)
        self.assertEqual(plan,visits)
        self.assertEqual(metrics["full_swap_trials"],0)
        stars[1].universe_ids = np.array([1,0,2,3])
        with self.assertRaises(ValueError):
            scheduling.guided_swap_refinement(visits,stars,windows,2.,snr=5.)

    def test_constant_background_and_empty_plan(self):
        stars = [self.star(lambda t,e,s: np.array([1,0,1,0])) for _ in range(2)]
        windows = [np.array([[0.,4.]])]*2
        visits = scheduling.pack_window_order(np.ones(2),[0,1],windows,4.,.1,1.5)
        for case in (visits,()):
            plan,total,metrics,_ = scheduling.guided_swap_refinement(
                case,stars,windows,4.,snr=5.,overhead=.1,multiplier=1.5)
            self.assertEqual(case,plan)
            self.assertEqual(metrics["accepted"],0)
            np.testing.assert_array_equal(total,[len(case),0,len(case),0])

    def test_top_k_limits_and_three_passes(self):
        stars = [self.star(lambda t,e,s: np.array([1,0,0,1])) for _ in range(6)]
        windows = [np.array([[0.,8.]]) for _ in stars]
        visits = scheduling.pack_window_order(np.ones(6),list(range(6)),windows,8.,0.,1.)
        for k in (3,5):
            plan,_,metrics,_ = scheduling.guided_swap_refinement(
                visits,stars,windows,8.,snr=5.,top_k=k)
            self.assertEqual(plan,visits)
            self.assertEqual(metrics["full_swap_trials"],3*6*k)
            self.assertEqual(metrics["guide_nodes"],3*6*17)
            self.assertEqual(metrics["accepted"],0)

    def test_real_temporal_window_integration(self):
        def make(sid, rates):
            return TemporalStar(sid,sid,str(sid),np.arange(4),np.arange(5),
                                np.arange(4),np.zeros(4,dtype=int),
                                (TemporalWindow(np.array([0.,2.,4.]),rates/86400),))
        a=make(0,np.array([[0.,0.,0.,0.],[0.,0.,0.,0.],[4.,4.,4.,4.]]))
        b=make(1,np.ones((3,4))*4.)
        windows=[np.array([[0.,4.]])]*2
        initial=scheduling.pack_window_order(np.array([1.,2.]),[0,1],
                                            windows,4.,0.,1.)
        plan,total,metrics,_=scheduling.guided_swap_refinement(
            initial,(a,b),windows,4.,snr=1.,top_k=3)
        self.assertEqual([v.star for v in plan],[1,0])
        np.testing.assert_array_equal(total,[2,2,2,2])
        self.assertEqual(metrics["accepted"],1)

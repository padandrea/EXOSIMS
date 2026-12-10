"""Unit tests for LIFE scheduling algorithms."""

import unittest

import numpy as np

from EXOSIMS.util.LIFEScheduling import (
    allocate_ayo,
    allocate_greedy,
    exact_joint_probability,
    mission_reward,
    smooth_joint_probability,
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

        self.assertAlmostEqual(
            mission_reward(b, "E", covered), 0.4
        )
        self.assertAlmostEqual(
            mission_reward(c, "E", covered), 0.4
        )

        self.assertAlmostEqual(
            mission_reward(b, "P", covered), 0.0
        )
        self.assertAlmostEqual(
            mission_reward(c, "P", covered), 0.4
        )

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

        allocation = allocate_greedy(
            matrices, 3.0, "P"
        )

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

        allocation = allocate_greedy(
            matrices, 10.0, "E", cutoff=1.5
        )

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
        thresholds = np.array([
            [1, 1, np.inf, np.inf],
            [1, 1, np.inf, np.inf],
            [np.inf, np.inf, 1, 1],
        ])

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

        np.testing.assert_allclose(
            gradient, [0.75, 0.75]
        )

        np.testing.assert_allclose(
            losses, [0.25, 0.25]
        )

    def test_gradient_against_finite_differences(self):
        thresholds = np.array([
            [1.0, 2.0, np.inf],
            [1.4, 1.6, 2.5],
            [2.1, np.inf, 1.9],
        ])

        t = np.array([1.2, 1.7, 2.0])
        width = 1.0
        eps = 1e-6

        p, gradient, losses = smooth_joint_probability(
            t, thresholds, width
        )

        numerical = np.zeros(t.size)

        for i in range(t.size):
            plus = t.copy()
            minus = t.copy()

            plus[i] += eps
            minus[i] -= eps

            p_plus = smooth_joint_probability(
                plus, thresholds, width
            )[0]

            p_minus = smooth_joint_probability(
                minus, thresholds, width
            )[0]

            numerical[i] = (
                p_plus - p_minus
            ) / (2.0 * eps)

            removed = t.copy()
            removed[i] = 0.0

            p_removed = smooth_joint_probability(
                removed, thresholds, width
            )[0]

            self.assertAlmostEqual(
                losses[i], p - p_removed
            )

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

        np.testing.assert_allclose(
            gradient, [0.0, 0.0]
        )

        np.testing.assert_allclose(
            losses, [0.5, 0.0]
        )

        p, gradient, losses = smooth_joint_probability(
            [3.0, 3.0], thresholds, width=1.0
        )

        self.assertAlmostEqual(p, 1.0)

        np.testing.assert_allclose(losses, [0, 0])

    def test_exact_limit_and_empty_populations(self):
        thresholds = np.array([
            [1.0, 2.0, np.inf],
            [np.inf, 0.5, 2.0],
        ])

        t = np.array([1.25, 0.75])

        p, gradient, losses = smooth_joint_probability(
            t, thresholds, width=0.1
        )

        self.assertAlmostEqual(
            p, exact_joint_probability(t, thresholds)
        )

        p, gradient, losses = smooth_joint_probability(
            [0, 0], thresholds, width=1.0
        )

        self.assertEqual(p, 0.0)
        np.testing.assert_array_equal(gradient, [0, 0])

        p, gradient, losses = smooth_joint_probability(
            [], np.empty((0, 3)), width=1.0
        )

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
                    smooth_joint_probability(
                        [1], [[1]], width
                    )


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

            rewards = np.arange(
                1, times.size + 1
            ) / row.size

            cumulative = np.searchsorted(
                times, edges, side="right"
            ) / row.size

            curves.append(
                PchipInterpolator(
                    edges * 86400.0,
                    cumulative,
                    extrapolate=False,
                )
            )

            options.append(
                (times, rewards, rewards / times)
            )

        return curves, options

    def test_ayo_joint_probability_sacrifice(self):
        """Sacrifice redundant rather than complementary targets."""
        thresholds = np.array([
            [np.inf, np.inf, 1.1, 1.1],
            [1.1, 1.1, np.inf, np.inf],
            [1.1, 1.1, np.inf, np.inf],
        ])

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

        self.assertEqual(
            np.count_nonzero(e), 2
        )

        self.assertEqual(
            np.count_nonzero(p), 2
        )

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
            charged = (
                np.sum(allocation)
                + 0.05 * np.count_nonzero(allocation)
            )

            self.assertLessEqual(
                charged, 2.7 + 1e-9
            )

    def test_ayo_expected_yield_fallback(self):
        """Extend exposures without reducing joint probability."""
        for thresholds, expected_probability in (
            (np.array([[1.1, 1.1]]), 1.0),
            (np.array([[1.1, np.inf]]), 0.5),
        ):
            with self.subTest(
                probability=expected_probability
            ):
                curves, options = self.make_inputs(thresholds)

                times = np.array([1.1, 2.0])

                rewards = np.array([
                    expected_probability,
                    2.0 * expected_probability,
                ])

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

                self.assertAlmostEqual(
                    allocation[0], 2.0
                )

                self.assertAlmostEqual(
                    exact_joint_probability(
                        allocation, thresholds
                    ),
                    expected_probability,
                )

                charged = (
                    np.sum(allocation)
                    + 0.1 * np.count_nonzero(allocation)
                )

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
                        thresholds=(
                            thresholds
                            if objective == "P"
                            else None
                        ),
                    )

                    self.assertAlmostEqual(
                        exact_joint_probability(
                            allocation, thresholds
                        ),
                        expected_probability,
                    )

                    charged = (
                        1.5 * allocation.sum()
                        + 0.1
                        * np.count_nonzero(allocation)
                    )

                    self.assertLessEqual(
                        charged, budget + 1e-9
                    )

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

        np.testing.assert_array_equal(
            allocation, np.zeros(3)
        )

    def test_ayo_probability_overhead_and_multiplier(self):
        thresholds = np.array([
            [1.1, np.inf],
            [np.inf, 1.1],
        ])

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

        charged = (
            1.5 * np.sum(allocation)
            + 0.2 * np.count_nonzero(allocation)
        )

        self.assertLessEqual(
            charged, 4.2 + 1e-9
        )

        self.assertAlmostEqual(
            exact_joint_probability(
                allocation, thresholds
            ),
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

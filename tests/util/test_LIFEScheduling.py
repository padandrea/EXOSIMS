"""Unit tests for LIFE scheduling algorithms."""

import unittest

import numpy as np

from EXOSIMS.util.LIFEScheduling import allocate_greedy, mission_reward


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

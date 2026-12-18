"""Temporal MGG reservation and aligned probability regressions."""
import unittest
import numpy as np

from EXOSIMS.util.LIFETemporalDetectionCache import TemporalStar, TemporalWindow
from EXOSIMS.util.LIFETemporalMGG import (
    allocate_temporal_mgg, _validate_specs,
)


def star(sid, rates, window=(0., 10.)):
    rates = np.asarray(rates, float)
    n = rates.shape[1]
    return TemporalStar(sid, sid, str(sid), np.arange(n), np.arange(n + 1),
                        np.arange(n), np.zeros(n, dtype=int),
                        (TemporalWindow(np.array(window), rates / 86400),))


class TestTemporalMGG(unittest.TestCase):
    def test_mission_probability_not_star_local(self):
        stars = [star(0, [[10, 0], [10, 0]]),
                 star(1, [[5, 0], [5, 0]]),
                 star(2, [[0, 4], [0, 4]])]
        windows = [[[0, 10]]] * 3
        _, ve, ce, de = allocate_temporal_mgg(stars, windows, .36, snr=1, objective="E")
        _, vp, cp, dp = allocate_temporal_mgg(stars, windows, .36, snr=1, objective="P")
        self.assertEqual([v.star for v in ve], [0, 1])
        self.assertEqual([v.star for v in vp], [0, 2])
        self.assertEqual(de["planned_P"], .5)
        self.assertEqual(dp["planned_P"], 1.)
        self.assertEqual(ce.sum(), cp.sum())

    def test_native_keepout_overhead_and_multiplier(self):
        stars = [star(0, [[1], [1]], (0., 5.))]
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
        stars = [star(0, [[0], [4]], (0., 4.))]
        _, early, _, _ = allocate_temporal_mgg(stars, [[[0., 4.]]], 4., snr=1.)
        _, late, _, _ = allocate_temporal_mgg(stars, [[[2., 4.]]], 4., snr=1.)
        self.assertAlmostEqual(early[0].exposure, np.sqrt(2))
        self.assertAlmostEqual(late[0].exposure, np.sqrt(6.) - 2)

    def test_no_revisits_and_reserved_start(self):
        stars = [star(0, [[4, 1], [4, 1]], (2., 6.)),
                 star(1, [[2, 0], [2, 0]], (0., 5.))]
        _, visits, _, _ = allocate_temporal_mgg(stars, [[[2, 6]], [[0, 5]]],
                                               6., snr=1., overhead=.1)
        self.assertEqual(len({v.star for v in visits}), len(visits))
        self.assertEqual(next(v for v in visits if v.star == 0).start, 2.)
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

        stars = [star(0, [[10, 0], [10, 0]], (0., 1.)),
                 star(1, [[0, 4], [0, 4]], (0., 1.))]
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

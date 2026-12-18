"""Synthetic cache schema and analytic integration regressions."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from EXOSIMS.util.LIFEDetectionCache import (
    LIFEDetectionCache, LIFETemporalDetectionCache, TemporalWindow, file_sha256,
)


def make_cache(root):
    root = Path(root)
    (root / "cache").mkdir()
    (root / "checkpoints").mkdir()
    (root / "input_specs.json").write_text("{}")
    p = dict(schema=1, stars=2, universes=3, nodes_per_window=3,
             planet_geometry="fixed", local_zodi_model="darwinsim", accuracy_gate_pct=.1,
             inputs={"mission_specs": {"sha256": file_sha256(root / "input_specs.json")},
                     "specs.completeness_specs.ppop_catalog": {"sha256": "pop"},
                     "specs.catalogpath": {"sha256": "cat"}})
    fingerprint = hashlib.sha256(json.dumps(p, sort_keys=True,
                                            separators=(",", ":")).encode()).hexdigest()
    for i, sid in enumerate((9, 4)):
        arrays = dict(star_index=i, ppop_star_id=sid, star_name=f"Star {sid}",
                      window_count=2 if i == 0 else 0,
                      universe_ids=np.arange(3, dtype=np.int64),
                      offsets=np.array([0, 2, 2, 3], dtype=np.int64),
                      owner_ids=np.array([0, 0, 2], dtype=np.int64),
                      planet_slots=np.array([0, 1, 0], dtype=np.int64))
        if i == 0:
            for j, start in enumerate((0., 5.)):
                arrays[f"times_{j}"] = np.array([start, start + 1, start + 2])
                arrays[f"rates_{j}"] = np.array([[1., 0., 0.],
                                                [1., 2., 0.],
                                                [1., 0., 0.]]) / 86400
        path = root / "cache" / f"star_{i:03d}_nodes_3.npz"
        np.savez_compressed(path, **arrays)
        c = dict(config_hash=fingerprint, star_index=i, ppop_star_id=sid,
                 star=f"Star {sid}", population_sha256="pop", universes=3,
                 nodes=3, quality_pass=True, planets=3, population_planets=6,
                 windows=2 if i == 0 else 0, bytes=path.stat().st_size,
                 sha256=file_sha256(path))
        (root / "checkpoints" / f"star_{i:03d}.json").write_text(json.dumps(c))
    m = dict(status="passed", config_hash=fingerprint, provenance=p,
             summary=dict(completed_stars=2, total_stars=2, planets=6, windows=2,
                          observable_stars=1, failed_accuracy_stars=[], max_error_pct=.01))
    (root / "manifest.json").write_text(json.dumps(m))
    return fingerprint


class TestTemporalCache(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.fp = make_cache(self.root)
        self.cache = LIFETemporalDetectionCache(self.root,
                                                expected_config_hash=self.fp,
                                                max_loaded_stars=1)

    def test_identity_and_empty_system(self):
        star = self.cache.load(9, name="Star 9")
        np.testing.assert_array_equal(star.universe_ids, [0, 1, 2])
        np.testing.assert_array_equal(star.counts(0, 1, 1), [2, 0, 0])
        np.testing.assert_array_equal(star.first_detection_times(
            star.detection_times(0, 1)), [1, np.inf, np.inf])
        self.assertFalse(star.owner_ids.flags.writeable)
        self.assertEqual(self.cache.load(4).windows, ())
        self.assertIsNot(self.cache.load(9), star)

    def test_exact_piecewise_inversion(self):
        star = self.cache.load(9)
        np.testing.assert_allclose(star.detection_times(0, 0.5),
                                   [.25, .5, np.inf])
        np.testing.assert_allclose(star.detection_times(1, np.sqrt(.75)),
                                   [.75, .5, np.inf])
        np.testing.assert_allclose(star.integrated_snr(.5, 1),
                                   np.sqrt([1, 1.5, 0]))
        np.testing.assert_allclose(star.detection_times(5, 1, .5),
                                   [np.inf, np.inf, np.inf])
        for start in (0., .1, .9, 1.3, 5.5):
            for snr in (.1, .5, .9):
                t = star.detection_times(start, snr)
                for p in np.flatnonzero(np.isfinite(t)):
                    self.assertAlmostEqual(star.integrated_snr(start, t[p])[p],
                                           snr, places=12)

    def test_constant_and_zero_rates(self):
        w = TemporalWindow(np.array([0., 10.]), np.array([[2., 0.], [2., 0.]]))
        np.testing.assert_allclose(w.detection_times(2., 5.),
                                   [25 / 2 / 86400, np.inf])
        np.testing.assert_array_equal(w.information(2., 0.), [0., 0.])

    def test_reject_gaps(self):
        star = self.cache.load(9)
        for start, duration in ((1.9, .2), (2.5, .1), (0., -1.)):
            with self.assertRaises(ValueError):
                star.integrated_snr(start, duration)
        with self.assertRaises(ValueError):
            self.cache.load(4).detection_times(0, 5)

    def test_fingerprint_and_checksum(self):
        with self.assertRaises(ValueError):
            LIFETemporalDetectionCache(self.root, expected_config_hash="wrong")
        with self.assertRaises(ValueError):
            self.cache.load(9, name="wrong")
        path = self.root / "cache/star_000_nodes_3.npz"
        path.write_bytes(path.read_bytes() + b"bad")
        with self.assertRaises(ValueError):
            self.cache.load(9)

    def test_owner_reordering_even_with_updated_checksum(self):
        path = self.root / "cache/star_000_nodes_3.npz"
        with np.load(path, allow_pickle=False) as data:
            arrays = dict(data)
        arrays["owner_ids"] = np.array([2, 0, 0], dtype=np.int64)
        np.savez_compressed(path, **arrays)
        cp = self.root / "checkpoints/star_000.json"
        c = json.loads(cp.read_text())
        c.update(bytes=path.stat().st_size, sha256=file_sha256(path))
        cp.write_text(json.dumps(c))
        cache = LIFETemporalDetectionCache(self.root, expected_config_hash=self.fp)
        with self.assertRaises(ValueError):
            cache.load(9)


class TestStaticDetectionCache(unittest.TestCase):
    def test_static_roundtrip_and_corruption(self):
        with tempfile.TemporaryDirectory() as directory:
            cache = LIFEDetectionCache(directory)
            inputs = {"example": "static"}
            matrix = np.array([[1., np.inf], [2., 3.]])
            self.assertIsNone(cache.load(inputs, 2))
            result = cache.store(inputs, matrix, 2)
            np.testing.assert_array_equal(result, matrix)
            self.assertFalse(result.flags.writeable)
            np.testing.assert_array_equal(cache.load(inputs, 2), matrix)
            with self.assertRaises(ValueError):
                cache.store(inputs, matrix * 2, 2)

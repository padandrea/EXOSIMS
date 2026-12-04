"""Focused unittest checks for LIFE stellar properties and blackbody fluxes.

Run from the root of EXOSIMS:
    python -m unittest discover -s tests/TargetList -p 'test_LIFETargetList.py' -v

Optional cached-LTC4 physical-catalog integration check:
    LIFE_LTC4_INTEGRATION=1 python -m unittest discover -s tests/TargetList -p 'test_LIFETargetList.py' -v
"""

import json
import os
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import astropy.units as u
import numpy as np
import pandas as pd
from astropy.constants import c, h
from astropy.modeling.physical_models import BlackBody
from unittest.mock import patch

from astropy.coordinates import BarycentricMeanEcliptic, SkyCoord
from astropy.time import Time
from EXOSIMS.Completeness.LIFECompleteness import LIFECompleteness
from EXOSIMS.MissionSim import MissionSim
from EXOSIMS.Observatory.LIFEObservatory import LIFEObservatory
from EXOSIMS.OpticalSystem.LIFEOpticalSystem import LIFEOpticalSystem
from EXOSIMS.PlanetPhysicalModel.LIFEPlanetPhysicalModel import (
    LIFEPlanetPhysicalModel,
)
from EXOSIMS.Prototypes.TargetList import TargetList
from EXOSIMS.SimulatedUniverse.LIFESimulatedUniverse import (
    LIFESimulatedUniverse,
)
from EXOSIMS.SurveySimulation.LIFESurveySimulation import (
    LIFESurveySimulation,
)
from EXOSIMS.TargetList.LIFETargetList import LIFETargetList
from EXOSIMS.ZodiacalLight.LIFEZodiacalLight import LIFEZodiacalLight


class TestLIFETargetList(unittest.TestCase):
    """Unit tests for LIFE stellar fluxes and physical catalog properties."""

    @staticmethod
    def make_list():
        """Build a minimal fixture without running the incomplete full constructor."""
        tl = object.__new__(LIFETargetList)
        tl.nStars = 3
        tl.Teff = np.array([5772.0, 5772.0, 4500.0]) * u.K
        tl.radius = np.array([1.0, 2.0, 0.7]) * u.Rsun
        tl.dist = np.array([10.0, 10.0, 15.0]) * u.pc
        tl.star_fluxes = {}
        return tl

    @staticmethod
    def flat_mode(lower_nm=4000.0, upper_nm=18500.0):
        """Create a flat-throughput LIFE observing mode."""
        return {
            "hex": "life-test-flat",
            "LIFE_lambda_min": lower_nm,
            "LIFE_lambda_max": upper_nm,
            "bandpass": lambda wavelength: np.ones(wavelength.size),
        }

    def test_independent_reference_context(self):
        """Use explicit mission geometry without an Observatory instance."""
        tl = self.make_list()

        tl.OpticalSystem = object.__new__(LIFEOpticalSystem)
        tl.coords = SkyCoord(
            ra=[0.0, 45.0, 90.0] * u.deg,
            dec=[0.0, 20.0, 40.0] * u.deg,
            distance=tl.dist,
            frame="icrs",
        )

        angles = np.array([0.0, 60.0, 120.0]) * u.deg

        context_provider = tl.make_life_reference_context(
            LIFEObservatory,
            nulling_baseline=20.0 * u.m,
            baseline_ratio=6.0,
            nulling_baseline_range=(10.0, 100.0),
            imaging_baseline_range=None,
            rotation_angles=angles,
            temperature=288.0 * u.K,
            position_angle=0.0 * u.deg,
            nEZ=3.0,
            local_zodi_longitude=135.0 * u.deg,
            detector_pixels_per_output=3.0,
            sky_positions=None,
            pixel_solid_angles=None,
        )

        mode = {
            "LIFE_background_method": "fourier",
            "LIFE_exozodi_method": "hankel_log",
            "LIFE_local_zodi_method": "analytic",
            "LIFE_fov_boundary": "circle",
            "LIFE_fov_taper": "none",
        }

        first = context_provider(tl, 0, None, None, mode, None)
        second = context_provider(tl, 1, None, None, mode, None)

        expected_positions = LIFEObservatory.calculate_collector_positions(
            angles,
            nulling_baseline=20.0 * u.m,
            baseline_ratio=6.0,
            nulling_baseline_range=(10.0, 100.0),
            imaging_baseline_range=None,
        )

        np.testing.assert_allclose(
            first["collector_positions"].to_value(u.m),
            expected_positions.to_value(u.m),
        )

        self.assertEqual(
            first["collector_positions"].shape,
            (3, 4, 2),
        )

        self.assertEqual(first["nEZ"], 3.0)
        self.assertEqual(first["temperature"], 288.0 * u.K)

        expected_latitude = tl.coords[1].transform_to(BarycentricMeanEcliptic()).lat

        self.assertAlmostEqual(
            second["local_zodi_latitude"].to_value(u.deg),
            expected_latitude.to_value(u.deg),
        )

        # Conventional scalar exozodi inputs must not alter
        # the explicitly configured reference dust level.
        legacy_JEZ = 100.0 * u.photon / (u.s * u.m**2 * u.arcsec**2)

        legacy_context = context_provider(tl, 0, None, legacy_JEZ, mode, None)

        self.assertEqual(legacy_context["nEZ"], first["nEZ"])

        # Grid integration must not silently use a missing grid.
        with self.assertRaisesRegex(ValueError, "Grid integration requires"):
            context_provider(tl, 0, None, None, {}, None)

    def test_reference_provider_from_mission_specs(self):
        """Connect mission specifications to the physical spectral provider."""
        tl = self.make_list()
        tl._outspec = {}
        tl.L = np.array([1.0, 4.0, 0.25])

        tl.diameter = 2.0 * (tl.radius / tl.dist).decompose().value * u.rad

        tl.StarCatalog = SimpleNamespace(
            Name=np.array(["Star A", "Star B", "Star C"]),
            coords=SkyCoord(
                ra=[0.0, 45.0, 90.0] * u.deg,
                dec=[0.0, 20.0, 40.0] * u.deg,
                distance=tl.dist,
                frame="icrs",
            ),
            _outspec={},
        )

        tl.catalog_atts = ["Name", "coords"]
        tl.required_catalog_atts = ["Name", "coords"]

        tl.ZodiacalLight = LIFEZodiacalLight(verbose=False)
        tl.PlanetPhysicalModel = LIFEPlanetPhysicalModel(verbose=False)

        tl.OpticalSystem = LIFEOpticalSystem(
            pupilDiam=3.0,
            obscurFac=0.0,
            scienceInstruments=[
                {
                    "name": "LIFE-spectrometer",
                    "QE": 0.7,
                    "optics": 0.8,
                }
            ],
            starlightSuppressionSystems=[
                {
                    "name": "nuller",
                    "lam": 10000,
                    "optics": 0.75,
                }
            ],
            observingModes=[
                {
                    "instName": "LIFE-spectrometer",
                    "systName": "nuller",
                    "SNR": 5.0,
                    "LIFE_lambda_min": 10000,
                    "LIFE_lambda_max": 12000,
                    "LIFE_background_method": "fourier",
                    "LIFE_exozodi_method": "hankel_log",
                    "LIFE_local_zodi_method": "analytic",
                    "LIFE_fov_boundary": "circle",
                    "LIFE_fov_taper": "none",
                }
            ],
            verbose=False,
        )

        config = {
            "rotation_angles_deg": [0, 60, 120],
            "temperature_K": 288.0,
            "position_angle_deg": 0.0,
            "nEZ": 3.0,
            "local_zodi_longitude_deg": 135.0,
            "detector_pixels_per_output": 3.0,
        }

        specs = {
            "modules": {"Observatory": "LIFEObservatory"},
            "nulling_baseline": 20.0,
            "baseline_ratio": 6.0,
            "nulling_baseline_range": [10.0, 100.0],
            "imaging_baseline_range": None,
            "life_reference_observation": config,
        }

        tl.populate_target_list(**specs)

        self.assertTrue(callable(tl.OpticalSystem.life_rate_provider))
        self.assertEqual(
            tl._outspec["life_reference_observation"],
            config,
        )

        mode = tl.OpticalSystem.observingModes[0]

        times = tl.OpticalSystem.calc_intTime(
            tl,
            np.array([0, 0]),
            None,
            None,
            np.array([15.0, 20.0]),
            100.0 * u.mas,
            mode,
        )

        self.assertEqual(times.shape, (2,))
        self.assertTrue(times.unit.is_equivalent(u.s))
        self.assertTrue(np.all(np.isfinite(times.value)))
        self.assertTrue(np.all(times.value > 0))
        self.assertGreater(times[1], times[0])

        tl.filter_mode = mode
        tl.int_dMag = np.array([20.0])
        tl.int_WA = np.array([100.0]) * u.mas
        tl.skipSaturationCalcs = True
        tl.scaleWAdMag = False
        tl.OpticalSystem.intCutoff = times[0] / 2

        # Reject completeness modules without LIFE population statistics.
        tl.Completeness = SimpleNamespace()

        with self.assertRaisesRegex(
            NotImplementedError,
            "physical population detection statistics",
        ):
            tl.calc_saturation_and_intCutoff_vals()

        tl.Completeness = object.__new__(LIFECompleteness)

        expected_completeness = np.array([0.25, 0.5, 0.75])

        with patch.object(
            tl.Completeness,
            "get_ppop_detection_statistics",
            return_value={
                "probability_at_least_one": expected_completeness,
                "expected_detections": np.array([0.5, 1.0, 1.5]),
            },
        ) as statistics:
            tl.calc_saturation_and_intCutoff_vals()

        statistics.assert_called_once()

        cutoff, target_list, indices, observing_mode = statistics.call_args.args

        self.assertEqual(cutoff, tl.OpticalSystem.intCutoff)
        self.assertIs(target_list, tl)
        self.assertIs(observing_mode, mode)

        np.testing.assert_array_equal(
            indices,
            np.arange(tl.nStars),
        )

        np.testing.assert_array_equal(
            tl.intCutoff_comp,
            expected_completeness,
        )

        np.testing.assert_array_equal(
            tl.int_dMag,
            np.full(tl.nStars, 20.0),
        )

        np.testing.assert_allclose(
            tl.int_WA.to_value(u.mas),
            np.full(tl.nStars, 100.0),
        )

        self.assertEqual(tl.int_tmin.shape, (tl.nStars,))
        self.assertEqual(tl.intCutoff_dMag.shape, (tl.nStars,))

        np.testing.assert_allclose(
            tl.int_tmin[0].to_value(u.s),
            times[1].to_value(u.s),
            rtol=1e-10,
        )

        self.assertGreater(
            tl.int_tmin[0],
            tl.OpticalSystem.intCutoff,
        )

        self.assertLess(tl.intCutoff_dMag[0], tl.int_dMag[0])

        cutoff_times = tl.OpticalSystem.calc_intTime(
            tl,
            np.arange(tl.nStars),
            None,
            None,
            tl.intCutoff_dMag,
            tl.int_WA,
            mode,
        )

        np.testing.assert_allclose(
            cutoff_times.to_value(u.s),
            np.full(
                tl.nStars,
                tl.OpticalSystem.intCutoff.to_value(u.s),
            ),
            rtol=1e-10,
        )

        self.assertTrue(np.isnan(tl.saturation_dMag).all())
        self.assertTrue(np.isnan(tl.saturation_comp).all())

        self.assertEqual(tl.intCutoff_comp.shape, (tl.nStars,))
        self.assertTrue(np.all(np.isfinite(tl.intCutoff_comp)))
        self.assertTrue(np.all(tl.intCutoff_comp >= 0))
        self.assertTrue(np.all(tl.intCutoff_comp <= 1))

        self.assertFalse(hasattr(tl, "int_comp"))

        for name in (
            "int_dMag",
            "int_WA",
            "saturation_dMag",
            "saturation_comp",
            "int_tmin",
            "intCutoff_dMag",
            "intCutoff_comp",
        ):
            self.assertIn(name, tl.catalog_atts)

        incomplete_specs = dict(specs)
        del incomplete_specs["nulling_baseline"]

        with self.assertRaisesRegex(ValueError, "explicit mission geometry"):
            tl.populate_target_list(**incomplete_specs)

    def test_catalog_attributes_do_not_require_optical_photometry(self):
        """Keep V-band fields optional and require physical LIFE inputs."""
        tl = self.make_list()
        tl.StarCatalog = SimpleNamespace(
            catalog_atts=[
                "Name",
                "L",
                "coords",
                "dist",
                "Binary_Cut",
                "Teff",
                "radius",
                "mass",
                "diameter",
                "Vmag",
                "BV",
                "MV",
                "BC",
            ]
        )
        tl.set_catalog_attributes()
        for name in ("Teff", "radius", "mass", "diameter"):
            self.assertIn(name, tl.required_catalog_atts)
        for name in ("Vmag", "BV", "MV", "BC"):
            self.assertNotIn(name, tl.required_catalog_atts)
            self.assertIn(name, tl.catalog_atts)

    def test_missing_physical_catalog_attribute_raises(self):
        """Reject a catalog missing essential LIFE physical properties."""
        tl = self.make_list()
        tl.StarCatalog = SimpleNamespace(
            catalog_atts=[
                "Name",
                "L",
                "coords",
                "dist",
                "Binary_Cut",
                "Teff",
                "radius",
                "mass",
            ]
        )
        with self.assertRaisesRegex(ValueError, "diameter"):
            tl.set_catalog_attributes()

    def test_photometry_is_not_synthesized(self):
        """Preserve missing optical magnitudes and source spectral labels."""
        tl = self.make_list()
        tl.fillPhotometry = False
        tl.fillMissingBandMags = False
        tl.Vmag = np.full(tl.nStars, np.nan)
        tl.BV = np.full(tl.nStars, np.nan)
        tl.Spec = np.array(["G2V", "M11", ""])
        tl.fillPhotometryVals()
        self.assertTrue(np.all(np.isnan(tl.Vmag)))
        self.assertTrue(np.all(np.isnan(tl.BV)))
        np.testing.assert_array_equal(tl.Spec, ["G2V", "M11", ""])

        tl.fillPhotometry = True
        with self.assertRaisesRegex(ValueError, "fillPhotometry=False"):
            tl.fillPhotometryVals()

    def test_catalog_stellar_mass_without_optical_magnitude(self):
        """Use supplied LTC4 masses without stochastic V-band inference."""
        tl = self.make_list()
        tl.mass = np.array([1.0, 0.3, 1.4]) * u.Msun
        tl.catalog_atts = ["mass"]
        tl.stellar_mass()
        np.testing.assert_allclose(tl.MsEst.to_value(u.Msun), [1.0, 0.3, 1.4])
        np.testing.assert_allclose(tl.MsTrue.to_value(u.Msun), [1.0, 0.3, 1.4])
        self.assertIn("MsEst", tl.catalog_atts)
        self.assertIn("MsTrue", tl.catalog_atts)

    def test_monochromatic_flux_matches_astropy_blackbody(self):
        """Reference calculation via an independent Astropy BlackBody model."""
        wavelengths = np.array([4.0, 10.0, 18.5, 20.0]) * u.um
        actual = LIFETargetList.blackbody_photon_flux_density(
            wavelengths,
            np.array([5772.0]) * u.K,
            np.array([1.0]) * u.Rsun,
            np.array([10.0]) * u.pc,
        )[0]

        bb = BlackBody(temperature=5772.0 * u.K)
        # BlackBody returns energy per area, frequency, time and steradian.
        energy_at_earth = (
            bb(wavelengths) * np.pi * u.sr * (1 * u.Rsun / (10 * u.pc)) ** 2
        ).to(u.W / (u.m**2 * u.um), equivalencies=u.spectral_density(wavelengths))
        expected = (energy_at_earth * wavelengths / (h * c) * u.photon).to(
            u.photon / (u.s * u.m**2 * u.um)
        )

        np.testing.assert_allclose(
            actual.to_value(expected.unit), expected.value, rtol=1e-10
        )

    def test_flux_scales_with_radius_squared(self):
        """Verify stellar photon flux scales with radius squared."""
        tl = self.make_list()
        flux = tl.starFlux(np.array([0, 1, 2]), self.flat_mode())
        self.assertTrue(flux.unit.is_equivalent(u.photon / (u.s * u.m**2)))
        self.assertTrue(np.all(np.isfinite(flux.value)))
        self.assertTrue(np.all(flux.value > 0))
        self.assertAlmostEqual((flux[1] / flux[0]).value, 4.0, places=10)

    def test_20um_extension_is_finite(self):
        """Verify finite flux when extending the bandpass to 20 um."""
        tl = self.make_list()
        flux_185 = tl.starFlux([0], self.flat_mode())
        flux_200 = tl.starFlux(
            [0], {**self.flat_mode(4000, 20000), "hex": "life-test-flat-20"}
        )
        self.assertTrue(np.isfinite(flux_200[0].value))
        self.assertGreater(flux_200[0].value, flux_185[0].value)

    def test_cache_and_indexing(self):
        """Verify flux caching and arbitrary target indexing."""
        tl = self.make_list()
        mode = self.flat_mode()
        flux = tl.starFlux([2, 0, 2], mode)
        self.assertEqual(flux.shape, (3,))
        self.assertEqual(len(tl.star_fluxes), 1)
        self.assertAlmostEqual(flux[0].value, flux[2].value)
        np.testing.assert_array_equal(flux.value, tl.starFlux([2, 0, 2], mode).value)

    def test_invalid_parameters_raise(self):
        """Reject invalid stellar parameters and wavelength ranges."""
        with self.assertRaises(ValueError):
            LIFETargetList.blackbody_photon_flux_density(
                [10] * u.um, [0] * u.K, [1] * u.Rsun, [10] * u.pc
            )
        tl = self.make_list()
        with self.assertRaises(ValueError):
            tl.starFlux([0], self.flat_mode(20000, 18000))
        with self.assertRaises(IndexError):
            tl.starFlux([tl.nStars], self.flat_mode())

    def test_thermal_exozodi_reference_initialization(self):
        """Initialize physical thermal references without optical photometry."""
        tl = self.make_list()
        tl.L = np.array([1.0, 4.0, 0.25])
        tl.JEZ0 = {}

        tl.ZodiacalLight = LIFEZodiacalLight(verbose=False)
        tl.OpticalSystem = LIFEOpticalSystem.__new__(LIFEOpticalSystem)

        modes = [
            {
                "hex": "life-full",
                "lam": 11.25 * u.um,
                "deltaLam": 14.5 * u.um,
                "inst": {
                    "name": "spectro",
                    "Rs": 100 / 3,
                },
            },
            {
                "hex": "life-narrow",
                "lam": 10.0 * u.um,
                "deltaLam": 4.0 * u.um,
                "inst": {
                    "name": "spectro",
                    "Rs": 100 / 3,
                },
            },
        ]

        tl.OpticalSystem.observingModes = modes

        with patch.object(
            tl.ZodiacalLight,
            "calc_JEZ0",
            side_effect=AssertionError("Legacy optical exozodi called."),
        ):
            tl.calc_all_JEZ0()

        self.assertEqual(set(tl.JEZ0), {"life-full", "life-narrow"})

        np.testing.assert_array_equal(
            tl.system_fbeta,
            np.ones(tl.nStars),
        )

        unit = u.photon / (u.s * u.m**2 * u.arcsec**2)

        for mode in modes:
            with self.subTest(mode=mode["hex"]):
                actual = tl.JEZ0[mode["hex"]]

                self.assertEqual(actual.shape, (tl.nStars,))
                self.assertTrue(actual.unit.is_equivalent(unit))
                self.assertTrue(np.all(np.isfinite(actual.value)))
                self.assertTrue(np.all(actual.value > 0))

                wavelengths, widths = tl.OpticalSystem.get_spectral_bins_from_mode(mode)

                for sInd in range(tl.nStars):
                    expected = tl.ZodiacalLight.get_exozodi_reference_intensity(
                        wavelengths=wavelengths,
                        bin_widths=widths,
                        star_distance=tl.dist[sInd],
                        star_luminosity=tl.L[sInd],
                    )

                    np.testing.assert_allclose(
                        actual[sInd].to_value(unit),
                        expected.to_value(unit),
                        rtol=1e-12,
                        atol=0,
                    )

        self.assertTrue(np.all(tl.JEZ0["life-full"] > tl.JEZ0["life-narrow"]))

    def test_reference_detection_limits_require_context(self):
        """Reject detection calculations without physical reference conditions."""
        tl = self.make_list()
        tl.OpticalSystem = object.__new__(LIFEOpticalSystem)

        with self.assertRaisesRegex(
            ValueError,
            "life_reference_observation",
        ):
            tl.calc_saturation_and_intCutoff_vals()

    def test_reference_detection_limits_require_explicit_inputs(self):
        """Reject missing or nonscalar reference sensitivity inputs."""
        for specs, message in (
            ({"int_WA": 0.1}, "explicit int_dMag"),
            ({"int_dMag": 20.0}, "explicit int_WA"),
            (
                {"int_dMag": [15.0, 20.0], "int_WA": 0.1},
                "int_dMag must be a scalar",
            ),
            (
                {"int_dMag": 20.0, "int_WA": [0.1, 0.2]},
                "int_WA must be a scalar",
            ),
        ):
            with self.subTest(specs=specs):
                with self.assertRaisesRegex(ValueError, message):
                    LIFETargetList(
                        life_reference_observation={},
                        **specs,
                    )

    def test_reference_detection_limits_reject_legacy_options(self):
        """Reject unsupported saturation and reflected-light scaling."""
        tl = self.make_list()
        tl.OpticalSystem = object.__new__(LIFEOpticalSystem)
        tl.life_reference_context = lambda *args: {}
        tl.OpticalSystem.life_rate_provider = lambda *args: None

        tl.skipSaturationCalcs = False
        tl.scaleWAdMag = False

        with self.assertRaisesRegex(
            NotImplementedError,
            "skipSaturationCalcs=True",
        ):
            tl.calc_saturation_and_intCutoff_vals()

        tl.skipSaturationCalcs = True
        tl.scaleWAdMag = True

        with self.assertRaisesRegex(
            NotImplementedError,
            "scaleWAdMag",
        ):
            tl.calc_saturation_and_intCutoff_vals()

    @unittest.skipUnless(
        os.environ.get("LIFE_LTC4_INTEGRATION") == "1",
        "Set LIFE_LTC4_INTEGRATION=1 for cached LTC4 integration check",
    )
    def test_ltc4_physical_catalog_filter(self):
        """Verify physical filtering does not require reconstructed V-band data."""

        class StopAfterPhysicalFilter(Exception):
            """Stop construction once the physical-property filter completes."""

        class CheckpointLIFETargetList(LIFETargetList):
            """Inspect TargetList immediately after the physical-quantity filter."""

            def nan_filter(self):
                """Record expected physically valid rows before filtering."""
                before = self.nStars
                valid = (
                    (self.Name != "")
                    & np.isfinite(self.L)
                    & np.isfinite(self.dist.to_value(u.pc))
                    & np.isfinite(self.Teff.to_value(u.K))
                    & np.isfinite(self.radius.to_value(u.Rsun))
                    & np.isfinite(self.mass.to_value(u.Msun))
                    & np.isfinite(self.diameter.to_value(u.mas))
                )
                expected_names = self.Name[valid].copy()
                super().nan_filter()
                raise StopAfterPhysicalFilter(
                    before,
                    expected_names,
                    self.Name.copy(),
                    np.isnan(self.Vmag).all(),
                    np.isnan(self.BV).all(),
                )

        root = Path(__file__).resolve().parents[2]
        template = (
            root / "tests" / "TestSupport" / "test-scripts" / "template_minimal.json"
        )
        specs = json.loads(template.read_text(encoding="utf-8"))
        specs["modules"]["StarCatalog"] = "LIFEStarCatalog"
        specs["modules"]["TargetList"] = "LIFETargetList"
        specs.update(
            fillPhotometry=False,
            fillMissingBandMags=False,
            filterBinaries=False,
            verbose=False,
            optional_filters={
                "binary_filter": {"enabled": False},
                "outside_IWA_filter": {"enabled": False},
                "completeness_filter": {"enabled": False},
            },
        )
        with self.assertRaises(StopAfterPhysicalFilter) as captured:
            CheckpointLIFETargetList(**specs)
        before, expected_names, actual_names, missing_v, missing_bv = (
            captured.exception.args
        )
        self.assertEqual(before, 3932)
        np.testing.assert_array_equal(actual_names, expected_names)
        self.assertTrue(missing_v)
        self.assertTrue(missing_bv)

    def test_life_disables_legacy_filters_by_default(self):
        """Disable inherited IWA and completeness filters, preserving others."""
        with patch.object(TargetList, "__init__", return_value=None) as parent:
            LIFETargetList(
                optional_filters={
                    "distance_filter": {
                        "enabled": True,
                        "params": {"max_distance": 20},
                    }
                }
            )

        filters = parent.call_args.kwargs["optional_filters"]

        self.assertFalse(filters["outside_IWA_filter"]["enabled"])
        self.assertFalse(filters["completeness_filter"]["enabled"])
        self.assertTrue(filters["distance_filter"]["enabled"])
        self.assertEqual(filters["distance_filter"]["params"]["max_distance"], 20)

    def test_life_rejects_legacy_detection_filters(self):
        """Reject the unsupported reflected-light outside-IWA filter."""
        with self.assertRaisesRegex(
            NotImplementedError,
            "outside_IWA_filter",
        ):
            LIFETargetList(
                optional_filters={
                    "outside_IWA_filter": {"enabled": True},
                }
            )

    def test_life_allows_completeness_filter(self):
        """Permit explicit population-based completeness filtering."""
        with patch.object(TargetList, "__init__", return_value=None) as parent:
            LIFETargetList(
                optional_filters={
                    "completeness_filter": {"enabled": True},
                }
            )

        filters = parent.call_args.kwargs["optional_filters"]

        self.assertTrue(filters["completeness_filter"]["enabled"])
        self.assertFalse(filters["outside_IWA_filter"]["enabled"])

    def test_catalog_only_rejects_completeness_filter(self):
        """Require physical detection calculations for completeness filtering."""
        with self.assertRaisesRegex(
            ValueError,
            "catalog_only does not support active filters",
        ):
            LIFETargetList(
                catalog_only=True,
                filterBinaries=False,
                optional_filters={
                    "completeness_filter": {"enabled": True},
                },
            )

    @unittest.skipUnless(
        (
            Path(__file__).resolve().parents[2]
            / "EXOSIMS"
            / "Completeness"
            / "LIFECompleteness.py"
        ).is_file(),
        "Requires LIFECompleteness.py from feature/life-completeness",
    )
    @unittest.skipUnless(
        os.environ.get("LIFE_LTC4_INTEGRATION") == "1",
        "Set LIFE_LTC4_INTEGRATION=1 for cached LTC4 integration check",
    )
    def test_ltc4_reaches_exozodi_initialization(self):
        """Test real LIFE modules up to the first unsupported interface."""

        class ReachedExozodi(Exception):
            """Expected checkpoint before exozodi initialization."""

        class CheckpointTargetList(LIFETargetList):
            """Inspect the physically initialized LIFE TargetList."""

            def calc_all_JEZ0(self):
                """Stop before inherited optical exozodi calculations."""

                mode = self.filter_mode

                flux = self.starFlux(
                    np.arange(self.nStars),
                    mode,
                )

                raise ReachedExozodi(
                    self.nStars,
                    self.MsTrue.copy(),
                    flux.copy(),
                    type(self.OpticalSystem).__name__,
                    type(self.Completeness).__name__,
                    mode["lam"].to(u.um),
                )

        root = Path(__file__).resolve().parents[2]

        template = (
            root / "tests" / "TestSupport" / "test-scripts" / "template_minimal.json"
        )

        specs = json.loads(template.read_text(encoding="utf-8"))

        # Use the actual LIFE modules.
        specs["modules"]["StarCatalog"] = "LIFEStarCatalog"
        specs["modules"]["TargetList"] = "LIFETargetList"
        specs["modules"]["OpticalSystem"] = "LIFEOpticalSystem"
        specs["modules"]["Completeness"] = "LIFECompleteness"

        # Configure a LIFE mid-infrared spectrometer.
        specs["scienceInstruments"][0]["name"] = "LIFE-spectrometer"
        specs["scienceInstruments"][0]["Rs"] = 33.3

        specs["starlightSuppressionSystems"][0]["name"] = "nuller"

        specs["observingModes"] = [
            {
                "instName": "LIFE-spectrometer",
                "systName": "nuller",
                "LIFE_lambda_min": 4000,
                "LIFE_lambda_max": 18500,
                "bandpass_model": "box",
                "detectionMode": True,
                "SNR": 5,
            }
        ]

        specs.update(
            fillPhotometry=False,
            fillMissingBandMags=False,
            filterBinaries=False,
            verbose=False,
            optional_filters={
                "outside_IWA_filter": {"enabled": False},
                "completeness_filter": {"enabled": False},
            },
        )

        with self.assertRaises(ReachedExozodi) as captured:
            CheckpointTargetList(**specs)

        (
            n_stars,
            masses,
            fluxes,
            optical_name,
            completeness_name,
            central_wavelength,
        ) = captured.exception.args

        # Verify the actual LIFE implementations were loaded.
        self.assertEqual(optical_name, "LIFEOpticalSystem")
        self.assertEqual(completeness_name, "LIFECompleteness")

        # Verify stellar properties survived initialization.
        self.assertGreater(n_stars, 0)
        self.assertEqual(len(masses), n_stars)
        self.assertEqual(len(fluxes), n_stars)

        self.assertTrue(np.all(np.isfinite(masses.value)))
        self.assertTrue(np.all(np.isfinite(fluxes.value)))
        self.assertTrue(np.all(fluxes.value > 0))

        # Central wavelength: (4 + 18.5) / 2 = 11.25 um.
        self.assertAlmostEqual(
            central_wavelength.to_value(u.um),
            11.25,
        )

    def make_full_life_target_list_specs(self, empty_mission_star=None):
        """Construct physical LIFE integration-test catalogs and configuration.

        Args:
            empty_mission_star (str or None):
                Optional star without planets in the mission realization.
                The independent planning population remains unchanged.
        """
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)

        directory = Path(temp.name)

        catalogpath = directory / "LTC4.csv"
        planning_path = directory / "planning_population.txt"
        mission_path = directory / "mission_population.txt"

        # Deliberately use a different order from the generating-star IDs.
        pd.DataFrame(
            {
                "main_id": ["STAR_B", "STAR_C", "STAR_A"],
                "coo_ra": [10.0, 30.0, 45.0],
                "coo_dec": [-20.0, 0.0, 20.0],
                "plx_value": [100.0, 100.0, 100.0],
                "dist_st_value": [10.0, 10.0, 10.0],
                "sptype_string": ["G2V", "G2V", "G2V"],
                "teff": [5772.0, 5772.0, 5772.0],
                "mass_st_value": [1.0, 1.0, 1.0],
                "radius_st_value": [1.0, 1.0, 1.0],
                "binary_flag": [False, False, False],
            }
        ).to_csv(catalogpath, index=False)

        columns = (
            "Nuniverse Nstar name Rp Mp Porb ap ep ip Omegap "
            "omegap thetap rp AngSep Abond AgeomVIS AgeomMIR Tp Ds z"
        ).split()

        def planet(universe_id, star_id, name, radius):
            """Create a planet on a circular face-on orbit at 1 AU."""
            return (
                universe_id,
                star_id,
                name,
                radius,
                radius**3,
                365.25,
                1.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                1.0,
                0.1,
                0.3,
                0.2,
                0.05,
                288.0,
                10.0,
                1.0,
            )

        def write_population(path, rows):
            """Write a fixed P-Pop planetary catalog."""
            with path.open("w", encoding="utf-8") as stream:
                stream.write("P-Pop test catalog\n")
                stream.write("\t".join(columns) + "\n")

                for row in rows:
                    stream.write("\t".join(map(str, row)) + "\n")

        write_population(
            planning_path,
            [
                planet(0, 0, "STAR_A", 3.0),
                planet(2, 0, "STAR_A", 4.0),
                planet(0, 2, "STAR_C", 3.0),
            ],
        )

        mission_rows = [
            planet(0, 1, "STAR_B", 3.0),
            planet(0, 2, "STAR_C", 2.0),
            planet(0, 0, "STAR_A", 1.0),
        ]

        write_population(
            mission_path,
            [row for row in mission_rows if row[2] != empty_mission_star],
        )

        generating_names = ["STAR_A", "STAR_B", "STAR_C"]

        root = Path(__file__).resolve().parents[2]
        template = (
            root / "tests" / "TestSupport" / "test-scripts" / "template_minimal.json"
        )

        specs = json.loads(template.read_text(encoding="utf-8"))

        for key in ("arange", "erange", "prange", "Rprange"):
            specs.pop(key, None)

        specs["modules"].update(
            {
                "StarCatalog": "LIFEStarCatalog",
                "TargetList": "LIFETargetList",
                "PlanetPopulation": "LIFEPlanetPopulation",
                "PlanetPhysicalModel": "LIFEPlanetPhysicalModel",
                "SimulatedUniverse": "LIFESimulatedUniverse",
                "OpticalSystem": "LIFEOpticalSystem",
                "ZodiacalLight": "LIFEZodiacalLight",
                "Completeness": "LIFECompleteness",
                "Observatory": "LIFEObservatory",
                "SurveySimulation": "LIFESurveySimulation",
            }
        )

        specs["scienceInstruments"] = [
            {
                "name": "LIFE-spectrometer",
                "Rs": 33.3,
                "QE": 0.7,
                "optics": 0.8,
            }
        ]

        specs["starlightSuppressionSystems"] = [
            {
                "name": "nuller",
                "lam": 10000,
                "optics": 0.75,
            }
        ]

        specs["observingModes"] = [
            {
                "instName": "LIFE-spectrometer",
                "systName": "nuller",
                "detectionMode": True,
                "SNR": 5.0,
                "LIFE_lambda_min": 10000,
                "LIFE_lambda_max": 12000,
                "LIFE_background_method": "fourier",
                "LIFE_exozodi_method": "hankel_log",
                "LIFE_local_zodi_method": "analytic",
                "LIFE_fov_boundary": "circle",
                "LIFE_fov_taper": "none",
            }
        ]

        specs.update(
            catalogpath=str(catalogpath),
            ppop_catalog=str(mission_path),
            ppop_universe_id=0,
            ppop_total_universes=1,
            ppop_nstars=3,
            ppop_star_names=generating_names,
            completeness_specs={
                "ppop_catalog": str(planning_path),
                "ppop_total_universes": 3,
                "ppop_nstars": 3,
                "ppop_star_names": generating_names,
                "cachedir": temp.name,
                "verbose": False,
            },
            catalog_only=False,
            cherryPickStars=["STAR_A", "STAR_B"],
            fillPhotometry=False,
            fillMissingBandMags=False,
            filterBinaries=False,
            getKnownPlanets=False,
            skipSaturationCalcs=True,
            scaleWAdMag=False,
            optional_filters={},
            pupilDiam=3.0,
            obscurFac=0.0,
            int_dMag=20.0,
            int_WA=0.1,
            intCutoff=100.0,
            minComp=0.1,
            nulling_baseline=20.0,
            baseline_ratio=6.0,
            nulling_baseline_range=[10.0, 100.0],
            imaging_baseline_range=None,
            life_reference_observation={
                "rotation_angles_deg": [0.0, 60.0, 120.0],
                "temperature_K": 288.0,
                "position_angle_deg": 0.0,
                "nEZ": 3.0,
                "local_zodi_longitude_deg": 135.0,
                "detector_pixels_per_output": 3.0,
            },
            cachedir=temp.name,
            verbose=False,
        )

        return specs

    def test_full_life_target_list_initialization(self):
        """Initialize a complete physical LIFE TargetList with separate populations."""
        specs = self.make_full_life_target_list_specs()

        planning_path = Path(specs["completeness_specs"]["ppop_catalog"])
        mission_path = Path(specs["ppop_catalog"])

        # Execute the complete inherited EXOSIMS constructor.
        tl = LIFETargetList(**deepcopy(specs))

        self.assertEqual(tl.nStars, 2)
        self.assertEqual(tl._outspec["nStars"], 2)

        np.testing.assert_array_equal(
            tl.Name,
            ["STAR_B", "STAR_A"],
        )

        self.assertIsInstance(tl.OpticalSystem, LIFEOpticalSystem)
        self.assertIsInstance(tl.Completeness, LIFECompleteness)

        comp = tl.Completeness
        mode = tl.filter_mode

        # The planning and mission populations must remain independent.
        self.assertIsNot(
            comp.PlanetPopulation,
            tl.PlanetPopulation,
        )

        self.assertIsNot(
            comp.PlanetPhysicalModel,
            tl.PlanetPhysicalModel,
        )

        self.assertEqual(
            comp.PlanetPopulation.ppop_catalog,
            str(planning_path.resolve()),
        )

        self.assertEqual(
            tl.PlanetPopulation.ppop_catalog,
            str(mission_path.resolve()),
        )

        self.assertEqual(
            comp.PlanetPopulation.ppop_total_universes,
            3,
        )

        self.assertEqual(
            tl.PlanetPopulation.ppop_total_universes,
            1,
        )

        self.assertEqual(
            len(tl.PlanetPopulation.get_ppop_systems(1)[0]["Rp"]),
            1,
        )

        # All detection-related attributes must exist after initialization.
        for name in (
            "int_dMag",
            "int_WA",
            "int_tmin",
            "intCutoff_dMag",
            "intCutoff_comp",
            "int_comp",
            "saturation_dMag",
            "saturation_comp",
        ):
            with self.subTest(attribute=name):
                self.assertIn(name, tl.catalog_atts)
                self.assertEqual(
                    getattr(tl, name).shape,
                    (tl.nStars,),
                )

        self.assertTrue(np.all(np.isfinite(tl.int_tmin.value)))
        self.assertTrue(np.all(tl.int_tmin.value > 0))
        self.assertTrue(np.all(np.isfinite(tl.intCutoff_dMag)))

        self.assertTrue(np.all(np.isnan(tl.saturation_dMag)))
        self.assertTrue(np.all(np.isnan(tl.saturation_comp)))

        # No optical photometry should have been fabricated.
        self.assertTrue(np.all(np.isnan(tl.Vmag)))
        self.assertTrue(np.all(np.isnan(tl.BV)))

        # STAR_B is empty in the planning population, even though the
        # independent mission population contains a planet around it.
        self.assertEqual(tl.int_comp[0], 0.0)
        self.assertEqual(tl.intCutoff_comp[0], 0.0)

        self.assertAlmostEqual(
            tl.intCutoff_comp[1],
            2 / 3,
        )

        # Independently evaluate each target's completeness directly from
        # its physical detection-time matrix.
        for sInd in range(tl.nStars):
            times = comp.get_ppop_detection_times(
                tl,
                sInd,
                mode,
            )

            nominal = comp.detection_statistics(
                times,
                tl.int_tmin[sInd],
            )

            cutoff = comp.detection_statistics(
                times,
                tl.OpticalSystem.intCutoff,
            )

            self.assertAlmostEqual(
                tl.int_comp[sInd],
                nominal["probability_at_least_one"],
            )

            self.assertAlmostEqual(
                tl.intCutoff_comp[sInd],
                cutoff["probability_at_least_one"],
            )

        # Verify that both initialization calculations reused the same
        # detection-time matrix per target.
        self.assertEqual(
            len(comp._ppop_detection_cache),
            2,
        )

        self.assertEqual(
            comp.updates.shape[0],
            tl.nStars,
        )

        # Verify that system orbital angles participate in target filtering.
        self.assertIn("systemInclination", tl.catalog_atts)
        self.assertIn("systemOmega", tl.catalog_atts)

        self.assertEqual(tl.systemInclination.shape, (2,))
        self.assertEqual(tl.systemOmega.shape, (2,))

        # Distinct synthetic values make incorrect indexing observable.
        tl.systemInclination = np.array([10.0, 30.0]) * u.deg
        tl.systemOmega = np.array([17.0, 83.0]) * u.deg

        expected_nominal = tl.int_comp[1]
        expected_cutoff = tl.intCutoff_comp[1]

        tl.completeness_filter()

        self.assertEqual(tl.nStars, 1)

        np.testing.assert_array_equal(
            tl.systemInclination.to_value(u.deg),
            [30.0],
        )

        np.testing.assert_array_equal(
            tl.systemOmega.to_value(u.deg),
            [83.0],
        )

        np.testing.assert_array_equal(
            tl.Name,
            ["STAR_A"],
        )

        np.testing.assert_allclose(
            tl.int_comp,
            [expected_nominal],
        )

        np.testing.assert_allclose(
            tl.intCutoff_comp,
            [expected_cutoff],
        )

        self.assertEqual(comp.updates.shape[0], 1)

        self.assertEqual(
            tl.star_fluxes[mode["hex"]].shape,
            (1,),
        )

        self.assertEqual(
            tl.JEZ0[mode["hex"]].shape,
            (1,),
        )

        # Filtering changes TargetList indices but not P-Pop identity.
        statistics = comp.get_ppop_detection_statistics(
            tl.OpticalSystem.intCutoff,
            tl,
            [0],
            mode,
        )

        np.testing.assert_allclose(
            statistics["probability_at_least_one"],
            [expected_cutoff],
        )

        self.assertEqual(
            len(comp._ppop_detection_cache),
            2,
        )

        # Repeat full initialization with completeness filtering enabled.
        filtered_specs = deepcopy(specs)

        filtered_specs["optional_filters"] = {
            "completeness_filter": {"enabled": True},
        }

        filtered = LIFETargetList(**filtered_specs)

        self.assertEqual(filtered.nStars, 1)
        self.assertEqual(filtered._outspec["nStars"], 1)

        np.testing.assert_array_equal(
            filtered.Name,
            ["STAR_A"],
        )

        np.testing.assert_allclose(
            filtered.int_comp,
            [expected_nominal],
        )

        np.testing.assert_allclose(
            filtered.intCutoff_comp,
            [expected_cutoff],
        )

        self.assertEqual(filtered.systemInclination.shape, (1,))
        self.assertEqual(filtered.systemOmega.shape, (1,))

        self.assertEqual(
            filtered.Completeness.updates.shape[0],
            1,
        )

        self.assertTrue(filtered.optional_filters["completeness_filter"]["enabled"])

    def test_full_life_simulated_universe_initialization(self):
        """Initialize and propagate a fixed mission population through LIFE modules."""
        specs = self.make_full_life_target_list_specs()

        # Initialize the complete mission universe without completeness filtering.
        su = LIFESimulatedUniverse(**deepcopy(specs))

        tl = su.TargetList

        self.assertIsInstance(tl, LIFETargetList)
        self.assertIsInstance(su.OpticalSystem, LIFEOpticalSystem)
        self.assertIsInstance(su.Completeness, LIFECompleteness)
        self.assertIsInstance(
            su.PlanetPhysicalModel,
            LIFEPlanetPhysicalModel,
        )

        self.assertFalse(tl._catalog_only)

        self.assertEqual(tl.nStars, 2)
        self.assertEqual(su.nPlans, 2)

        np.testing.assert_array_equal(
            tl.Name,
            ["STAR_B", "STAR_A"],
        )

        # The constructor must inherit the existing TargetList modules.
        for name in (
            "StarCatalog",
            "PlanetPopulation",
            "PlanetPhysicalModel",
            "OpticalSystem",
            "ZodiacalLight",
            "Completeness",
            "PostProcessing",
            "BackgroundSources",
        ):
            with self.subTest(module=name):
                self.assertIs(
                    getattr(su, name),
                    getattr(tl, name),
                )

        self.assertIsNot(
            su.PlanetPopulation,
            su.Completeness.PlanetPopulation,
        )

        self.assertIsNot(
            su.PlanetPhysicalModel,
            su.Completeness.PlanetPhysicalModel,
        )

        # STAR_C was removed by cherry-picking.
        # STAR_B and STAR_A retain their original mission planets.
        np.testing.assert_array_equal(
            su.plan2star,
            [0, 1],
        )

        np.testing.assert_array_equal(
            su.ppop_nstar,
            [1, 0],
        )

        np.testing.assert_array_equal(
            su.ppop_star_name,
            ["STAR_B", "STAR_A"],
        )

        np.testing.assert_allclose(
            su.Rp.to_value(u.earthRad),
            [3.0, 1.0],
        )

        np.testing.assert_allclose(
            su.Mp.to_value(u.earthMass),
            [27.0, 1.0],
        )

        np.testing.assert_allclose(
            su.Tp.to_value(u.K),
            [288.0, 288.0],
        )

        np.testing.assert_allclose(
            su.nEZ,
            [1.0, 1.0],
        )

        # Completeness must remain independent of the selected mission planets.
        np.testing.assert_allclose(
            tl.intCutoff_comp,
            [0.0, 2 / 3],
        )

        self.assertEqual(tl.int_comp[0], 0.0)

        # Verify initial orbital state and projected positions.
        np.testing.assert_allclose(
            su.r.to_value(u.AU),
            [[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
            atol=1e-10,
        )

        np.testing.assert_allclose(
            su.planet_sky_positions.to_value(u.arcsec),
            [[0.1, 0.0], [0.1, 0.0]],
            atol=1e-6,
        )

        self.assertEqual(su.v.shape, (2, 3))
        self.assertTrue(np.all(np.isfinite(su.v.value)))
        self.assertTrue(np.all(np.isnan(su.dMag)))

        # Check all registered per-planet attributes.
        # The inherited Min option is scalar or None, not a planet array.
        for name in su.planet_atts:
            if name == "Min":
                continue

            with self.subTest(attribute=name):
                self.assertEqual(
                    getattr(su, name).shape[0],
                    su.nPlans,
                )

        # Thermal spectra must come from actual mission planets.
        wavelengths = np.array([5.0, 10.0, 15.0, 18.5]) * u.um

        spectra = su.get_planet_spectra(wavelengths)

        flux_unit = u.photon / (u.s * u.m**2 * u.um)

        self.assertEqual(spectra.shape, (2, 4))
        self.assertEqual(spectra.unit, flux_unit)

        np.testing.assert_allclose(
            spectra[1].to_value(flux_unit),
            [0.05896116, 0.54828055, 0.58982084, 0.49479423],
            rtol=1e-6,
            atol=0,
        )

        # Equal temperature and distance imply flux proportional to radius squared.
        np.testing.assert_allclose(
            (spectra[0] / spectra[1]).decompose().value,
            np.full(4, 9.0),
            rtol=1e-12,
        )

        # Propagating STAR_A must not change the orbit of STAR_B.
        original_position = su.r[0].copy()
        original_velocity = su.v[0].copy()
        original_completeness = tl.intCutoff_comp.copy()

        mu = su.mu_AU3_div_day2[1] * u.AU**3 / u.day**2

        period = (2 * np.pi * np.sqrt(su.a[1] ** 3 / mu)).to(u.day)

        su.propag_system(1, period / 4)

        np.testing.assert_allclose(
            su.r[1].to_value(u.AU),
            [0.0, 1.0, 0.0],
            atol=2e-3,
        )

        np.testing.assert_array_equal(
            su.r[0].to_value(u.AU),
            original_position.to_value(u.AU),
        )

        np.testing.assert_array_equal(
            su.v[0].to_value(su.AU_div_day),
            original_velocity.to_value(su.AU_div_day),
        )

        np.testing.assert_array_equal(
            tl.intCutoff_comp,
            original_completeness,
        )

        # Initialize the same mission realization with completeness filtering.
        filtered_specs = deepcopy(specs)

        filtered_specs["optional_filters"] = {
            "completeness_filter": {"enabled": True},
        }

        filtered = LIFESimulatedUniverse(**filtered_specs)

        self.assertEqual(filtered.TargetList.nStars, 1)
        self.assertEqual(filtered.nPlans, 1)

        np.testing.assert_array_equal(
            filtered.TargetList.Name,
            ["STAR_A"],
        )

        np.testing.assert_array_equal(
            filtered.plan2star,
            [0],
        )

        np.testing.assert_array_equal(
            filtered.sInds,
            [0],
        )

        np.testing.assert_array_equal(
            filtered.ppop_nstar,
            [0],
        )

        np.testing.assert_array_equal(
            filtered.ppop_star_name,
            ["STAR_A"],
        )

        np.testing.assert_allclose(
            filtered.Rp.to_value(u.earthRad),
            [1.0],
        )

        np.testing.assert_allclose(
            filtered.TargetList.intCutoff_comp,
            [2 / 3],
        )

        filtered_spectra = filtered.get_planet_spectra(wavelengths)

        np.testing.assert_allclose(
            filtered_spectra.to_value(flux_unit),
            spectra[1:2].to_value(flux_unit),
            rtol=1e-12,
        )

        # Propagation must also work with the remapped target index.
        filtered.propag_system(0, period / 4)

        np.testing.assert_allclose(
            filtered.r[0].to_value(u.AU),
            [0.0, 1.0, 0.0],
            atol=2e-3,
        )

        np.testing.assert_allclose(
            filtered.planet_sky_positions.to_value(u.arcsec),
            [[0.0, 0.1]],
            atol=2e-4,
        )

        self.assertEqual(filtered.nPlans, 1)

    @unittest.expectedFailure
    def test_earth_interpolator_mission_endpoint(self):
        """Document the inherited Earth interpolation endpoint bug."""
        with tempfile.TemporaryDirectory() as cache_dir:
            obs = LIFEObservatory(
                cachedir=cache_dir,
                forceStaticEphem=True,
                verbose=False,
            )

            start = Time(60634.0, format="mjd", scale="tai")
            end = start + 2.0 * u.day

            obs.generate_Earth_interpolator(start, end, 0.1)

            positions = obs.get_Earth_position(
                np.array([end.mjd]),
                eclip=True,
            )

            self.assertTrue(np.all(np.isfinite(positions)))

    def test_full_life_observatory_integration(self):
        """Verify reference geometry, inherited L2 orbit and target visibility."""
        specs = self.make_full_life_target_list_specs()

        specs["forceStaticEphem"] = False
        specs["missionStart"] = 60634.0

        # Follow the inherited SurveySimulation initialization order.
        su = LIFESimulatedUniverse(**deepcopy(specs))
        obs = LIFEObservatory(**deepcopy(specs))

        # Require JPL ephemerides rather than the legacy static fallback.
        self.assertTrue(obs.havejplephem)

        tl = su.TargetList
        mode = tl.filter_mode

        self.assertEqual(tl.nStars, 2)
        self.assertEqual(su.nPlans, 2)

        # Verify that both modules use the same mission geometry.
        self.assertEqual(obs.nulling_baseline, 20.0 * u.m)
        self.assertEqual(obs.imaging_baseline, 120.0 * u.m)
        self.assertEqual(obs.baseline_ratio, 6.0)

        self.assertEqual(
            obs.nulling_baseline_range,
            (10.0 * u.m, 100.0 * u.m),
        )

        self.assertIsNone(obs.imaging_baseline_range)

        angles = (
            np.asarray(specs["life_reference_observation"]["rotation_angles_deg"])
            * u.deg
        )

        positions = obs.get_collector_positions(angles)

        self.assertEqual(positions.shape, (3, 4, 2))
        self.assertEqual(positions.unit, u.m)

        np.testing.assert_allclose(
            positions[0].to_value(u.m),
            [
                [-10.0, -60.0],
                [-10.0, 60.0],
                [10.0, -60.0],
                [10.0, 60.0],
            ],
            atol=1e-12,
        )

        for sInd in range(tl.nStars):
            with self.subTest(target=sInd):
                context = tl.life_reference_context(
                    tl,
                    sInd,
                    None,
                    None,
                    mode,
                    None,
                )

                np.testing.assert_allclose(
                    context["collector_positions"].to_value(u.m),
                    positions.to_value(u.m),
                    rtol=0,
                    atol=1e-12,
                )

        # Evaluate the inherited L2 halo orbit over a short interval.
        start = Time(
            specs["missionStart"],
            format="mjd",
            scale="tai",
        )

        end = start + 2.0 * u.day

        # Avoid the known upstream interpolation endpoint bug.
        times = start + np.array([0.1, 1.0, 1.9]) * u.day

        positions_ecliptic = obs.orbit(times, eclip=True)

        self.assertEqual(positions_ecliptic.shape, (3, 3))
        self.assertEqual(positions_ecliptic.unit, u.AU)
        self.assertTrue(np.all(np.isfinite(positions_ecliptic.value)))

        # L2 remains approximately one astronomical unit from the Sun.
        heliocentric_distances = np.linalg.norm(
            positions_ecliptic.to_value(u.AU),
            axis=1,
        )

        self.assertTrue(np.all(heliocentric_distances > 0.9))
        self.assertTrue(np.all(heliocentric_distances < 1.1))

        self.assertGreater(
            np.linalg.norm(
                (positions_ecliptic[-1] - positions_ecliptic[0]).to_value(u.AU)
            ),
            0.0,
        )

        # Exercise the Earth interpolator used by SurveySimulation.
        obs.generate_Earth_interpolator(
            start,
            end,
            0.1,
        )

        self.assertTrue(obs.has_earth_pos_interp)

        positions_equatorial = obs.orbit(times)

        self.assertEqual(positions_equatorial.shape, (3, 3))
        self.assertEqual(positions_equatorial.unit, u.AU)
        self.assertTrue(np.all(np.isfinite(positions_equatorial.value)))

        np.testing.assert_allclose(
            np.linalg.norm(
                positions_equatorial.to_value(u.AU),
                axis=1,
            ),
            heliocentric_distances,
            rtol=1e-5,
        )

        # Use the conventional SurveySimulation keepout input format.
        ko_keys = [
            "koAngles_Sun",
            "koAngles_Moon",
            "koAngles_Earth",
            "koAngles_Small",
        ]

        koangles = np.asarray(
            [[mode["syst"][key] for key in ko_keys]],
            dtype=float,
        )

        sInds = np.arange(tl.nStars)

        visibility = obs.keepout(
            tl,
            sInds,
            times[0:1],
            koangles,
        )

        self.assertEqual(
            visibility.shape,
            (1, tl.nStars, 1),
        )

        self.assertEqual(visibility.dtype, np.dtype(bool))

        # Verify that inherited keepout responds to angular constraints.
        unrestricted = np.tile(
            [0.0, 180.0],
            (1, 4, 1),
        )

        unrestricted_visibility = obs.keepout(
            tl,
            sInds,
            times[0:1],
            unrestricted,
        )

        self.assertTrue(np.all(unrestricted_visibility))

        restricted = unrestricted.copy()
        restricted[0, 0] = [180.0, 180.0]

        restricted_visibility = obs.keepout(
            tl,
            sInds,
            times[0:1],
            restricted,
        )

        self.assertFalse(np.any(restricted_visibility))

    def test_full_life_survey_simulation_initialization(self):
        """Initialize LIFE survey modules through the inherited constructor."""
        specs = self.make_full_life_target_list_specs()

        specs.update(
            forceStaticEphem=False,
            missionStart=60634.0,
            missionLife=(10.0 * u.day).to_value(u.year),
            missionPortion=1.0,
            ko_dtStep=1.0,
            nokoMap=False,
            nofZ=False,
            seed=42,
        )

        survey = LIFESurveySimulation(**deepcopy(specs))

        su = survey.SimulatedUniverse
        tl = survey.TargetList
        obs = survey.Observatory
        tk = survey.TimeKeeping
        osys = survey.OpticalSystem

        # Verify module identity and independent planning population.
        self.assertIsInstance(su, LIFESimulatedUniverse)
        self.assertIsInstance(tl, LIFETargetList)
        self.assertIsInstance(obs, LIFEObservatory)
        self.assertIsInstance(osys, LIFEOpticalSystem)

        self.assertIs(tl, su.TargetList)
        self.assertIs(osys, tl.OpticalSystem)
        self.assertIs(survey.ZodiacalLight, tl.ZodiacalLight)
        self.assertIs(survey.Completeness, tl.Completeness)
        self.assertIs(survey.PlanetPopulation, su.PlanetPopulation)
        self.assertIsNot(
            survey.Completeness.PlanetPopulation,
            survey.PlanetPopulation,
        )

        self.assertEqual(tl.nStars, 2)
        self.assertEqual(su.nPlans, 2)

        # Verify mission time and ephemeris initialization.
        self.assertTrue(obs.havejplephem)
        self.assertTrue(obs.has_earth_pos_interp)
        self.assertEqual(tk.currentTimeNorm, 0.0 * u.day)

        self.assertAlmostEqual(
            (tk.missionFinishAbs - tk.missionStart).to_value(u.day),
            10.0,
        )

        # Verify inherited visibility-map initialization.
        mode = tl.filter_mode
        system = mode["syst"]["name"]

        self.assertEqual(survey.koTimes.size, 10)

        visibility = survey.koMaps[system]

        self.assertEqual(visibility.shape, (tl.nStars, 10))
        self.assertEqual(visibility.dtype, np.dtype(bool))

        # Verify conventional zodiacal-map interface compatibility.
        fz_map = survey.ZodiacalLight.fZMap[system]

        self.assertEqual(fz_map.shape, visibility.shape)
        self.assertTrue(np.all(np.isfinite(fz_map)))
        self.assertTrue(np.all(fz_map >= 0))

        # The current LIFE rate provider uses fixed reference conditions.
        # These are not yet mission-time-optimized integration times.
        self.assertEqual(
            survey.intTimesIntTimeFilter.shape,
            (tl.nStars,),
        )

        expected_times = (
            osys.calc_intTime(
                tl,
                np.arange(tl.nStars),
                None,
                None,
                tl.int_dMag,
                tl.int_WA,
                mode,
                TK=tk,
            )
            * mode["timeMultiplier"]
        )

        np.testing.assert_allclose(
            survey.intTimesIntTimeFilter.to_value(u.day),
            expected_times.to_value(u.day),
            rtol=1e-12,
        )

        # Verify initial mission bookkeeping.
        self.assertEqual(survey.DRM, [])

        np.testing.assert_array_equal(
            survey.starVisits,
            np.zeros(tl.nStars, dtype=int),
        )

        np.testing.assert_array_equal(
            survey.fullSpectra,
            np.zeros(su.nPlans, dtype=int),
        )

        np.testing.assert_array_equal(
            survey.partialSpectra,
            np.zeros(su.nPlans, dtype=int),
        )

    def test_full_life_mission_sim_initialization(self):
        """Initialize a LIFE mission through the standard EXOSIMS backbone."""
        specs = self.make_full_life_target_list_specs()

        specs.update(
            forceStaticEphem=False,
            missionStart=60634.0,
            missionLife=(10.0 * u.day).to_value(u.year),
            missionPortion=1.0,
            ko_dtStep=1.0,
            nokoMap=False,
            nofZ=False,
            seed=42,
            nopar=True,
            checkInputs=True,
        )

        mission = MissionSim(**deepcopy(specs))

        survey = mission.SurveySimulation
        su = mission.SimulatedUniverse
        tl = mission.TargetList

        self.assertIsInstance(survey, LIFESurveySimulation)
        self.assertIsInstance(su, LIFESimulatedUniverse)
        self.assertIsInstance(tl, LIFETargetList)

        # MissionSim must expose the existing initialized modules.
        module_names = (
            "StarCatalog",
            "PlanetPopulation",
            "PlanetPhysicalModel",
            "OpticalSystem",
            "ZodiacalLight",
            "BackgroundSources",
            "PostProcessing",
            "Completeness",
            "TargetList",
            "SimulatedUniverse",
            "Observatory",
            "TimeKeeping",
        )

        for name in module_names:
            with self.subTest(module=name):
                self.assertIs(
                    getattr(mission, name),
                    getattr(survey, name),
                )

        self.assertIs(mission.modules, survey.modules)

        self.assertIs(
            mission.modules["SurveySimulation"],
            survey,
        )

        self.assertIs(
            mission.modules["SurveyEnsemble"],
            mission.SurveyEnsemble,
        )

        self.assertEqual(
            mission.SurveyEnsemble._modtype,
            "SurveyEnsemble",
        )

        # Preserve independent planning and mission populations.
        self.assertIsNot(
            mission.Completeness.PlanetPopulation,
            mission.PlanetPopulation,
        )

        self.assertEqual(tl.nStars, 2)
        self.assertEqual(su.nPlans, 2)
        self.assertEqual(mission.seed, 42)
        self.assertEqual(mission.seed, survey.seed)

        self.assertTrue(mission.Observatory.havejplephem)
        self.assertTrue(mission.Observatory.has_earth_pos_interp)
        self.assertTrue(mission.checkInputs)
        self.assertTrue(mission.nopar)

        self.assertEqual(
            mission.TimeKeeping.currentTimeNorm,
            0.0 * u.day,
        )

        self.assertEqual(survey.DRM, [])

        # Verify that the conventional output specification is available.
        outspec = mission.genOutSpec()

        self.assertIsInstance(outspec, dict)
        self.assertIn("modules", outspec)

    def test_full_life_mission_local_zodi_coordinates(self):
        """Evaluate time-dependent coordinates using actual mission modules."""
        specs = self.make_full_life_target_list_specs()

        specs.update(
            forceStaticEphem=False,
            missionStart=60634.0,
            missionLife=(10.0 * u.day).to_value(u.year),
            missionPortion=1.0,
            ko_dtStep=1.0,
            seed=42,
        )

        survey = LIFESurveySimulation(**deepcopy(specs))

        obs = survey.Observatory
        tl = survey.TargetList
        tk = survey.TimeKeeping
        zl = survey.ZodiacalLight

        initial_time = tk.currentTimeNorm.copy()

        times = tk.missionStart + np.array([0.5, 5.5]) * u.day

        wavelengths = np.array([6.0, 10.0, 15.0]) * u.um

        longitude_changes = []

        for sInd in range(tl.nStars):
            longitudes = []

            for time in times:
                with self.subTest(target=sInd, time=time.mjd):
                    longitude, latitude = zl.get_life_local_zodi_coordinates(
                        obs,
                        tl,
                        sInd,
                        time,
                    )

                    self.assertTrue(np.isfinite(longitude.value))
                    self.assertTrue(np.isfinite(latitude.value))

                    self.assertGreaterEqual(
                        longitude,
                        -180.0 * u.deg,
                    )

                    self.assertLess(longitude, 180.0 * u.deg)

                    self.assertLessEqual(
                        abs(latitude),
                        90.0 * u.deg,
                    )

                    longitudes.append(longitude.to_value(u.deg))

                    for model in ("mennesson", "darwinsim"):
                        with self.subTest(model=model):
                            radiance = zl.get_local_zodi_spectral_radiance(
                                wavelengths,
                                longitude,
                                latitude,
                                model=model,
                            )

                            self.assertEqual(radiance.shape, (3,))
                            self.assertTrue(np.all(np.isfinite(radiance.value)))
                            self.assertTrue(np.all(radiance.value > 0))

            longitude_changes.append((longitudes[1] - longitudes[0] + 180) % 360 - 180)

        # The relative observing geometry changes during the mission.
        self.assertTrue(np.any(np.abs(longitude_changes) > 0.01))

        # Calculating geometry must not advance mission time.
        self.assertEqual(tk.currentTimeNorm, initial_time)
        self.assertEqual(survey.DRM, [])

    def test_full_life_mission_execution(self):
        """Execute a complete physical LIFE detection-only mission."""
        specs = self.make_full_life_target_list_specs(
            empty_mission_star="STAR_A",
        )

        specs.update(
            forceStaticEphem=False,
            missionStart=60634.0,
            missionLife=(10.0 * u.day).to_value(u.year),
            missionPortion=1.0,
            ko_dtStep=1.0,
            settlingTime=0.1,
            ntFlux=4,
            nokoMap=False,
            nofZ=False,
            int_dMag=16.0,
            defaultAddExoplanetObsTime=False,
            seed=42,
            nopar=True,
            checkInputs=True,
        )

        specs["starlightSuppressionSystems"][0]["ohTime"] = 0.2
        specs["starlightSuppressionSystems"][0]["koAngles_Sun"] = [
            45.0,
            180.0,
        ]

        specs["observingModes"][0]["timeMultiplier"] = 1.5

        mission = MissionSim(**deepcopy(specs))

        survey = mission.SurveySimulation
        tl = mission.TargetList
        su = mission.SimulatedUniverse
        tk = mission.TimeKeeping
        obs = mission.Observatory
        comp = mission.Completeness

        mode = tl.filter_mode

        self.assertIsInstance(survey, LIFESurveySimulation)
        self.assertEqual(tl.nStars, 2)
        self.assertEqual(su.nPlans, 1)

        self.assertIsNot(
            comp.PlanetPopulation,
            su.PlanetPopulation,
        )

        self.assertTrue(obs.havejplephem)
        self.assertTrue(obs.has_earth_pos_interp)

        empty_index = int(np.flatnonzero(tl.Name == "STAR_A")[0])
        populated_index = int(np.flatnonzero(tl.Name == "STAR_B")[0])

        self.assertEqual(
            np.count_nonzero(su.plan2star == empty_index),
            0,
        )

        self.assertEqual(
            np.count_nonzero(su.plan2star == populated_index),
            1,
        )

        # Verify the independent planning probabilities before execution.
        sInds = np.arange(tl.nStars)

        reference_times = tl.int_tmin.copy()

        statistics = comp.get_ppop_detection_statistics(
            reference_times,
            tl,
            sInds,
            mode,
        )

        probabilities = statistics["probability_at_least_one"]

        self.assertGreater(probabilities[empty_index], 0.0)
        self.assertEqual(probabilities[populated_index], 0.0)

        self.assertTrue(np.all(np.isfinite(reference_times.value)))
        self.assertTrue(np.all(reference_times > 0 * u.day))

        np.testing.assert_array_equal(
            survey.intTimeFilterInds,
            sInds,
        )

        overhead = obs.settlingTime + mode["syst"]["ohTime"]
        multiplier = mode["timeMultiplier"]

        allocated_times = reference_times * multiplier + overhead

        expected_observing_time = np.sum(allocated_times)

        self.assertLess(
            expected_observing_time,
            tk.missionLife.to(u.day),
        )

        initial_positions = su.r.copy()
        initial_absolute_time = tk.currentTimeAbs.copy()

        # Execute the actual mission through the standard EXOSIMS API.
        mission.run_sim()

        self.assertEqual(len(survey.DRM), 2)

        empty, populated = survey.DRM

        # Target ordering must follow planning completeness rather
        # than the actual presence of planets in the realized universe.
        self.assertEqual(empty["star_ind"], empty_index)
        self.assertEqual(populated["star_ind"], populated_index)

        self.assertEqual(empty["star_name"], "STAR_A")
        self.assertEqual(populated["star_name"], "STAR_B")

        self.assertEqual(empty["ObsNum"], 1)
        self.assertEqual(populated["ObsNum"], 2)

        self.assertEqual(empty["OB_nb"], 0)
        self.assertEqual(populated["OB_nb"], 0)

        # Empty planetary systems still consume observation time.
        for key in ("plan_inds", "det_status", "det_SNR", "det_JEZ"):
            self.assertEqual(empty[key].shape, (0,))

        np.testing.assert_array_equal(
            populated["plan_inds"],
            np.flatnonzero(su.plan2star == populated_index),
        )

        self.assertEqual(populated["det_SNR"].shape, (1,))
        self.assertTrue(np.all(np.isfinite(populated["det_SNR"])))
        self.assertTrue(np.all(populated["det_SNR"] > 0))

        np.testing.assert_array_equal(
            populated["det_status"],
            (populated["det_SNR"] >= mode["SNR"]).astype(int),
        )

        # Verify all observation records against the physical and
        # scheduling interfaces.
        cumulative_observing_time = 0.0 * u.day

        for record in survey.DRM:
            sInd = record["star_ind"]
            pInds = record["plan_inds"]

            self.assertEqual(
                record["det_time"],
                reference_times[sInd],
            )

            self.assertTrue(record["det_fZ"].unit.is_equivalent(survey.fZ_unit))

            self.assertTrue(np.isfinite(record["det_fZ"].value))
            self.assertGreater(record["det_fZ"].value, 0.0)

            self.assertTrue(record["det_JEZ"].unit.is_equivalent(survey.JEZ_unit))

            expected_jez = (su.nEZ[pInds] * tl.JEZ0[mode["hex"]][sInd]).to(
                survey.JEZ_unit
            )

            np.testing.assert_allclose(
                record["det_JEZ"].to_value(survey.JEZ_unit),
                expected_jez.value,
                rtol=1e-12,
            )

            for key in ("d", "phi", "dMag", "WA"):
                self.assertEqual(
                    record["det_params"][key].shape,
                    (pInds.size,),
                )

            self.assertTrue(np.all(np.isnan(record["det_params"]["dMag"])))

            self.assertEqual(record["FA_det_status"], 0)
            self.assertEqual(record["char_time"], 0.0 * u.day)
            self.assertIsNone(record["char_mode"])

            np.testing.assert_array_equal(
                record["char_status"],
                np.zeros(pInds.size, dtype=int),
            )

            np.testing.assert_array_equal(
                survey.lastDetected[sInd, 0],
                record["det_status"] == 1,
            )

            # Verify that the allocated exposure was covered by
            # observable keepout samples.
            exposure_start = tk.missionStart + record["arrival_time"] + overhead

            exposure_end = exposure_start + record["det_time"] * multiplier

            ko_times = survey.koTimes.tai.mjd

            start_mjd = exposure_start.tai.mjd
            end_mjd = exposure_end.tai.mjd

            self.assertGreaterEqual(start_mjd, ko_times[0])
            self.assertLessEqual(end_mjd, ko_times[-1])

            lower = max(
                np.searchsorted(ko_times, start_mjd) - 1,
                0,
            )

            upper = min(
                np.searchsorted(ko_times, end_mjd) + 1,
                ko_times.size,
            )

            self.assertTrue(
                np.all(
                    survey.koMaps[mode["syst"]["name"]][
                        sInd,
                        lower:upper,
                    ]
                )
            )

            cumulative_observing_time += allocated_times[sInd]

            self.assertAlmostEqual(
                record["exoplanetObsTime"].to_value(u.day),
                cumulative_observing_time.to_value(u.day),
            )

        # Verify orbital propagation for the populated system.
        expected_last_midpoint = (
            populated["arrival_time"]
            + overhead
            + populated["det_time"]
            - populated["det_time"] / (2.0 * survey.ntFlux)
        )

        self.assertAlmostEqual(
            survey.propagTimes[populated_index].to_value(u.day),
            expected_last_midpoint.to_value(u.day),
        )

        self.assertEqual(
            survey.propagTimes[empty_index],
            0.0 * u.day,
        )

        self.assertFalse(
            np.allclose(
                su.r.to_value(u.AU),
                initial_positions.to_value(u.AU),
            )
        )

        # Verify final mission resource accounting and termination.
        np.testing.assert_array_equal(
            survey.starVisits,
            np.ones(tl.nStars, dtype=int),
        )

        self.assertAlmostEqual(
            tk.exoplanetObsTime.to_value(u.day),
            expected_observing_time.to_value(u.day),
        )

        self.assertGreaterEqual(
            tk.currentTimeNorm,
            tk.exoplanetObsTime,
        )

        self.assertLessEqual(
            tk.currentTimeNorm,
            tk.missionLife.to(u.day),
        )

        self.assertAlmostEqual(
            (tk.currentTimeAbs - initial_absolute_time).to_value(u.day),
            tk.currentTimeNorm.to_value(u.day),
            places=9,
        )

        self.assertEqual(survey.starRevisit.size, 0)

        np.testing.assert_array_equal(
            survey.fullSpectra,
            np.zeros(su.nPlans, dtype=int),
        )

        np.testing.assert_array_equal(
            survey.partialSpectra,
            np.zeros(su.nPlans, dtype=int),
        )

        # Verify compatibility with the standard EXOSIMS DRM reader.
        np.testing.assert_array_equal(
            mission.DRM2array("star_ind"),
            np.array([empty_index, populated_index]),
        )

    def test_full_life_empty_system_observation(self):
        """Observe an empty planetary system without inventing properties."""
        specs = self.make_full_life_target_list_specs(
            empty_mission_star="STAR_B",
        )

        specs.update(
            forceStaticEphem=False,
            missionStart=60634.0,
            missionLife=(10.0 * u.day).to_value(u.year),
            missionPortion=1.0,
            ko_dtStep=1.0,
            settlingTime=0.1,
            ntFlux=4,
            seed=42,
        )

        specs["starlightSuppressionSystems"][0]["ohTime"] = 0.2
        specs["observingModes"][0]["timeMultiplier"] = 1.5

        survey = LIFESurveySimulation(**deepcopy(specs))

        su = survey.SimulatedUniverse
        tl = survey.TargetList
        tk = survey.TimeKeeping
        obs = survey.Observatory

        mode = tl.filter_mode

        self.assertEqual(tl.nStars, 2)
        self.assertEqual(su.nPlans, 1)

        sInd = int(np.flatnonzero(tl.Name == "STAR_B")[0])

        self.assertEqual(
            np.count_nonzero(su.plan2star == sInd),
            0,
        )

        initial_positions = su.r.copy()
        initial_propag_times = survey.propagTimes.copy()
        initial_time = tk.currentTimeNorm.copy()
        initial_obs_time = tk.exoplanetObsTime.copy()
        initial_absolute_time = tk.currentTimeAbs.copy()

        duration = 1.0 * u.day

        expected_allocation = (
            duration * mode["timeMultiplier"]
            + obs.settlingTime
            + mode["syst"]["ohTime"]
        )

        # An empty system must not invoke planetary photon-rate
        # calculations.
        with patch.object(
            survey,
            "get_life_target_detection_metrics",
            side_effect=AssertionError("Unexpected planetary detection calculation."),
        ) as metrics:
            (
                detected,
                fZ,
                JEZ,
                system_params,
                snr,
                false_alarm,
            ) = survey.observation_detection(
                sInd,
                duration,
                mode,
            )

        metrics.assert_not_called()

        # Mission time is consumed despite the absence of planets.
        self.assertAlmostEqual(
            (tk.currentTimeNorm - initial_time).to_value(u.day),
            expected_allocation.to_value(u.day),
        )

        self.assertAlmostEqual(
            (tk.exoplanetObsTime - initial_obs_time).to_value(u.day),
            expected_allocation.to_value(u.day),
        )

        self.assertAlmostEqual(
            (tk.currentTimeAbs - initial_absolute_time).to_value(u.day),
            expected_allocation.to_value(u.day),
            places=9,
        )

        # Empty per-planet outputs preserve their types and units.
        self.assertEqual(detected.shape, (0,))
        self.assertTrue(np.issubdtype(detected.dtype, np.integer))

        self.assertEqual(snr.shape, (0,))
        self.assertEqual(JEZ.shape, (0,))
        self.assertTrue(JEZ.unit.is_equivalent(survey.JEZ_unit))

        self.assertFalse(false_alarm)

        # The local zodiacal foreground is still present.
        self.assertTrue(fZ.unit.is_equivalent(survey.fZ_unit))
        self.assertTrue(np.isfinite(fZ.value))
        self.assertGreater(fZ.value, 0)

        for key in ("d", "phi", "dMag", "WA"):
            with self.subTest(parameter=key):
                self.assertEqual(system_params[key].shape, (0,))

        # The detection record must remain compatible with EXOSIMS.
        for column in range(4):
            with self.subTest(column=column):
                self.assertEqual(
                    survey.lastDetected[sInd, column].shape,
                    (0,),
                )

        # No planetary systems should have been propagated.
        np.testing.assert_array_equal(
            su.r.to_value(u.AU),
            initial_positions.to_value(u.AU),
        )

        np.testing.assert_array_equal(
            survey.propagTimes.to_value(u.day),
            initial_propag_times.to_value(u.day),
        )

        self.assertEqual(survey.DRM, [])

    def test_full_life_observation_detection(self):
        """Execute a physical observation and allocate mission time."""
        specs = self.make_full_life_target_list_specs()

        specs.update(
            forceStaticEphem=False,
            missionStart=60634.0,
            missionLife=(10.0 * u.day).to_value(u.year),
            missionPortion=1.0,
            ko_dtStep=1.0,
            settlingTime=0.1,
            ntFlux=4,
            seed=42,
        )

        specs["starlightSuppressionSystems"][0]["ohTime"] = 0.2

        specs["observingModes"][0]["timeMultiplier"] = 1.5

        survey = LIFESurveySimulation(**deepcopy(specs))

        su = survey.SimulatedUniverse
        tl = survey.TargetList
        tk = survey.TimeKeeping
        obs = survey.Observatory

        mode = tl.filter_mode

        sInd = 0
        duration = 1.0 * u.day

        pInds = np.flatnonzero(su.plan2star == sInd)
        other_indices = np.flatnonzero(su.plan2star != sInd)

        initial_positions = su.r.copy()
        initial_time = tk.currentTimeNorm.copy()
        initial_absolute_time = tk.currentTimeAbs.copy()
        initial_obs_time = tk.exoplanetObsTime.copy()

        overhead = obs.settlingTime + mode["syst"]["ohTime"]

        expected_allocation = duration * mode["timeMultiplier"] + overhead

        (
            detected,
            fZ,
            JEZ,
            system_params,
            snr,
            false_alarm,
        ) = survey.observation_detection(
            sInd,
            duration,
            mode,
        )

        # Verify mission-time and observing-budget advancement.
        self.assertAlmostEqual(
            (tk.currentTimeNorm - initial_time).to_value(u.day),
            expected_allocation.to_value(u.day),
        )

        self.assertAlmostEqual(
            (tk.currentTimeAbs - initial_absolute_time).to_value(u.day),
            expected_allocation.to_value(u.day),
            places=9,
        )

        self.assertAlmostEqual(
            (tk.exoplanetObsTime - initial_obs_time).to_value(u.day),
            expected_allocation.to_value(u.day),
        )

        expected_last_midpoint = (
            initial_time + overhead + duration - duration / (2.0 * survey.ntFlux)
        )

        self.assertAlmostEqual(
            survey.propagTimes[sInd].to_value(u.day),
            expected_last_midpoint.to_value(u.day),
        )

        # Verify physical detection results.
        self.assertEqual(snr.shape, (pInds.size,))
        self.assertTrue(np.all(np.isfinite(snr)))
        self.assertTrue(np.all(snr > 0))

        np.testing.assert_array_equal(
            detected,
            (snr >= mode["SNR"]).astype(int),
        )

        self.assertFalse(false_alarm)

        # Verify conventional diagnostic units and values.
        self.assertTrue(fZ.unit.is_equivalent(survey.fZ_unit))
        self.assertTrue(np.isfinite(fZ.value))
        self.assertGreater(fZ.value, 0)

        self.assertTrue(JEZ.unit.is_equivalent(survey.JEZ_unit))

        expected_jez = (su.nEZ[pInds] * tl.JEZ0[mode["hex"]][sInd]).to(survey.JEZ_unit)

        np.testing.assert_allclose(
            JEZ.to_value(survey.JEZ_unit),
            expected_jez.value,
            rtol=1e-12,
        )

        self.assertEqual(
            system_params["WA"].shape,
            (pInds.size,),
        )

        self.assertTrue(np.all(np.isnan(system_params["dMag"])))

        # Verify the inherited detection-record structure.
        np.testing.assert_array_equal(
            survey.lastDetected[sInd, 0],
            detected == 1,
        )

        np.testing.assert_allclose(
            survey.lastDetected[sInd, 3],
            system_params["WA"].to_value(u.arcsec),
        )

        # Only the observed planetary system is propagated.
        self.assertFalse(
            np.allclose(
                su.r[pInds].to_value(u.AU),
                initial_positions[pInds].to_value(u.AU),
            )
        )

        np.testing.assert_array_equal(
            su.r[other_indices].to_value(u.AU),
            initial_positions[other_indices].to_value(u.AU),
        )

        # Failed time allocation must not propagate planets.
        previous_time = tk.currentTimeNorm.copy()
        previous_obs_time = tk.exoplanetObsTime.copy()
        previous_positions = su.r.copy()
        previous_propag_times = survey.propagTimes.copy()

        with self.assertRaisesRegex(
            RuntimeError,
            "Could not allocate",
        ):
            survey.observation_detection(
                sInd,
                100.0 * u.day,
                mode,
            )

        self.assertEqual(tk.currentTimeNorm, previous_time)
        self.assertEqual(tk.exoplanetObsTime, previous_obs_time)

        np.testing.assert_array_equal(
            su.r.to_value(u.AU),
            previous_positions.to_value(u.AU),
        )

        np.testing.assert_array_equal(
            survey.propagTimes.to_value(u.day),
            previous_propag_times.to_value(u.day),
        )

        # DRM entries are created by the outer survey loop.
        self.assertEqual(survey.DRM, [])

    def test_full_life_temporal_detection_metrics(self):
        """Integrate physical LIFE sensitivity over evolving geometry."""
        specs = self.make_full_life_target_list_specs()

        specs.update(
            forceStaticEphem=False,
            missionStart=60634.0,
            missionLife=(10.0 * u.day).to_value(u.year),
            missionPortion=1.0,
            ko_dtStep=1.0,
            ntFlux=4,
            seed=42,
        )

        survey = LIFESurveySimulation(**deepcopy(specs))

        su = survey.SimulatedUniverse
        tl = survey.TargetList
        tk = survey.TimeKeeping

        mode = tl.filter_mode

        sInd = 0

        pInds = np.flatnonzero(su.plan2star == sInd)
        other_indices = np.flatnonzero(su.plan2star != sInd)

        initial_positions = su.r.copy()
        initial_propag_times = survey.propagTimes.copy()
        initial_time = tk.currentTimeNorm.copy()
        initial_obs_time = tk.exoplanetObsTime.copy()

        exposure_start = 1.0 * u.day
        duration = 4.0 * u.day

        context = tl.life_reference_context(
            tl,
            sInd,
            None,
            None,
            mode,
            tk,
        )

        rotation_angles = (
            np.asarray(specs["life_reference_observation"]["rotation_angles_deg"])
            * u.deg
        )

        original_metrics = survey.get_life_target_detection_metrics

        evaluated_snr = []
        evaluated_times = []

        def record_metrics(**inputs):
            """Record physical interval results without replacing physics."""
            result = original_metrics(**inputs)

            evaluated_snr.append(result["snr"].copy())
            evaluated_times.append(survey.propagTimes[sInd].copy())

            self.assertEqual(
                inputs["integration_time"],
                1.0 * u.day,
            )

            return result

        with patch.object(
            survey,
            "get_life_target_detection_metrics",
            side_effect=record_metrics,
        ) as metrics:
            result = survey.get_life_temporal_detection_metrics(
                sInd,
                duration,
                mode,
                exposure_start=exposure_start,
                rotation_angles=rotation_angles,
                sky_positions=context["sky_positions"],
                pixel_solid_angles=context["pixel_solid_angles"],
                detector_pixels_per_output=context["detector_pixels_per_output"],
                rotation_fractions=context["rotation_fractions"],
            )

        self.assertEqual(metrics.call_count, 4)

        np.testing.assert_array_equal(
            result["planet_indices"],
            pInds,
        )

        expected_midpoints = np.array([1.5, 2.5, 3.5, 4.5])

        np.testing.assert_allclose(
            result["midpoint_times"].to_value(u.day),
            expected_midpoints,
        )

        np.testing.assert_allclose(
            u.Quantity(evaluated_times).to_value(u.day),
            expected_midpoints,
        )

        self.assertEqual(
            result["interval_snr"].shape,
            (4, pInds.size),
        )

        self.assertTrue(np.all(np.isfinite(result["interval_snr"])))

        self.assertTrue(np.all(result["snr"] > 0))

        np.testing.assert_allclose(
            result["snr"],
            np.linalg.norm(np.asarray(evaluated_snr), axis=0),
            rtol=1e-12,
        )

        # The observing geometry must evolve during the exposure.
        longitudes = result["local_zodi_longitudes"].to_value(u.deg)

        longitude_change = (longitudes[-1] - longitudes[0] + 180) % 360 - 180

        self.assertGreater(abs(longitude_change), 0.01)

        # Only the observed planetary system is propagated.
        self.assertFalse(
            np.allclose(
                su.r[pInds].to_value(u.AU),
                initial_positions[pInds].to_value(u.AU),
            )
        )

        np.testing.assert_array_equal(
            su.r[other_indices].to_value(u.AU),
            initial_positions[other_indices].to_value(u.AU),
        )

        self.assertEqual(
            survey.propagTimes[sInd],
            4.5 * u.day,
        )

        other_stars = np.arange(tl.nStars) != sInd

        np.testing.assert_array_equal(
            survey.propagTimes[other_stars].to_value(u.day),
            initial_propag_times[other_stars].to_value(u.day),
        )

        # Temporal calculation does not allocate mission time.
        self.assertEqual(tk.currentTimeNorm, initial_time)
        self.assertEqual(tk.exoplanetObsTime, initial_obs_time)
        self.assertEqual(survey.DRM, [])

    def test_full_life_mission_detection_metrics(self):
        """Evaluate physical detection metrics from an initialized mission."""
        specs = self.make_full_life_target_list_specs()

        specs.update(
            forceStaticEphem=False,
            missionStart=60634.0,
            missionLife=(10.0 * u.day).to_value(u.year),
            missionPortion=1.0,
            ko_dtStep=1.0,
            nokoMap=False,
            nofZ=False,
            seed=42,
            nopar=True,
            checkInputs=True,
        )

        mission = MissionSim(**deepcopy(specs))

        survey = mission.SurveySimulation
        su = mission.SimulatedUniverse
        tl = mission.TargetList
        osys = mission.OpticalSystem
        tk = mission.TimeKeeping

        mode = tl.filter_mode

        wavelengths, bin_widths = osys.get_spectral_bins_from_mode(mode)

        # Use the explicitly configured reference observing geometry.
        rotation_angles = (
            np.asarray(specs["life_reference_observation"]["rotation_angles_deg"])
            * u.deg
        )

        initial_positions = su.r.copy()
        initial_time = tk.currentTimeNorm.copy()

        for sInd in range(tl.nStars):
            with self.subTest(target=tl.Name[sInd]):
                context = tl.life_reference_context(
                    tl,
                    sInd,
                    None,
                    None,
                    mode,
                    tk,
                )

                inputs = {
                    "sInd": sInd,
                    "wavelengths": wavelengths,
                    "bin_widths": bin_widths,
                    "sky_positions": context["sky_positions"],
                    "pixel_solid_angles": context["pixel_solid_angles"],
                    "rotation_angles": rotation_angles,
                    "mode": mode,
                    "local_zodi_longitude": context["local_zodi_longitude"],
                    "local_zodi_latitude": context["local_zodi_latitude"],
                    "detector_pixels_per_output": context["detector_pixels_per_output"],
                    "rotation_fractions": context["rotation_fractions"],
                }

                short = survey.get_life_target_detection_metrics(
                    **inputs,
                    integration_time=1.0 * u.hour,
                )

                long = survey.get_life_target_detection_metrics(
                    **inputs,
                    integration_time=4.0 * u.hour,
                )

                expected_indices = np.flatnonzero(su.plan2star == sInd)

                np.testing.assert_array_equal(
                    short["planet_indices"],
                    expected_indices,
                )

                self.assertEqual(
                    short["snr"].shape,
                    (len(expected_indices),),
                )

                self.assertTrue(np.all(np.isfinite(short["snr"])))

                self.assertTrue(np.all(short["snr"] > 0))

                # Photon-noise-limited SNR scales with sqrt(time).
                np.testing.assert_allclose(
                    long["snr"],
                    2.0 * short["snr"],
                    rtol=1e-12,
                    atol=0,
                )

                required_time = short["required_integration_time"]

                self.assertTrue(np.all(np.isfinite(required_time.value)))

                self.assertTrue(np.all(required_time > 0.0 * u.s))

                # Required integration time must recover the SNR threshold.
                threshold_snr = short["snr"] * np.sqrt(required_time.to_value(u.hour))

                np.testing.assert_allclose(
                    threshold_snr,
                    mode["SNR"],
                    rtol=1e-12,
                    atol=0,
                )

        # Evaluating sensitivity alone must not advance mission state.
        self.assertEqual(tk.currentTimeNorm, initial_time)
        self.assertEqual(survey.DRM, [])

        np.testing.assert_array_equal(
            su.r.to_value(u.AU),
            initial_positions.to_value(u.AU),
        )

    @unittest.skipUnless(
        os.environ.get("LIFE_LTC4_INTEGRATION") == "1",
        "Requires cached LTC4 catalog",
    )
    def test_catalog_only_initialization(self):
        """Initialize physical stellar data without observation-dependent calculations."""
        root = Path(__file__).resolve().parents[2]
        template = (
            root / "tests" / "TestSupport" / "test-scripts" / "template_minimal.json"
        )
        specs = json.loads(template.read_text(encoding="utf-8"))

        specs["modules"]["StarCatalog"] = "LIFEStarCatalog"
        specs["modules"]["TargetList"] = "LIFETargetList"

        specs.update(
            catalog_only=True,
            fillPhotometry=False,
            fillMissingBandMags=False,
            filterBinaries=False,
            verbose=False,
            optional_filters={
                "binary_filter": {"enabled": False},
            },
        )

        tl = LIFETargetList(**specs)

        self.assertGreater(tl.nStars, 0)
        self.assertEqual(len(tl.Teff), tl.nStars)
        self.assertEqual(len(tl.MsTrue), tl.nStars)
        self.assertFalse(hasattr(tl, "int_comp"))


if __name__ == "__main__":
    unittest.main(verbosity=2)

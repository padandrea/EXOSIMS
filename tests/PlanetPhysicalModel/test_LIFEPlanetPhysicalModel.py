"""Tests for the LIFE planetary thermal emission model."""

import unittest

import astropy.units as u
import numpy as np
from astropy.constants import h, c
from astropy.modeling.models import BlackBody

from EXOSIMS.PlanetPhysicalModel.LIFEPlanetPhysicalModel import (
    LIFEPlanetPhysicalModel,
)
from EXOSIMS.Prototypes.PlanetPhysicalModel import PlanetPhysicalModel


class TestLIFEPlanetPhysicalModel(unittest.TestCase):
    """Validate planetary thermal photon spectra."""

    def setUp(self):
        self.model = LIFEPlanetPhysicalModel(verbose=False)
        self.wavelengths = np.linspace(4, 18.5, 52) * u.um
        self.temperature = 288 * u.K
        self.radius = 1 * u.earthRad
        self.distance = 10 * u.pc

    def get_spectrum(self, temperature=None, radius=None, distance=None):
        return self.model.get_thermal_spectrum(
            self.wavelengths,
            self.temperature if temperature is None else temperature,
            self.radius if radius is None else radius,
            self.distance if distance is None else distance,
        )

    def test_inheritance(self):
        self.assertIsInstance(self.model, PlanetPhysicalModel)
        self.assertEqual(self.model._modtype, "PlanetPhysicalModel")

    def test_shape_and_units(self):
        flux = self.get_spectrum()

        self.assertEqual(flux.shape, (1, 52))
        self.assertEqual(
            flux.unit,
            u.photon / (u.s * u.m**2 * u.um),
        )

    def test_independent_blackbody_reference(self):
        blackbody = BlackBody(temperature=self.temperature)

        radiance = blackbody(self.wavelengths).to(
            u.W / (u.m**2 * u.um * u.sr),
            equivalencies=u.spectral_density(self.wavelengths),
        )

        energy_flux = (
            np.pi
            * u.sr
            * radiance
            * (self.radius / self.distance).decompose() ** 2
        )

        photon_energy = (h * c / self.wavelengths).to(u.J)

        reference = (energy_flux / photon_energy * u.photon).to(
            u.photon / (u.s * u.m**2 * u.um)
        )

        result = self.get_spectrum()

        np.testing.assert_allclose(
            result[0].value,
            reference.value,
            rtol=1e-10,
        )

    def test_radius_squared_scaling(self):
        np.testing.assert_allclose(
            self.get_spectrum(radius=2 * self.radius).value,
            4 * self.get_spectrum().value,
            rtol=1e-12,
        )

    def test_inverse_distance_squared_scaling(self):
        np.testing.assert_allclose(
            self.get_spectrum(distance=2 * self.distance).value,
            self.get_spectrum().value / 4,
            rtol=1e-12,
        )

    def test_temperature_scaling(self):
        hotter = self.get_spectrum(temperature=500 * u.K)
        colder = self.get_spectrum(temperature=200 * u.K)

        self.assertTrue(np.all(hotter > colder))

    def test_multiple_planets(self):
        flux = self.model.get_thermal_spectrum(
            self.wavelengths,
            [200, 288, 500] * u.K,
            [1, 1, 2] * u.earthRad,
            [10, 10, 20] * u.pc,
        )

        self.assertEqual(flux.shape, (3, 52))
        self.assertTrue(np.all(np.isfinite(flux.value)))
        self.assertTrue(np.all(flux.value > 0))

    def test_empty_population(self):
        flux = self.model.get_thermal_spectrum(
            self.wavelengths,
            [] * u.K,
            [] * u.earthRad,
            [] * u.pc,
        )

        self.assertEqual(flux.shape, (0, 52))

    def test_invalid_temperature(self):
        for temperature in [0, -100, np.nan]:
            with self.subTest(temperature=temperature):
                with self.assertRaises(ValueError):
                    self.get_spectrum(
                        temperature=temperature * u.K
                    )


if __name__ == "__main__":
    unittest.main()
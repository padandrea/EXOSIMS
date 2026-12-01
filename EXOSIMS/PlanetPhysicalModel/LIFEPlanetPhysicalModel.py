"""Thermal emission model for LIFE planets."""

import astropy.units as u
import numpy as np
from astropy.constants import c, h, k_B

from EXOSIMS.Prototypes.PlanetPhysicalModel import PlanetPhysicalModel


class LIFEPlanetPhysicalModel(PlanetPhysicalModel):
    """Planet physical model providing thermal photon spectra."""

    @staticmethod
    def get_thermal_spectrum(
        wavelengths,
        temperatures,
        radii,
        distances,
    ):
        """Calculate blackbody photon flux densities at the observer.

        Parameters
        ----------
        wavelengths : astropy.units.Quantity
            Wavelengths with length units.
        temperatures : astropy.units.Quantity
            Planetary temperatures.
        radii : astropy.units.Quantity
            Planetary radii.
        distances : astropy.units.Quantity
            Observer-to-planet distances.

        Returns
        -------
        astropy.units.Quantity
            Photon flux densities with shape
            (n_planets, n_wavelengths), in photon/(s m2 um).
        """
        wavelength_m = np.atleast_1d(wavelengths.to_value(u.m))
        temperature_k = np.atleast_1d(temperatures.to_value(u.K))
        radius_m = np.atleast_1d(radii.to_value(u.m))
        distance_m = np.atleast_1d(distances.to_value(u.m))

        for name, values in (
            ("wavelengths", wavelength_m),
            ("temperatures", temperature_k),
            ("radii", radius_m),
            ("distances", distance_m),
        ):
            if values.ndim != 1:
                raise ValueError(f"{name} must be one-dimensional.")

            if not np.all(np.isfinite(values) & (values > 0)):
                raise ValueError(
                    f"{name} must be finite and positive."
                )

        if wavelength_m.size == 0:
            raise ValueError("At least one wavelength is required.")

        if not (
            temperature_k.shape
            == radius_m.shape
            == distance_m.shape
        ):
            raise ValueError(
                "Temperatures, radii, and distances must "
                "have matching shapes."
            )

        hc_over_k = (h * c / k_B).to_value(u.m * u.K)
        speed_of_light = c.to_value(u.m / u.s)

        exponent = hc_over_k / (
            temperature_k[:, None] * wavelength_m[None, :]
        )

        with np.errstate(over="ignore"):
            photons = (
                2.0
                * np.pi
                * speed_of_light
                / wavelength_m[None, :] ** 4
                / np.expm1(exponent)
                * (radius_m / distance_m)[:, None] ** 2
            )

        flux = photons * u.photon / (u.s * u.m**3)

        return flux.to(u.photon / (u.s * u.m**2 * u.um))
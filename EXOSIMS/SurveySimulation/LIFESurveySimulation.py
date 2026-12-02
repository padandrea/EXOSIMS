"""Survey simulation interface for the LIFE nulling interferometer."""

import astropy.units as u
import numpy as np
from astropy.coordinates import BarycentricMeanEcliptic

from EXOSIMS.Prototypes.SurveySimulation import SurveySimulation


class LIFESurveySimulation(SurveySimulation):
    """LIFE survey simulation extending the EXOSIMS SurveySimulation.

    The base class retains responsibility for mission scheduling,
    observations, and simulation state.

    LIFE-specific methods coordinate the Observatory, ZodiacalLight,
    and OpticalSystem modules without duplicating their physics.

    Inherited constructor options and attributes are documented in the parent class.

    Args:
        scriptfile (str or None):
            Optional EXOSIMS input specification file.
        ntFlux (int):
            Number of time intervals for inherited flux calculations.
        nVisitsMax (int):
            Maximum number of detection visits per target.
        charMargin (float):
            Characterization integration-time margin.
        dt_max (float):
            Maximum revisit-window time in days.
        record_counts_path (str or None):
            Optional photon-count output path.
        revisit_wait (float or None):
            Optional minimum revisit delay in days.
        nokoMap (bool):
            Skip keepout-map generation.
        nofZ (bool):
            Skip zodiacal-minimum precomputation.
        cachedir (str or None):
            Optional cache directory; None selects the EXOSIMS default.
        defaultAddExoplanetObsTime (bool):
            Count idle time as exoplanet observing time.
        find_known_RV (bool):
            Identify targets with known radial-velocity planets.
        include_known_RV (str or None):
            Optional known-planet target list path.
        make_debug_bird_plots (bool):
            Enable inherited completeness diagnostic plots.
        debug_plot_path (str or None):
            Directory for diagnostic plots.
        **specs (dict):
            Configuration passed to the inherited EXOSIMS module.
    """

    @staticmethod
    def make_life_sky_grid(
        half_width: u.Quantity,
        pixels_per_axis: int,
    ) -> tuple[u.Quantity, u.Quantity]:
        """Generate a square sky grid and its pixel solid angles.

        Args:
            half_width (astropy.units.Quantity):
                Angular half-width of the square grid.
            pixels_per_axis (int):
                Number of pixels along each sky axis.

        Returns:
            tuple[astropy.units.Quantity, astropy.units.Quantity]:
                Sky offsets, shape (n_pixels, 2), in radians; pixel solid angles, shape
                (n_pixels,), in sr.

        Notes:
            This method generates the integration grid only.
            It does not impose an optical field-of-view taper.
        """
        if not isinstance(half_width, u.Quantity):
            raise TypeError("half_width must be an Astropy Quantity.")

        width_rad = half_width.to_value(u.rad)

        if np.ndim(width_rad) != 0 or not np.isfinite(width_rad) or width_rad <= 0:
            raise ValueError("half_width must be finite and positive.")

        if (
            not isinstance(pixels_per_axis, (int, np.integer))
            or isinstance(pixels_per_axis, (bool, np.bool_))
            or pixels_per_axis < 2
        ):
            raise ValueError("pixels_per_axis must be an integer >= 2.")

        n = int(pixels_per_axis)
        pixel_width = 2.0 * width_rad / n

        axis = (np.arange(n) + 0.5) * pixel_width - width_rad

        xx, yy = np.meshgrid(axis, axis, indexing="ij")

        sky_positions = np.stack((xx.ravel(), yy.ravel()), axis=-1) * u.rad

        pixel_solid_angles = np.full(n * n, pixel_width**2) * u.sr

        return sky_positions, pixel_solid_angles

    def get_life_zodiacal_rates(
        self,
        sInd: int,
        wavelengths: u.Quantity,
        bin_widths: u.Quantity,
        sky_positions: u.Quantity,
        pixel_solid_angles: u.Quantity,
        rotation_angles: u.Quantity,
        mode: dict,
        local_zodi_longitude: u.Quantity,
        local_zodi_latitude: u.Quantity,
        nEZ: float | None = None,
        nulling_baseline: u.Quantity | None = None,
    ) -> dict[str, u.Quantity]:
        """Calculate local and exozodiacal photon rates for one star.

        Uses the configured TargetList and SimulatedUniverse to obtain
        stellar properties and, when possible, the system's dust level.

        Args:
            sInd (int):
                Index of the target star.
            wavelengths (astropy.units.Quantity):
                Spectral-bin centers in length units.
            bin_widths (astropy.units.Quantity):
                Positive spectral-bin widths in length units.
            sky_positions (astropy.units.Quantity):
                Angular integration grid, shape (n_sky, 2).
            pixel_solid_angles (astropy.units.Quantity):
                Solid angles of grid pixels in sr.
            rotation_angles (astropy.units.Quantity):
                Projected array rotation angles.
            mode (dict):
                EXOSIMS observing-mode configuration.
            local_zodi_longitude (astropy.units.Quantity):
                Solar-relative target longitude.
            local_zodi_latitude (astropy.units.Quantity):
                Target ecliptic latitude.
            nEZ (float or None):
                Dust level in zodis; if None, use an unambiguous simulated system level.
            nulling_baseline (astropy.units.Quantity or None):
                Observation nulling baseline, or the configured default.

        Returns:
            dict[str, astropy.units.Quantity]:
                Local and exozodi left/right count rates, each shape (n_configurations,
                n_wavelengths) in 1/s.

        Notes:
            The exozodi is face-on and axisymmetric.
            The local foreground uses Mennesson, Darwinsim, or JWST.
            Optical field-of-view attenuation is not added here.
        """
        if (
            not isinstance(sInd, (int, np.integer))
            or isinstance(sInd, (bool, np.bool_))
            or sInd < 0
            or sInd >= len(self.TargetList.L)
        ):
            raise ValueError("sInd must identify a valid target star.")

        TL = self.TargetList
        ZL = self.ZodiacalLight
        Obs = self.Observatory
        OS = self.OpticalSystem

        # ---------------------------------------------------------
        # 1. Stellar parameters
        # ---------------------------------------------------------
        star_distance = TL.dist[sInd]
        star_luminosity = TL.L[sInd]

        # ---------------------------------------------------------
        # 2. Exozodiacal dust level
        # ---------------------------------------------------------
        if nEZ is None:
            SU = self.SimulatedUniverse
            planet_indices = np.flatnonzero(np.asarray(SU.plan2star) == sInd)

            if planet_indices.size == 0:
                raise ValueError(
                    "No planet-associated nEZ value for this star. "
                    "Provide an explicit nEZ."
                )

            dust_levels = np.asarray(SU.nEZ, dtype=float)[planet_indices]

            if not np.all(dust_levels == dust_levels[0]):
                raise ValueError(
                    "Multiple nEZ values found for one star. "
                    "Provide an explicit system-level nEZ."
                )

            nEZ = float(dust_levels[0])

        positions = Obs.get_collector_positions(
            rotation_angles,
            nulling_baseline=nulling_baseline,
        )

        absolute_longitude = None

        if mode.get("LIFE_local_zodi_model", "mennesson") == "jwst":
            if getattr(TL, "coords", None) is None:
                raise ValueError("JWST requires absolute target coordinates.")

            ecliptic = TL.coords[sInd].transform_to(BarycentricMeanEcliptic())

            absolute_longitude = ecliptic.lon
            local_zodi_latitude = ecliptic.lat

        return OS.get_life_zodiacal_rates(
            zodiacal_light=ZL,
            collector_positions=positions,
            wavelengths=wavelengths,
            bin_widths=bin_widths,
            sky_positions=sky_positions,
            pixel_solid_angles=pixel_solid_angles,
            star_distance=star_distance,
            star_luminosity=star_luminosity,
            nEZ=nEZ,
            mode=mode,
            local_zodi_longitude=local_zodi_longitude,
            local_zodi_latitude=local_zodi_latitude,
            absolute_longitude=absolute_longitude,
        )

    def make_life_rate_provider(self, reference_context):
        """Delegate reference spectral-rate construction to OpticalSystem.

        Args:
            reference_context (callable):
                Maps reference candidates to explicit observation conditions.

        Returns:
            callable:
                Reference spectral-rate provider using survey geometry.
        """
        if not callable(reference_context):
            raise TypeError("reference_context must be callable.")

        def checked_context(TL, sInd, fZ, JEZ, mode, TK):
            """Validate the target list before evaluating reference conditions."""
            if TL is not self.TargetList:
                raise ValueError("TargetList does not match survey.")

            return reference_context(TL, sInd, fZ, JEZ, mode, TK)

        def evaluate_observation(TL, **inputs):
            """Evaluate a reference observation using initialized survey geometry."""
            return self.get_life_detection_metrics(**inputs)

        return self.OpticalSystem.make_life_rate_provider(
            checked_context,
            evaluate_observation=evaluate_observation,
        )

    def get_life_target_detection_metrics(
        self,
        *,
        sInd: int,
        wavelengths: u.Quantity,
        bin_widths: u.Quantity,
        sky_positions: u.Quantity,
        pixel_solid_angles: u.Quantity,
        rotation_angles: u.Quantity,
        mode: dict,
        local_zodi_longitude: u.Quantity,
        local_zodi_latitude: u.Quantity,
        integration_time: u.Quantity,
        detector_pixels_per_output: float | np.ndarray,
        nEZ: float | None = None,
        nulling_baseline: u.Quantity | None = None,
        rotation_fractions: np.ndarray | None = None,
        snr_threshold: float | None = None,
    ) -> dict:
        """Calculate detection metrics from the physical simulated universe.

        Stellar and planetary properties are obtained directly from
        TargetList and SimulatedUniverse.

        The observing geometry and instrument configuration are supplied
        by the caller. All planets around the selected star are included
        in the photon-noise calculation.

        Args:
            sInd (int):
                Index of the target star.
            wavelengths (astropy.units.Quantity):
                Spectral-bin centers in length units.
            bin_widths (astropy.units.Quantity):
                Positive spectral-bin widths in length units.
            sky_positions (astropy.units.Quantity):
                Angular integration grid, shape (n_sky, 2).
            pixel_solid_angles (astropy.units.Quantity):
                Solid angles of grid pixels in sr.
            rotation_angles (astropy.units.Quantity):
                Projected array rotation angles.
            mode (dict):
                EXOSIMS observing-mode configuration.
            local_zodi_longitude (astropy.units.Quantity):
                Solar-relative target longitude.
            local_zodi_latitude (astropy.units.Quantity):
                Target ecliptic latitude.
            integration_time (astropy.units.Quantity):
                Total observation duration.
            detector_pixels_per_output (float or numpy.ndarray):
                Effective detector pixels per spectral channel and output.
            nEZ (float or None):
                Dust level in zodis; if None, use an unambiguous simulated system level.
            nulling_baseline (astropy.units.Quantity or None):
                Observation nulling baseline, or the configured default.
            rotation_fractions (numpy.ndarray or None):
                Fractions of total exposure assigned to rotations; None uses equal
                fractions.
            snr_threshold (float or None):
                Required detection SNR, or mode SNR when None.

        Returns:
            dict:
                Physical photon and noise rates, per-planet SNR, required integration
                time and planet indices.
        """
        TL = self.TargetList
        SU = self.SimulatedUniverse

        if (
            not isinstance(sInd, (int, np.integer))
            or isinstance(sInd, (bool, np.bool_))
            or sInd < 0
            or sInd >= len(TL.dist)
        ):
            raise ValueError("sInd must identify a valid target star.")

        pInds = np.flatnonzero(SU.plan2star == sInd)

        if pInds.size == 0:
            raise ValueError("Selected target contains no planets.")

        planet_positions = SU.planet_sky_positions[pInds]

        planet_spectra = SU.get_planet_spectra(
            wavelengths,
            pInds=pInds,
        )

        stellar_radius = TL.diameter[sInd] / 2

        stellar_spectrum = TL.blackbody_photon_flux_density(
            wavelengths,
            TL.Teff[sInd],
            TL.radius[sInd],
            TL.dist[sInd],
        )[0].to(u.photon / (u.s * u.m**2 * u.um))

        result = self.get_life_detection_metrics(
            sInd=sInd,
            wavelengths=wavelengths,
            bin_widths=bin_widths,
            planet_sky_positions=planet_positions,
            planet_spectral_fluxes=planet_spectra,
            stellar_angular_radius=stellar_radius,
            stellar_spectral_flux=stellar_spectrum,
            sky_positions=sky_positions,
            pixel_solid_angles=pixel_solid_angles,
            rotation_angles=rotation_angles,
            mode=mode,
            local_zodi_longitude=local_zodi_longitude,
            local_zodi_latitude=local_zodi_latitude,
            integration_time=integration_time,
            detector_pixels_per_output=detector_pixels_per_output,
            nEZ=nEZ,
            nulling_baseline=nulling_baseline,
            rotation_fractions=rotation_fractions,
            snr_threshold=snr_threshold,
        )

        result["planet_indices"] = pInds

        return result

    def get_life_detection_metrics(
        self,
        *,
        sInd: int,
        wavelengths: u.Quantity,
        bin_widths: u.Quantity,
        planet_sky_positions: u.Quantity,
        planet_spectral_fluxes: u.Quantity,
        stellar_angular_radius: u.Quantity,
        stellar_spectral_flux: u.Quantity,
        sky_positions: u.Quantity,
        pixel_solid_angles: u.Quantity,
        rotation_angles: u.Quantity,
        mode: dict,
        local_zodi_longitude: u.Quantity,
        local_zodi_latitude: u.Quantity,
        integration_time: u.Quantity,
        detector_pixels_per_output: float | np.ndarray,
        nEZ: float | None = None,
        nulling_baseline: u.Quantity | None = None,
        rotation_fractions: np.ndarray | None = None,
        snr_threshold: float | None = None,
    ) -> dict:
        """Assemble LIFE detection SNR and integration times for one star.

        Planet spectra have shape (n_planets, n_wavelengths) and units
        photon/(s m2 um); planet sky offsets have shape (n_planets, 2).
        All spectra are flux densities at the observer, not surface fluxes.
        The supplied total integration time is distributed over rotations.
        Other planets contribute photon noise to each candidate detection.
        This method does not generate spectra or propagate orbits.

        Args:
            sInd (int):
                Index of the target star.
            wavelengths (astropy.units.Quantity):
                Spectral-bin centers in length units.
            bin_widths (astropy.units.Quantity):
                Positive spectral-bin widths in length units.
            planet_sky_positions (astropy.units.Quantity):
                Planet angular offsets, shape (n_planets, 2).
            planet_spectral_fluxes (astropy.units.Quantity):
                Planet photon flux densities, shape (n_planets, n_wavelengths), in
                photon / (s m2 um).
            stellar_angular_radius (astropy.units.Quantity):
                Apparent angular radius of the star.
            stellar_spectral_flux (astropy.units.Quantity):
                Stellar photon flux density per wavelength in photon / (s m2 um).
            sky_positions (astropy.units.Quantity):
                Angular integration grid, shape (n_sky, 2).
            pixel_solid_angles (astropy.units.Quantity):
                Solid angles of grid pixels in sr.
            rotation_angles (astropy.units.Quantity):
                Projected array rotation angles.
            mode (dict):
                EXOSIMS observing-mode configuration.
            local_zodi_longitude (astropy.units.Quantity):
                Solar-relative target longitude.
            local_zodi_latitude (astropy.units.Quantity):
                Target ecliptic latitude.
            integration_time (astropy.units.Quantity):
                Total observation duration.
            detector_pixels_per_output (float or numpy.ndarray):
                Effective detector pixels per spectral channel and output.
            nEZ (float or None):
                Dust level in zodis; if None, use an unambiguous simulated system level.
            nulling_baseline (astropy.units.Quantity or None):
                Observation nulling baseline, or the configured default.
            rotation_fractions (numpy.ndarray or None):
                Fractions of total exposure assigned to rotations; None uses equal
                fractions.
            snr_threshold (float or None):
                Required detection SNR, or mode SNR when None.

        Returns:
            dict:
                Left/right planet, stellar and background rates, detector rates,
                spectral signal and variance rates, per-planet SNR and required
                integration times.
        """
        collector_positions = self.Observatory.get_collector_positions(
            rotation_angles,
            nulling_baseline=nulling_baseline,
        )

        zodiacal_rates = self.get_life_zodiacal_rates(
            sInd=sInd,
            wavelengths=wavelengths,
            bin_widths=bin_widths,
            sky_positions=sky_positions,
            pixel_solid_angles=pixel_solid_angles,
            rotation_angles=rotation_angles,
            mode=mode,
            local_zodi_longitude=local_zodi_longitude,
            local_zodi_latitude=local_zodi_latitude,
            nEZ=nEZ,
            nulling_baseline=nulling_baseline,
        )

        return self.OpticalSystem.get_life_detection_metrics(
            collector_positions=collector_positions,
            wavelengths=wavelengths,
            bin_widths=bin_widths,
            planet_sky_positions=planet_sky_positions,
            planet_spectral_fluxes=planet_spectral_fluxes,
            stellar_angular_radius=stellar_angular_radius,
            stellar_spectral_flux=stellar_spectral_flux,
            zodiacal_rates=zodiacal_rates,
            mode=mode,
            integration_time=integration_time,
            detector_pixels_per_output=detector_pixels_per_output,
            rotation_fractions=rotation_fractions,
            snr_threshold=snr_threshold,
        )

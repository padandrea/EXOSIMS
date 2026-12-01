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

        background, ez_method, n_radial, n_ez = OS.get_life_background_configuration(
            mode
        )

        local_method = OS.get_life_local_zodi_method(mode, background)

        positions = Obs.get_collector_positions(
            rotation_angles,
            nulling_baseline=nulling_baseline,
        )

        n_rotations = positions.shape[0]
        reference_positions = positions[0]

        def repeat_rotations(rate):
            """Broadcast rotation-invariant background rates.

            Args:
                rate (astropy.units.Quantity):
                    One-configuration background rate.

            Returns:
                astropy.units.Quantity:
                    Rate broadcast across requested rotations.
            """
            return np.broadcast_to(rate.value, (n_rotations, rate.shape[1])) * rate.unit

        if local_method != "grid" or ez_method != "grid":
            diameter = OS.pupilDiam.to_value(u.m)

            fov_radii = (wavelengths.to_value(u.m) / (2.0 * diameter)) * u.rad

            max_radius = np.max(fov_radii)

        # -----------------------------------------------------
        # Local zodiacal light: source brightness
        # -----------------------------------------------------

        local_model = mode.get("LIFE_local_zodi_model", "mennesson")

        local_arguments = {
            "wavelengths": wavelengths,
            "longitude": local_zodi_longitude,
            "latitude": local_zodi_latitude,
            "model": local_model,
        }

        if local_model == "jwst":
            if getattr(TL, "coords", None) is None:
                raise ValueError("JWST requires absolute target coordinates.")

            ecliptic = TL.coords[sInd].transform_to(BarycentricMeanEcliptic())

            local_arguments["absolute_longitude"] = ecliptic.lon
            local_arguments["latitude"] = ecliptic.lat

        local_spectrum = ZL.get_local_zodi_spectral_radiance(**local_arguments)

        # -----------------------------------------------------
        # Local zodiacal light: instrument transmission
        # -----------------------------------------------------

        if local_method == "analytic":

            local_left, local_right = OS.get_uniform_disk_background_rates(
                reference_positions,
                wavelengths,
                bin_widths,
                local_spectrum,
                mode,
            )

        elif local_method == "hankel_linear":

            radii = np.linspace(0.0, max_radius.to_value(u.rad), n_radial) * u.rad

            local_radial = (
                np.broadcast_to(
                    local_spectrum.value[None, :],
                    (n_radial, len(wavelengths)),
                )
                * local_spectrum.unit
            )

            local_left, local_right = OS.get_axisymmetric_background_rates(
                reference_positions,
                wavelengths,
                bin_widths,
                radii,
                local_radial,
                mode,
            )

        else:

            local_radiance = (
                np.broadcast_to(
                    local_spectrum.value[None, :],
                    (len(sky_positions), len(wavelengths)),
                )
                * local_spectrum.unit
            )

            local_left, local_right = OS.get_extended_background_rates(
                collector_positions=positions,
                wavelengths=wavelengths,
                bin_widths=bin_widths,
                sky_positions=sky_positions,
                spectral_radiance=local_radiance,
                pixel_solid_angles=pixel_solid_angles,
                mode=mode,
            )

        if local_method != "grid":
            local_left = repeat_rotations(local_left)
            local_right = repeat_rotations(local_right)

        # -----------------------------------------------------
        # Exozodiacal light: source and instrument transmission
        # -----------------------------------------------------

        if ez_method == "grid":

            exozodi_radiance = ZL.get_exozodi_spectral_radiance(
                sky_positions=sky_positions,
                wavelengths=wavelengths,
                nEZ=nEZ,
                star_distance=star_distance,
                star_luminosity=star_luminosity,
            )

            exozodi_left, exozodi_right = OS.get_extended_background_rates(
                collector_positions=positions,
                wavelengths=wavelengths,
                bin_widths=bin_widths,
                sky_positions=sky_positions,
                spectral_radiance=exozodi_radiance,
                pixel_solid_angles=pixel_solid_angles,
                mode=mode,
            )

        elif ez_method == "thin_rings":

            ez_radii, ez_fluxes = ZL.get_exozodi_thin_rings(
                wavelengths=wavelengths,
                nEZ=nEZ,
                star_distance=star_distance,
                star_luminosity=star_luminosity,
                fov_radii=fov_radii,
                n_rings=n_ez,
            )

            exozodi_left, exozodi_right = OS.get_thin_ring_background_rates(
                reference_positions,
                wavelengths,
                bin_widths,
                ez_radii,
                ez_fluxes,
                mode,
            )

        else:

            spacing = "log" if ez_method == "hankel_log" else "linear"

            ez_radii, ez_radiance = ZL.get_exozodi_radial_profile(
                wavelengths=wavelengths,
                nEZ=nEZ,
                star_distance=star_distance,
                star_luminosity=star_luminosity,
                outer_radius=max_radius,
                n_samples=n_ez,
                spacing=spacing,
            )

            if ez_radii.size:

                exozodi_left, exozodi_right = OS.get_axisymmetric_background_rates(
                    reference_positions,
                    wavelengths,
                    bin_widths,
                    ez_radii,
                    ez_radiance,
                    mode,
                )

            else:

                exozodi_left = np.zeros((1, len(wavelengths))) / u.s

                exozodi_right = exozodi_left.copy()

        if ez_method != "grid":
            exozodi_left = repeat_rotations(exozodi_left)
            exozodi_right = repeat_rotations(exozodi_right)

        return {
            "local_left": local_left,
            "local_right": local_right,
            "exozodi_left": exozodi_left,
            "exozodi_right": exozodi_right,
        }

    def make_life_rate_provider(self, reference_context):
        """Create a spectral-rate provider for hypothetical planets.

        reference_context must be a callable receiving:

            TL, sInd, fZ, JEZ, mode, TK

        It returns the assumed planetary temperature, position
        angle, explicit exozodi level, and observation geometry.

        Actual simulated planet properties are never required.

        Args:
            reference_context (callable):
                Maps (TL, sInd, fZ, JEZ, mode, TK) to assumed temperature, position
                angle, explicit nEZ and observation geometry.

        Returns:
            callable:
                Rate provider accepting (TL, sInds, fZ, JEZ, dMag, WA, mode, TK) and
                returning spectral signal and variance rates.
        """
        if not callable(reference_context):
            raise TypeError("reference_context must be callable.")

        def provider(TL, sInds, fZ, JEZ, dMag, WA, mode, TK):
            """Evaluate hypothetical planets using explicit reference conditions.

            Args:
                TL (TargetList):
                    Target list supplying stellar properties.
                sInds (array-like):
                    Indices of target stars.
                fZ (astropy.units.Quantity or None):
                    Local-zodi input supplied to the rate provider, in 1/arcsec2 when
                    specified.
                JEZ (astropy.units.Quantity or None):
                    Exozodi intensity input to the rate provider, in photon / (s m2 arcsec2)
                    when specified.
                dMag (float or array-like):
                    Band-integrated planet/star photon-flux contrast in magnitudes.
                WA (astropy.units.Quantity):
                    Planet angular separation from the host star.
                mode (dict):
                    EXOSIMS observing-mode configuration.
                TK (TimeKeeping or None):
                    Optional mission-time context.

            Returns:
                tuple[astropy.units.Quantity, astropy.units.Quantity]:
                    Signal and variance rates in 1/s, one row per hypothetical candidate.
            """
            if TL is not self.TargetList:
                raise ValueError("TargetList does not match survey.")

            sInds = np.atleast_1d(sInds)

            if (
                sInds.ndim != 1
                or sInds.size == 0
                or not np.issubdtype(sInds.dtype, np.integer)
                or np.any(sInds < 0)
                or np.any(sInds >= len(TL.dist))
            ):
                raise ValueError("Invalid target indices.")

            n_candidates = sInds.size

            def per_candidate(value, name):
                """Broadcast scalar reference inputs to candidates.

                Args:
                    value (array-like or None):
                        Scalar, vector or None to broadcast.
                    name (str):
                        Input name for validation errors.

                Returns:
                    list or numpy.ndarray:
                        One value for each candidate.
                """
                if value is None:
                    return [None] * n_candidates

                values = np.atleast_1d(value)

                if values.shape == (1,):
                    return [values[0]] * n_candidates

                if values.shape != (n_candidates,):
                    raise ValueError(f"{name} must match candidate count.")

                return values

            contrasts = per_candidate(dMag, "dMag")
            separations = per_candidate(WA, "WA")
            local_zodi = per_candidate(fZ, "fZ")
            exozodi = per_candidate(JEZ, "JEZ")

            wavelengths, bin_widths = self.OpticalSystem.get_spectral_bins_from_mode(
                mode
            )

            signal_rows = []
            variance_rows = []

            for i, sInd in enumerate(sInds):
                context = dict(
                    reference_context(
                        TL,
                        sInd,
                        local_zodi[i],
                        exozodi[i],
                        mode,
                        TK,
                    )
                )

                temperature = context.pop("temperature")
                position_angle = context.pop("position_angle")

                if context.get("nEZ") is None:
                    raise ValueError("Reference observations require explicit nEZ.")

                separation = separations[i].to_value(u.rad)
                angle = position_angle.to_value(u.rad)

                if (
                    not np.isfinite(separation)
                    or separation < 0
                    or not np.isfinite(angle)
                ):
                    raise ValueError("Invalid planet sky position.")

                planet_position = (
                    np.array(
                        [
                            [
                                separation * np.cos(angle),
                                separation * np.sin(angle),
                            ]
                        ]
                    )
                    * u.rad
                )

                stellar_spectrum = TL.blackbody_photon_flux_density(
                    wavelengths,
                    TL.Teff[sInd],
                    TL.radius[sInd],
                    TL.dist[sInd],
                )

                planet_spectrum = TL.PlanetPhysicalModel.get_spectrum_from_dmag(
                    wavelengths,
                    bin_widths,
                    stellar_spectrum,
                    contrasts[i],
                    temperature,
                )

                result = self.get_life_detection_metrics(
                    sInd=int(sInd),
                    wavelengths=wavelengths,
                    bin_widths=bin_widths,
                    planet_sky_positions=planet_position,
                    planet_spectral_fluxes=planet_spectrum,
                    stellar_angular_radius=TL.diameter[sInd] / 2,
                    stellar_spectral_flux=stellar_spectrum[0],
                    mode=mode,
                    integration_time=1 * u.s,
                    **context,
                )

                signal_rows.append(result["signal_rates"])
                variance_rows.append(result["noise_variance_rates"])

            return (
                np.concatenate(signal_rows, axis=0),
                np.concatenate(variance_rows, axis=0),
            )

        return provider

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
        if not isinstance(planet_sky_positions, u.Quantity):
            raise TypeError("planet_sky_positions must be an Astropy Quantity.")
        if not isinstance(planet_spectral_fluxes, u.Quantity):
            raise TypeError("planet_spectral_fluxes must be an Astropy Quantity.")

        planet_positions = np.atleast_2d(planet_sky_positions.to(u.rad))
        planet_fluxes = np.atleast_2d(
            planet_spectral_fluxes.to(u.photon / (u.s * u.m**2 * u.um))
        )
        n_wavelengths = np.atleast_1d(wavelengths).size
        n_planets = planet_positions.shape[0]

        if (
            planet_positions.shape != (n_planets, 2)
            or n_planets == 0
            or planet_fluxes.shape != (n_planets, n_wavelengths)
        ):
            raise ValueError(
                "Expected planet_sky_positions (n_planets, 2) and "
                "planet_spectral_fluxes (n_planets, n_wavelengths), "
                "with at least one planet."
            )

        optical_system = self.OpticalSystem
        collector_positions = self.Observatory.get_collector_positions(
            rotation_angles,
            nulling_baseline=nulling_baseline,
        )

        # Each planet can have a different thermal spectrum.
        planet_left_list = []
        planet_right_list = []
        for planet_index in range(n_planets):
            left, right = optical_system.get_planet_photon_rates(
                collector_positions,
                wavelengths,
                bin_widths,
                planet_positions[planet_index],
                planet_fluxes[planet_index],
                mode,
            )
            planet_left_list.append(left)
            planet_right_list.append(right)

        # (n_rotations, n_planets, n_wavelengths)
        planet_left = np.concatenate(planet_left_list, axis=1)
        planet_right = np.concatenate(planet_right_list, axis=1)

        stellar_left, stellar_right = optical_system.get_stellar_leakage_rates(
            collector_positions,
            wavelengths,
            bin_widths,
            stellar_angular_radius,
            stellar_spectral_flux,
            mode,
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

        dark_rate, read_variance_rate = optical_system.get_detector_noise_rates(
            wavelengths,
            detector_pixels_per_output,
            mode,
        )

        # Other planets also contribute photon shot noise. Assemble one
        # detection candidate at a time so its companions enter only the
        # variance, not the candidate's signal template.
        signal_list = []
        variance_list = []
        for planet_index in range(n_planets):
            background_rates = [
                (zodiacal_rates["local_left"], zodiacal_rates["local_right"]),
                (zodiacal_rates["exozodi_left"], zodiacal_rates["exozodi_right"]),
            ]
            if n_planets > 1:
                other_planets = np.arange(n_planets) != planet_index
                background_rates.append(
                    (
                        planet_left[:, other_planets, :].sum(axis=1),
                        planet_right[:, other_planets, :].sum(axis=1),
                    )
                )

            signal, variance = optical_system.assemble_life_signal_noise(
                planet_left=planet_left[:, planet_index : planet_index + 1, :],
                planet_right=planet_right[:, planet_index : planet_index + 1, :],
                stellar_left=stellar_left,
                stellar_right=stellar_right,
                background_rates=background_rates,
                detector_dark_rate=dark_rate,
                detector_read_variance_rate=read_variance_rate,
                rotation_fractions=rotation_fractions,
            )
            signal_list.append(signal)
            variance_list.append(variance)

        # One row per planet; columns are rotation-wavelength channels.
        signal_rates = np.concatenate(signal_list, axis=0)
        noise_variance_rates = np.concatenate(variance_list, axis=0)

        threshold = mode["SNR"] if snr_threshold is None else snr_threshold
        snr = optical_system.calc_life_snr(
            signal_rates,
            noise_variance_rates,
            integration_time,
        )
        required_time = optical_system.calc_life_int_time(
            signal_rates,
            noise_variance_rates,
            snr_threshold=threshold,
        )

        return {
            "planet_left": planet_left,
            "planet_right": planet_right,
            "stellar_left": stellar_left,
            "stellar_right": stellar_right,
            **zodiacal_rates,
            "detector_dark_rate": dark_rate,
            "detector_read_variance_rate": read_variance_rate,
            "signal_rates": signal_rates,
            "noise_variance_rates": noise_variance_rates,
            "snr": snr,
            "required_integration_time": required_time,
        }

"""LIFE-specific completeness and Monte Carlo detection statistics."""

import astropy.units as u
import numpy as np

from EXOSIMS.Prototypes.Completeness import Completeness
from EXOSIMS.OpticalSystem.LIFEOpticalSystem import LIFEOpticalSystem


class LIFECompleteness(Completeness):
    """LIFE completeness using thermal-IR detection calculations.

    Physical detection times are evaluated over fixed P-Pop planetary
    systems using explicit reference observing conditions.
    Conventional EXOSIMS completeness interfaces remain unsupported
    until population statistics are connected to TargetList initialization.

    Inherited constructor options and attributes are documented in the parent class.

    Args:
        minComp (float):
            Minimum completeness threshold.
        cachedir (str or None):
            Optional cache directory; None selects the EXOSIMS default.
        **specs (dict):
            Configuration passed to the inherited EXOSIMS module.
    """

    _modtype = "Completeness"

    @staticmethod
    def detection_times_from_rates(
        signal_rates,
        noise_variance_rates,
        snr_threshold,
        systematic_rates=None,
    ):
        """Calculate planet detection times from LIFE spectral rates.

        Args:
            signal_rates (astropy.units.Quantity):
                Signed signal rates in 1/s, shape (n_universes, n_planet_slots,
                n_channels).
            noise_variance_rates (astropy.units.Quantity):
                Noise variance rates in 1/s, same shape as signal_rates.
            snr_threshold (float):
                Required detection SNR.
            systematic_rates (astropy.units.Quantity or None):
                Optional systematic amplitude rates in 1/s, same shape.

        Returns:
            astropy.units.Quantity:
                Detection times, shape (n_universes, n_planet_slots), in seconds;
                positive infinity denotes unreachable detection.

        Notes:
            Each row represents one simulated universe for one target.
            Photon rates must already include the appropriate LIFE
            transmission, rotation, spectral and background calculations.
        """
        if not isinstance(signal_rates, u.Quantity):
            raise TypeError("signal_rates must be an Astropy Quantity.")

        if (
            signal_rates.ndim != 3
            or signal_rates.shape[0] == 0
            or signal_rates.shape[2] == 0
        ):
            raise ValueError(
                "signal_rates must have shape "
                "(n_universes, n_planet_slots, n_channels), "
                "with nonempty universe and channel axes."
            )

        required_times = LIFEOpticalSystem.calc_life_int_time(
            signal_rates,
            noise_variance_rates,
            snr_threshold=snr_threshold,
            systematic_rates=systematic_rates,
        )

        seconds = required_times.to_value(u.s)

        if np.any(np.isinf(seconds)) or np.any(np.isfinite(seconds) & (seconds <= 0)):
            raise ValueError("Instrument returned invalid detection times.")

        # LIFEOpticalSystem returns NaN when SNR is unreachable.
        # The Monte Carlo statistics use +inf for such planets.
        seconds = np.where(np.isnan(seconds), np.inf, seconds)

        return seconds * u.s

    @staticmethod
    def detection_times_from_survey(
        survey, observing_inputs, universes, observation_time
    ):
        """Collect physical LIFE detection times across simulated universes.

        observing_inputs contains the shared observing configuration for
        one target star, excluding planet inputs and integration_time.

        Each universe contains planet_sky_positions and
        planet_spectral_fluxes, plus optional system-level nEZ.

        Returns a Quantity of shape (n_universes, max_planets).
        Missing or undetectable planets are represented by +inf.

        Args:
            survey (LIFESurveySimulation):
                Object providing get_life_detection_metrics.
            observing_inputs (dict):
                Shared observing inputs for one star, excluding planet inputs and
                integration_time.
            universes (list or tuple):
                One dictionary per universe with planet positions, spectra and optional
                nEZ.
            observation_time (astropy.units.Quantity):
                Scalar observation duration.

        Returns:
            astropy.units.Quantity:
                Detection times in seconds, shape (n_universes, max_planets), padded
                with positive infinity.
        """
        if not callable(getattr(survey, "get_life_detection_metrics", None)):
            raise TypeError("survey must provide get_life_detection_metrics.")

        return LIFECompleteness.detection_times_from_evaluator(
            survey.get_life_detection_metrics,
            observing_inputs,
            universes,
            observation_time,
        )

    @staticmethod
    def detection_times_from_evaluator(
        evaluate_observation, observing_inputs, universes, observation_time
    ):
        """Calculate population detection times using an observation evaluator.

        Args:
            evaluate_observation (callable):
                Physical LIFE observation evaluator accepting explicit stellar,
                planetary and instrument inputs.
            observing_inputs (dict):
                Shared observing configuration for one target star.
            universes (list or tuple):
                Planet positions, spectra and optional dust levels for each
                simulated universe.
            observation_time (astropy.units.Quantity):
                Scalar observation duration.

        Returns:
            astropy.units.Quantity:
                Required detection times in seconds, shape
                (n_universes, max_planets). Missing and undetectable
                planets are represented by positive infinity.

        Notes:
            Does not require an initialized SurveySimulation object.
        """
        if not callable(evaluate_observation):
            raise TypeError("evaluate_observation must be callable.")

        if not isinstance(observing_inputs, dict):
            raise TypeError("observing_inputs must be a dictionary.")

        if not isinstance(universes, (list, tuple)) or not universes:
            raise ValueError("Provide at least one simulated universe.")

        if not isinstance(observation_time, u.Quantity):
            raise TypeError("observation_time must be a Quantity.")

        budget = np.asarray(observation_time.to_value(u.s))
        if budget.ndim != 0 or not np.isfinite(budget) or budget < 0:
            raise ValueError("observation_time must be finite and nonnegative.")

        forbidden = {
            "planet_sky_positions",
            "planet_spectral_fluxes",
            "integration_time",
        }
        if forbidden.intersection(observing_inputs):
            raise ValueError(
                "Remove planet inputs and integration_time from observing_inputs."
            )

        wavelengths = observing_inputs.get("wavelengths")
        if not isinstance(wavelengths, u.Quantity) or wavelengths.ndim != 1:
            raise ValueError("observing_inputs requires a wavelength array.")
        if wavelengths.size == 0:
            raise ValueError("The wavelength array cannot be empty.")

        flux_unit = u.photon / (u.s * u.m**2 * u.um)
        rows = []

        for universe in universes:
            if not isinstance(universe, dict):
                raise TypeError("Each universe must be a dictionary.")

            allowed = {
                "planet_sky_positions",
                "planet_spectral_fluxes",
                "nEZ",
            }
            if set(universe) - allowed:
                raise ValueError("Unexpected universe input.")
            if "nEZ" in universe and "nEZ" in observing_inputs:
                raise ValueError("Specify nEZ in only one input dictionary.")

            positions = universe.get("planet_sky_positions")
            spectra = universe.get("planet_spectral_fluxes")

            if not isinstance(positions, u.Quantity):
                raise TypeError("Planet positions must be Quantities.")
            if not isinstance(spectra, u.Quantity):
                raise TypeError("Planet spectra must be Quantities.")

            positions.to(u.rad)
            spectra.to(flux_unit)

            if positions.ndim != 2 or positions.shape[1] != 2:
                raise ValueError("Planet positions must have shape (n_planets, 2).")

            n_planets = positions.shape[0]
            if spectra.shape != (n_planets, wavelengths.size):
                raise ValueError(
                    "Planet spectra must have shape (n_planets, n_wavelengths)."
                )

            if n_planets == 0:
                rows.append(np.empty(0))
                continue

            result = evaluate_observation(
                **observing_inputs,
                **universe,
                integration_time=observation_time,
            )

            times = result["required_integration_time"]
            if not isinstance(times, u.Quantity):
                raise TypeError("Survey detection times must be Quantities.")

            values = np.asarray(times.to_value(u.s), dtype=float)
            if values.shape != (n_planets,):
                raise ValueError("Survey returned the wrong detection-time shape.")
            if np.any(np.isneginf(values) | (values <= 0)):
                raise ValueError("Survey returned invalid detection times.")

            rows.append(np.where(np.isnan(values), np.inf, values))

        max_planets = max(map(len, rows))
        result = np.full((len(rows), max_planets), np.inf)

        for index, values in enumerate(rows):
            result[index, : len(values)] = values

        return result * u.s

    @staticmethod
    def detection_statistics(detection_times, observation_time):
        """Estimate LIFE detection statistics across simulated universes.

        Args:
            detection_times (astropy.units.Quantity):
                Positive detection times or infinity, shape (n_universes,
                n_planet_slots).
            observation_time (astropy.units.Quantity):
                Finite nonnegative scalar observation budget.

        Returns:
            dict:
                Expected detections and probability of at least one detection; equal
                weights for universes.
        """
        if not isinstance(detection_times, u.Quantity):
            raise TypeError("detection_times must be an Astropy Quantity.")

        if not isinstance(observation_time, u.Quantity):
            raise TypeError("observation_time must be an Astropy Quantity.")

        times = np.asarray(detection_times.to_value(u.s), dtype=float)
        budget = np.asarray(observation_time.to_value(u.s), dtype=float)

        if times.ndim != 2 or times.shape[0] == 0:
            raise ValueError(
                "detection_times must have shape "
                "(n_universes, n_planet_slots), with at least one universe."
            )

        if np.any(np.isnan(times) | np.isneginf(times) | (times <= 0)):
            raise ValueError("Detection times must be positive or positive infinity.")

        if budget.ndim != 0 or not np.isfinite(budget) or budget < 0:
            raise ValueError("observation_time must be a finite nonnegative scalar.")

        detected = times <= float(budget)
        counts = np.count_nonzero(detected, axis=1)

        return {
            "expected_detections": float(np.mean(counts)),
            "probability_at_least_one": float(np.mean(counts > 0)),
        }

    def get_ppop_detection_times(self, TL, sInd, mode):
        """Calculate reference detection times for one P-Pop target.

        Args:
            TL (TargetList):
                Target list providing stellar properties and reference
                observing conditions.
            sInd (int):
                Filtered EXOSIMS target-star index.
            mode (dict):
                EXOSIMS observing-mode configuration.

        Returns:
            astropy.units.Quantity:
                Required integration times in seconds, shape
                (n_universes, max_planets). Missing and unreachable
                planets are represented by positive infinity.

        Raises:
            ValueError:
                Invalid target index, inconsistent stellar distances or
                ambiguous system-level exozodiacal dust values.
            NotImplementedError:
                Required LIFE population or observation interfaces are
                unavailable.

        Notes:
            Uses the Completeness planning population rather than the
            selected SimulatedUniverse realization. All planets in each
            system are evaluated together to include companion photon noise.
            Reference geometry is fixed and orbital motion during an
            observation is not included.
        """
        if (
            isinstance(sInd, (bool, np.bool_))
            or not isinstance(sInd, (int, np.integer))
            or not 0 <= sInd < TL.nStars
        ):
            raise ValueError("sInd must identify a valid target star.")

        population = self.PlanetPopulation
        physical_model = self.PlanetPhysicalModel
        optical_system = TL.OpticalSystem

        for owner, method in (
            (population, "get_ppop_star_id"),
            (population, "get_ppop_systems"),
            (physical_model, "get_thermal_spectrum"),
            (TL, "life_reference_context"),
            (optical_system, "get_life_reference_detection_metrics"),
        ):
            if not callable(getattr(owner, method, None)):
                raise NotImplementedError(
                    f"LIFE population detection times require {method}."
                )

        star_id = population.get_ppop_star_id(TL.Name[sInd])
        systems = population.get_ppop_systems(star_id)

        wavelengths, bin_widths = optical_system.get_spectral_bins_from_mode(mode)

        context = dict(
            TL.life_reference_context(
                TL,
                sInd,
                None,
                None,
                mode,
                None,
            )
        )

        # Planet properties come from the planning population rather than
        # the hypothetical reference planet used for sensitivity calculations.
        context.pop("temperature")
        context.pop("position_angle")
        context.pop("nEZ")

        stellar_spectrum = TL.blackbody_photon_flux_density(
            wavelengths,
            TL.Teff[sInd],
            TL.radius[sInd],
            TL.dist[sInd],
        )[0]

        observing_inputs = {
            "TL": TL,
            "sInd": int(sInd),
            "wavelengths": wavelengths,
            "bin_widths": bin_widths,
            "stellar_angular_radius": TL.diameter[sInd] / 2,
            "stellar_spectral_flux": stellar_spectrum,
            "mode": mode,
            **context,
        }

        universes = []

        for system in systems:
            n_planets = len(system["Rp"])

            if not np.allclose(
                system["star_distance"].to_value(u.pc),
                TL.dist[sInd].to_value(u.pc),
                rtol=1e-4,
                atol=1e-4,
            ):
                raise ValueError("P-Pop and TargetList stellar distances disagree.")

            spectra = physical_model.get_thermal_spectrum(
                wavelengths=wavelengths,
                temperatures=system["Tp"],
                radii=system["Rp"],
                distances=system["star_distance"],
            )

            universe = {
                "planet_sky_positions": system["planet_sky_positions"],
                "planet_spectral_fluxes": spectra,
            }

            if n_planets:
                dust_levels = np.asarray(system["nEZ"], dtype=float)

                if (
                    dust_levels.shape != (n_planets,)
                    or np.any(~np.isfinite(dust_levels))
                    or np.any(dust_levels < 0)
                    or not np.all(dust_levels == dust_levels[0])
                ):
                    raise ValueError("P-Pop requires one unambiguous system-level nEZ.")

                universe["nEZ"] = float(dust_levels[0])

            universes.append(universe)

        # The evaluator calculates required integration time from spectral
        # rates. A one-second exposure supplies its separate SNR evaluation
        # input without imposing a detection-time cutoff.
        return self.detection_times_from_evaluator(
            optical_system.get_life_reference_detection_metrics,
            observing_inputs,
            universes,
            1 * u.s,
        )

    def target_completeness(self, TL):
        """Require LIFE-specific planet-population detection calculations.

        Args:
            TL (TargetList):
                Target list supplying stellar properties.

        Raises:
            NotImplementedError:
                The LIFE-specific implementation is not available.
        """
        raise NotImplementedError(
            "LIFE target completeness requires simulated planetary systems "
            "and physically calculated detection times."
        )

    def comp_per_intTime(
        self,
        intTimes,
        TL,
        sInds,
        fZ,
        JEZ,
        WA,
        mode,
        C_b=None,
        C_sp=None,
        TK=None,
    ):
        """Require LIFE completeness as a function of integration time.

        Args:
            intTimes (astropy.units.Quantity):
                Integration time, scalar or one value per target.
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
            WA (astropy.units.Quantity):
                Planet angular separation from the host star.
            mode (dict):
                EXOSIMS observing-mode configuration.
            C_b (astropy.units.Quantity or None):
                Optional cached background rate.
            C_sp (astropy.units.Quantity or None):
                Optional cached systematic rate.
            TK (TimeKeeping or None):
                Optional mission-time context.

        Raises:
            NotImplementedError:
                The LIFE-specific implementation is not available.
        """
        raise NotImplementedError(
            "LIFE comp_per_intTime requires spectral detection times."
        )

    def completeness_update(self, TL, sInds, visits, dt):
        """Require LIFE-specific revisit completeness.

        Args:
            TL (TargetList):
                Target list supplying stellar properties.
            sInds (array-like):
                Indices of target stars.
            visits (array-like):
                Number of previous visits per target.
            dt (astropy.units.Quantity):
                Elapsed time since previous visits.

        Raises:
            NotImplementedError:
                The LIFE-specific implementation is not available.
        """
        raise NotImplementedError("LIFE revisit completeness is not implemented.")

    def comp_calc(self, smin, smax, dMag):
        """Reject the inherited reflected-light completeness calculation.

        Args:
            smin (numpy.ndarray):
                Minimum projected separation in AU.
            smax (numpy.ndarray):
                Maximum projected separation in AU.
            dMag (array-like):
                Limiting delta magnitude.

        Raises:
            NotImplementedError:
                The LIFE-specific implementation is not available.
        """
        raise NotImplementedError(
            "LIFE completeness cannot be calculated from "
            "reflected-light separation and dMag alone."
        )

    def dcomp_dt(
        self,
        intTimes,
        TL,
        sInds,
        fZ,
        JEZ,
        WA,
        mode,
        C_b=None,
        C_sp=None,
        TK=None,
    ):
        """Require a physical time-dependent LIFE completeness model.

        Args:
            intTimes (astropy.units.Quantity):
                Integration time, scalar or one value per target.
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
            WA (astropy.units.Quantity):
                Planet angular separation from the host star.
            mode (dict):
                EXOSIMS observing-mode configuration.
            C_b (astropy.units.Quantity or None):
                Optional cached background rate.
            C_sp (astropy.units.Quantity or None):
                Optional cached systematic rate.
            TK (TimeKeeping or None):
                Optional mission-time context.

        Raises:
            NotImplementedError:
                The LIFE-specific implementation is not available.
        """
        raise NotImplementedError(
            "LIFE completeness time derivatives are not implemented."
        )

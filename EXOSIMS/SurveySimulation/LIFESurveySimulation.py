"""Survey simulation interface for the LIFE nulling interferometer."""

import astropy.units as u
import numpy as np
from astropy.coordinates import BarycentricMeanEcliptic
from astropy.time import Time
from ortools.linear_solver import pywraplp
from scipy.optimize import minimize

from EXOSIMS.Prototypes.SurveySimulation import SurveySimulation


class LIFESurveySimulation(SurveySimulation):
    """LIFE survey simulation extending the EXOSIMS SurveySimulation.

    The base class provides module initialization, simulation state,
    and shared scheduling utilities.

    LIFE-specific methods implement detection-only mission scheduling
    and coordinate the Observatory, ZodiacalLight, and OpticalSystem
    modules without duplicating their physics.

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

    def reset_sim(self, genNewPlanets=True, rewindPlanets=True, seed=None):
        """Reset a LIFE mission using fixed P-Pop realizations.

        Args:
            genNewPlanets (bool):
                Advance to the next predefined P-Pop universe.
            rewindPlanets (bool):
                Restore initial orbital positions when retaining
                the current universe.
            seed (int or None):
                Random seed passed to the inherited reset method.

        Raises:
            ValueError:
                If the next universe is outside the catalog range.
        """
        if genNewPlanets:
            su = self.SimulatedUniverse
            current_id = su._outspec["ppop_universe_id"]

            su.select_ppop_universe(current_id + 1)

            # The newly selected universe is already initialized.
            rewindPlanets = False

        self._life_lookahead_config = None

        return super().reset_sim(
            genNewPlanets=False,
            rewindPlanets=rewindPlanets,
            seed=seed,
        )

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

    def run_sim(self):
        """Execute a single-visit, detection-only LIFE survey.

        Results are stored in the inherited Design Reference Mission
        (DRM) list using the conventional EXOSIMS detection fields.

        Notes:
            Target selection uses independent planning-population
            statistics. Realized planetary properties are accessed
            only after a target has been selected.

            Characterization, false alarms, revisits, and formation
            maneuvers are not modeled. Zero characterization times
            and statuses denote observations that were not performed.

            When no target is immediately eligible, the scheduler advances
            to a future keepout-grid epoch or observing block. The survey
            terminates when no further feasible observations remain or
            mission resources are exhausted.
        """
        OS = self.OpticalSystem
        TL = self.TargetList
        SU = self.SimulatedUniverse
        Obs = self.Observatory
        TK = self.TimeKeeping

        if OS.haveOcculter:
            raise NotImplementedError(
                "LIFE mission execution does not support occulter maneuvers."
            )

        det_mode = next(mode for mode in OS.observingModes if mode["detectionMode"])

        if det_mode is not TL.filter_mode:
            raise NotImplementedError(
                "LIFE mission execution requires the TargetList "
                "reference detection mode."
            )

        message = f"OB{TK.OBnumber}: LIFE detection survey beginning."
        self.logger.info(message)
        self.vprint(message)

        sInd = None
        ObsNum = len(self.DRM)

        termination_reason = "Mission resources exhausted."

        while not TK.mission_is_over(OS, Obs, det_mode):
            DRM, next_sInd, det_intTime, waitTime = self.next_target(
                sInd,
                det_mode,
            )

            if next_sInd is None:
                if self.advance_life_mission(det_mode):
                    continue

                termination_reason = "No further feasible LIFE observations."
                break

            sInd = next_sInd

            if waitTime is not None and waitTime != 0 * u.day:
                raise NotImplementedError(
                    "LIFE formation maneuver times are not yet supported."
                )

            ObsNum += 1

            DRM["star_ind"] = sInd
            DRM["star_name"] = TL.Name[sInd]
            DRM["arrival_time"] = TK.currentTimeNorm.to(u.day).copy()
            DRM["OB_nb"] = TK.OBnumber
            DRM["ObsNum"] = ObsNum

            pInds = np.flatnonzero(SU.plan2star == sInd)
            DRM["plan_inds"] = pInds

            (
                detected,
                det_fZ,
                det_JEZ,
                det_systemParams,
                det_SNR,
                FA,
            ) = self.observation_detection(
                sInd,
                det_intTime.copy(),
                det_mode,
            )

            DRM["det_time"] = det_intTime.to(u.day)
            DRM["det_status"] = detected
            DRM["det_SNR"] = det_SNR
            DRM["det_fZ"] = det_fZ.to(self.fZ_unit)
            DRM["det_JEZ"] = det_JEZ.to(self.JEZ_unit)
            DRM["det_params"] = det_systemParams

            # Preserve the conventional not-characterized status.
            # No characterization exposure or physical calculation occurs.
            DRM["char_time"] = 0.0 * u.day
            DRM["char_status"] = np.zeros(pInds.size, dtype=int)
            DRM["char_SNR"] = np.zeros(pInds.size, dtype=float)
            DRM["char_fZ"] = 0.0 * self.fZ_unit
            DRM["char_params"] = {}
            DRM["char_mode"] = None

            # False alarms are not modeled in the current LIFE survey.
            DRM["FA_det_status"] = int(FA)
            DRM["FA_char_status"] = 0
            DRM["FA_char_SNR"] = 0.0
            DRM["FA_char_JEZ"] = 0.0 * self.JEZ_unit
            DRM["FA_char_dMag"] = 0.0
            DRM["FA_char_WA"] = 0.0 * u.arcsec

            DRM["det_mode"] = {
                key: value
                for key, value in det_mode.items()
                if key not in ("inst", "syst")
            }

            DRM["exoplanetObsTime"] = TK.exoplanetObsTime.copy()

            self.DRM.append(DRM)

            message = (
                f"LIFE observation {ObsNum}: "
                f"{TL.Name[sInd]}, "
                f"{np.count_nonzero(detected == 1)} detections."
            )
            self.logger.info(message)
            self.vprint(message)

            if np.isinf(TK.OBduration) and TK.missionPortion < 1.0:
                observation_duration = TK.currentTimeNorm - DRM["arrival_time"]

                reserved_time = (
                    observation_duration * (1.0 - TK.missionPortion) / TK.missionPortion
                )

                reserved_time = min(
                    reserved_time,
                    TK.missionLife.to(u.day) - TK.currentTimeNorm,
                    TK.OBendTimes[TK.OBnumber] - TK.currentTimeNorm,
                )

                if reserved_time > 0 * u.day:
                    if not TK.allocate_time(
                        reserved_time,
                        addExoplanetObsTime=False,
                    ):
                        raise RuntimeError("Could not allocate LIFE non-science time.")

        message = (
            f"LIFE survey ended: {termination_reason} "
            f"Results stored in SurveySimulation.DRM."
        )
        self.logger.info(message)
        self.vprint(message)

    def advance_life_mission(self, mode):
        """Advance LIFE mission time when no target is immediately eligible.

        Args:
            mode (dict):
                Detection observing mode.

        Returns:
            bool:
                True if mission time or observing-block state advanced.
                False if no further advancement is feasible.

        Notes:
            Future scheduling uses only independent reference integration
            times, target visit counts, mission resources, and keepout
            geometry.

            Waiting within an observing block respects the inherited
            defaultAddExoplanetObsTime setting. Gaps between observing
            blocks are not charged as exoplanet observing time.

            Visibility is sampled using the existing keepout grid rather
            than continuously optimized observation start times.
        """
        if getattr(self, "_life_lookahead_config", None) is not None:
            if self.nVisitsMax <= 0:
                return False

            TK = self.TimeKeeping

            now = float(TK.currentTimeNorm.to_value(u.day))

            visited = frozenset(np.flatnonzero(self.starVisits > 0))

            epoch, actions = self._life_future_actions(
                now,
                visited,
            )

            if not actions or epoch <= now:
                return False

            return TK.allocate_time(
                (epoch - now) * u.day,
                addExoplanetObsTime=self.defaultAddExoplanetObsTime,
            )

        OS = self.OpticalSystem
        Obs = self.Observatory
        TK = self.TimeKeeping

        sInds = self.revisitFilter(
            self.intTimeFilterInds,
            TK.currentTimeNorm,
        )

        if sInds.size == 0:
            return False

        overhead = Obs.settlingTime + mode["syst"]["ohTime"]
        multiplier = float(mode["timeMultiplier"])

        remaining_mission_time = TK.missionLife.to(u.day) - TK.currentTimeNorm

        remaining_science_time = (
            TK.missionLife.to(u.day) * TK.missionPortion - TK.exoplanetObsTime
        )

        remaining_time = min(
            remaining_mission_time,
            remaining_science_time,
        )

        reference_times = self.calc_targ_intTime(
            sInds,
            TK.currentTimeAbs + np.zeros(sInds.size) * u.day,
            mode,
        )

        allocated_times = reference_times * multiplier + overhead

        valid = (
            np.isfinite(reference_times.to_value(u.day))
            & (reference_times > 0 * u.day)
            & (reference_times * multiplier <= OS.intCutoff)
            & (allocated_times <= remaining_time)
        )

        sInds = sInds[valid]

        if sInds.size == 0:
            return False

        # Reject advancement if none of the remaining targets has
        # any observable keepout samples after the earliest exposure start.
        exposure_start = TK.currentTimeAbs + overhead

        ko_times = self.koTimes.tai.mjd
        ko_map = self.koMaps[mode["syst"]["name"]]

        future_start = np.searchsorted(
            ko_times,
            exposure_start.tai.mjd,
            side="left",
        )

        if future_start >= ko_times.size:
            return False

        if not np.any(ko_map[sInds, future_start:]):
            return False

        current_time = TK.currentTimeNorm.copy()
        block_end = TK.OBendTimes[TK.OBnumber]

        # Move to the next observing block when the current one ends.
        if current_time >= block_end:
            if TK.OBnumber + 1 >= len(TK.OBstartTimes):
                return False

            previous_block = TK.OBnumber

            TK.advancetToStartOfNextOB()

            if TK.currentTimeNorm < current_time or TK.OBnumber <= previous_block:
                raise RuntimeError(
                    "LIFE observing-block advancement made no valid progress."
                )

            return True

        # Retry at the next keepout-grid epoch or the end of the
        # current observing block, whichever occurs first.
        grid_times = (self.koTimes - TK.missionStart).to(u.day)

        future_grid_times = grid_times[grid_times > current_time]

        if future_grid_times.size == 0:
            return False

        next_time = min(
            future_grid_times[0],
            block_end,
            TK.missionLife.to(u.day),
        )

        idle_time = next_time - current_time

        if idle_time <= 0 * u.day:
            return False

        success = TK.allocate_time(
            idle_time,
            addExoplanetObsTime=self.defaultAddExoplanetObsTime,
        )

        if not success:
            return False

        if TK.currentTimeNorm <= current_time:
            raise RuntimeError("LIFE mission-time advancement made no progress.")

        return True

    def initialize_life_bilp(self, budget, mode):
        """Select a fixed-exposure LIFE target subset using BILP.

        Args:
            budget (astropy.units.Quantity):
                Total available observing time, including overhead.
            mode (dict):
                LIFE reference detection observing mode.

        Returns:
            astropy.units.Quantity:
                Initial science integration times in days, with zero
                assigned to unselected targets.

        Notes:
            Adapted from the fixed-time BILP initialization in
            EXOSIMS SLSQPScheduler. Uses exact expected planet
            counts from the independent planning population.

            This is a static allocation, not a chronological schedule.
        """
        TL = self.TargetList
        OS = self.OpticalSystem
        Obs = self.Observatory

        if mode is not TL.filter_mode:
            raise ValueError("BILP requires the LIFE reference observing mode.")

        if not isinstance(budget, u.Quantity):
            raise TypeError("budget must be a time Quantity.")

        total = np.asarray(budget.to_value(u.day), dtype=float)

        if total.ndim != 0 or not np.isfinite(total) or total < 0:
            raise ValueError("budget must be finite, nonnegative and scalar.")

        overhead = (Obs.settlingTime + mode["syst"]["ohTime"]).to_value(u.day)

        multiplier = float(mode["timeMultiplier"])

        if not np.isfinite(overhead) or overhead < 0:
            raise ValueError("Observation overhead must be finite and nonnegative.")

        if not np.isfinite(multiplier) or multiplier < 1:
            raise ValueError("timeMultiplier must be finite and at least one.")

        times = np.asarray(TL.int_tmin.to_value(u.day), dtype=float)

        if times.shape != (TL.nStars,):
            raise ValueError("Reference integration times must match the target list.")

        allocation = np.zeros(TL.nStars)
        costs = times * multiplier + overhead
        cutoff = OS.intCutoff.to_value(u.day)

        valid = (
            np.isfinite(times)
            & (times > 0)
            & (times * multiplier <= cutoff)
            & (costs <= total)
        )

        sInds = np.flatnonzero(valid)

        if sInds.size == 0:
            return allocation * u.day

        statistics = self.Completeness.get_ppop_detection_statistics(
            times[sInds] * u.day,
            TL,
            sInds,
            mode,
            continuous=False,
        )

        rewards = np.asarray(
            statistics["expected_detections"],
            dtype=float,
        )

        if (
            rewards.shape != sInds.shape
            or np.any(~np.isfinite(rewards))
            or np.any(rewards < 0)
        ):
            raise ValueError("Invalid LIFE expected detection counts.")

        productive = rewards > 0
        sInds = sInds[productive]
        rewards = rewards[productive]

        if sInds.size == 0:
            return allocation * u.day

        solver = pywraplp.Solver(
            "LIFEBILP",
            pywraplp.Solver.CBC_MIXED_INTEGER_PROGRAMMING,
        )

        variables = [solver.IntVar(0, 1, f"x{index}") for index in sInds]

        constraint = solver.Constraint(
            0.0,
            float(total),
        )

        objective = solver.Objective()

        for variable, index, reward in zip(variables, sInds, rewards):
            constraint.SetCoefficient(variable, float(costs[index]))
            objective.SetCoefficient(variable, float(reward))

        objective.SetMaximization()
        solver.SetTimeLimit(5 * 60 * 1000)

        status = solver.Solve()

        if status != pywraplp.Solver.OPTIMAL:
            raise RuntimeError("LIFE BILP did not establish an optimal solution.")

        selected = np.array([variable.solution_value() > 0.5 for variable in variables])

        selected_indices = sInds[selected]

        if np.sum(costs[selected_indices]) > total + 1e-10:
            raise RuntimeError("LIFE BILP exceeded the observing budget.")

        allocation[selected_indices] = times[selected_indices]

        return allocation * u.day

    def life_expected_yield_objective(self, t, sInds, mode):
        """Return the LIFE SLSQP objective and analytical Jacobian.

        Args:
            t (numpy.ndarray):
                Science integration times in days, without units.
            sInds (numpy.ndarray):
                Target-star indices aligned with the integration times.
            mode (dict):
                LIFE reference detection observing mode.

        Returns:
            tuple:
                Negative expected detection count and its gradient
                with respect to integration times in days.

        Notes:
            Adapted from the EXOSIMS SLSQPScheduler
            objective and Jacobian. Both are evaluated together to
            avoid redundant completeness calculations.

            Continuous completeness must be configured before use.
            Zero-time targets are retained in the gradient.
        """
        TL = self.TargetList

        if mode is not TL.filter_mode:
            raise ValueError("SLSQP requires the LIFE reference observing mode.")

        t = np.asarray(t, dtype=float)
        sInds = np.asarray(sInds)

        if t.ndim != 1 or t.shape != sInds.shape:
            raise ValueError("Integration times must match the target indices.")

        statistics = self.Completeness.get_ppop_detection_statistics(
            t * u.day,
            TL,
            sInds,
            mode,
            continuous=True,
        )

        expected = np.asarray(
            statistics["expected_detections"],
            dtype=float,
        )

        derivative = np.asarray(
            statistics["d_expected_detections_dt"].to_value(1 / u.day),
            dtype=float,
        )

        if (
            expected.shape != t.shape
            or derivative.shape != t.shape
            or np.any(~np.isfinite(expected))
            or np.any(~np.isfinite(derivative))
        ):
            raise ValueError("Invalid continuous LIFE objective or gradient.")

        return -float(np.sum(expected)), -derivative

    def optimize_life_expected_yield(self, budget, mode, n_bins=400):
        """Optimize LIFE integration times using BILP and SLSQP.

        Args:
            budget (astropy.units.Quantity):
                Total available observing time, including overhead.
            mode (dict):
                LIFE reference detection observing mode.
            n_bins (int):
                Number of time intervals for continuous completeness.

        Returns:
            astropy.units.Quantity:
                Optimized science integration times in days for all targets.

        Notes:
            Uses the BILP allocation as the initial SLSQP solution.
            Observation overhead is reserved for the selected subset
            throughout optimization.

            The final allocation is evaluated using exact population
            statistics. Retain the BILP allocation if SLSQP reduces
            the exact expected detection count.

            This is a static allocation with a fixed candidate subset.
        """
        initial = self.initialize_life_bilp(budget, mode)

        sInds = np.flatnonzero(initial.to_value(u.day) > 0)

        if sInds.size == 0:
            return initial

        TL = self.TargetList
        OS = self.OpticalSystem
        Obs = self.Observatory

        total = float(budget.to_value(u.day))

        overhead = float((Obs.settlingTime + mode["syst"]["ohTime"]).to_value(u.day))

        multiplier = float(mode["timeMultiplier"])

        science_budget = (total - sInds.size * overhead) / multiplier

        upper = min(
            science_budget,
            float(OS.intCutoff.to_value(u.day)) / multiplier,
        )

        if upper <= 0:
            raise RuntimeError("No science time remains after overhead.")

        t0 = initial[sInds].to_value(u.day)

        if np.sum(t0) > science_budget + 1e-10 or np.any(t0 > upper + 1e-10):
            raise RuntimeError("Initial BILP allocation is infeasible.")

        constraints = {
            "type": "ineq",
            "fun": lambda t: science_budget - np.sum(t),
            "jac": lambda t: -np.ones_like(t),
        }

        bounds = [(0.0, upper)] * sInds.size

        previous_config = getattr(
            self.Completeness,
            "_continuous_completeness_config",
            None,
        )

        try:
            self.Completeness.configure_continuous_completeness(
                max_time=upper * u.day,
                n_bins=n_bins,
            )

            result = minimize(
                self.life_expected_yield_objective,
                np.minimum(t0, upper),
                args=(sInds, mode),
                jac=True,
                method="SLSQP",
                bounds=bounds,
                constraints=constraints,
                options={
                    "maxiter": 200,
                    "ftol": 1e-9,
                },
            )

        finally:
            if previous_config is None:
                self.Completeness.configure_continuous_completeness()
            else:
                seconds, previous_bins = previous_config

                self.Completeness.configure_continuous_completeness(
                    max_time=seconds * u.s,
                    n_bins=previous_bins,
                )

        if not result.success:
            raise RuntimeError(f"LIFE SLSQP optimization failed: {result.message}")

        optimized = np.asarray(result.x, dtype=float)

        if (
            optimized.shape != t0.shape
            or np.any(~np.isfinite(optimized))
            or np.any(optimized < -1e-10)
            or np.any(optimized > upper + 1e-10)
            or np.sum(optimized) > science_budget + 1e-10
        ):
            raise RuntimeError("LIFE SLSQP returned an infeasible allocation.")

        optimized = np.clip(optimized, 0.0, upper)

        # Repair small numerical violations of the time constraint.
        used_time = np.sum(optimized)

        if used_time > science_budget:
            optimized *= science_budget / used_time

        initial_statistics = self.Completeness.get_ppop_detection_statistics(
            t0 * u.day,
            TL,
            sInds,
            mode,
            continuous=False,
        )

        optimized_statistics = self.Completeness.get_ppop_detection_statistics(
            optimized * u.day,
            TL,
            sInds,
            mode,
            continuous=False,
        )

        initial_yield = np.sum(initial_statistics["expected_detections"])

        optimized_yield = np.sum(optimized_statistics["expected_detections"])

        if optimized_yield < initial_yield:
            return initial

        allocation = np.zeros(TL.nStars) * u.day
        allocation[sInds] = optimized * u.day

        return allocation

    def configure_life_chronological_policy(
        self,
        policy="lookahead",
        depth=1,
        beam_width=8,
        random_seed=42,
        n_bins=400,
    ):
        """Configure a chronological LIFE scheduling policy.

        Greedy and randomized scheduling share the Lookahead
        exposure candidates. SLSQP and AYO construct static
        allocations and use a common visibility-aware dispatch.
        """
        if policy not in ("greedy", "lookahead", "random", "slsqp", "ayo"):
            raise ValueError("Unknown LIFE scheduling policy.")

        if self.TimeKeeping.currentTimeNorm != 0 * u.day:
            raise ValueError("Configure the policy at mission start.")

        if np.any(self.starVisits):
            raise ValueError("Configure the policy before observations.")

        self.configure_life_lookahead(
            depth=depth if policy == "lookahead" else 1,
            beam_width=beam_width,
        )

        config = self._life_lookahead_config
        config["policy"] = policy

        TL = self.TargetList
        comp = self.Completeness
        mode = config["mode"]

        if policy == "lookahead":
            return

        if policy == "random":
            rng = np.random.default_rng(random_seed)

            config["random_priority"] = rng.permutation(TL.nStars)

            return

        if policy == "greedy":
            first_detection_times = []

            for sInd in range(TL.nStars):
                matrix = comp.get_ppop_detection_times(
                    TL,
                    sInd,
                    mode,
                ).to_value(u.day)

                first = np.min(
                    matrix,
                    axis=1,
                    initial=np.inf,
                )

                first_detection_times.append(np.sort(first))

            config["first_detection_times"] = first_detection_times

            return

        budget = config["end"]
        overhead = config["overhead"]
        multiplier = config["multiplier"]

        if budget <= overhead:
            allocation = np.zeros(TL.nStars)

        elif policy == "slsqp":
            allocation = self.optimize_life_expected_yield(
                budget * u.day,
                mode,
                n_bins=n_bins,
            ).to_value(u.day)

        else:
            from EXOSIMS.util.LIFEAYO import allocate_ayo

            upper = min(
                config["cutoff"],
                (budget - overhead) / multiplier,
            )

            curves = []

            for sInd in range(TL.nStars):
                matrix = comp.get_ppop_detection_times(
                    TL,
                    sInd,
                    mode,
                )

                fitted = comp._fit_detection_curves(
                    matrix,
                    upper * 86400.0,
                    n_bins,
                )

                curves.append(fitted["expected_detections"][0])

            allocation = allocate_ayo(
                curves,
                config["options"],
                budget,
                overhead,
                multiplier,
            )

        if (
            allocation.shape != (TL.nStars,)
            or np.any(~np.isfinite(allocation))
            or np.any(allocation < 0)
            or np.any(allocation > config["cutoff"] + 1e-9)
        ):
            raise RuntimeError("Invalid LIFE allocation.")

        charged = multiplier * np.sum(allocation) + overhead * np.count_nonzero(
            allocation
        )

        if charged > budget + 1e-9:
            raise RuntimeError("LIFE allocation exceeded the budget.")

        config["planned_allocation"] = allocation.copy()

        statistics = comp.get_ppop_detection_statistics(
            allocation * u.day,
            TL,
            np.arange(TL.nStars),
            mode,
        )

        options = []

        for exposure, reward in zip(
            allocation,
            statistics["expected_detections"],
        ):
            if exposure > 0 and reward > 0:
                rate = reward / (overhead + multiplier * exposure)

                options.append(
                    (
                        np.array([exposure]),
                        np.array([reward]),
                        np.array([rate]),
                    )
                )

            else:
                options.append(
                    (
                        np.empty(0),
                        np.empty(0),
                        np.empty(0),
                    )
                )

        config["options"] = options

    def configure_life_lookahead(self, depth=1, beam_width=8):
        """Configure chronological expected-yield scheduling.

        Depth k counts the immediate observation and k-1 future observations.

        Depth one uses immediate reward-rate ranking. Larger depths use
        beam search. The simple Greedy reference is a separate policy.

        Candidate integration times are derived from the independent
        planning population. All targets may enter the schedule.

        Currently supports single-block missions with missionPortion=1.
        Pass depth=None to restore the reference scheduling policy.
        """
        if depth is None:
            self._life_lookahead_config = None
            return

        if depth not in (1, 2, 3, 5):
            raise ValueError("Lookahead depth must be 1, 2, 3 or 5.")

        if not isinstance(beam_width, int) or beam_width < 1:
            raise ValueError("beam_width must be a positive integer.")

        TL = self.TargetList
        TK = self.TimeKeeping
        mode = TL.filter_mode

        if TK.missionPortion != 1.0 or len(TK.OBendTimes) != 1:
            raise NotImplementedError(
                "Lookahead requires one observing block and missionPortion=1."
            )

        if self.OpticalSystem.haveOcculter:
            raise NotImplementedError("Occulter maneuvers are unsupported.")

        overhead = float(
            (self.Observatory.settlingTime + mode["syst"]["ohTime"]).to_value(u.day)
        )

        multiplier = float(mode["timeMultiplier"])

        cutoff = self.OpticalSystem.intCutoff.to_value(u.day) / multiplier

        if not np.isfinite(overhead) or overhead < 0:
            raise ValueError("Invalid observation overhead.")

        if not np.isfinite(multiplier) or multiplier < 1:
            raise ValueError("Invalid observation time multiplier.")

        grid = (self.koTimes - TK.missionStart).to_value(u.day)

        visible = np.asarray(
            self.koMaps[mode["syst"]["name"]],
            dtype=bool,
        )

        if (
            grid.size < 2
            or np.any(np.diff(grid) <= 0)
            or visible.shape != (TL.nStars, grid.size)
        ):
            raise ValueError("Invalid LIFE keepout grid.")

        mission_end = min(
            TK.missionLife.to_value(u.day),
            TK.OBendTimes[0].to_value(u.day),
        )

        if grid[-1] < mission_end - 1e-9:
            endpoint = TK.missionStart + np.array([mission_end]) * u.day

            systems = {
                m["syst"]["name"]: m["syst"]
                for m in self.OpticalSystem.observingModes
            }

            names = list(self.koMaps)
            keys = (
                "koAngles_Sun",
                "koAngles_Moon",
                "koAngles_Earth",
                "koAngles_Small",
            )

            koangles = np.asarray(
                [[systems[name][key] for key in keys] for name in names]
            )

            obs = self.Observatory

            # Use the native direct ephemeris path at the endpoint
            # to avoid the known Earth interpolation boundary bug.
            previous = obs.has_earth_pos_interp
            obs.has_earth_pos_interp = False

            try:
                endpoint_map = obs.keepout(
                    TL,
                    np.arange(TL.nStars),
                    endpoint,
                    koangles,
                )
            finally:
                obs.has_earth_pos_interp = previous

            for i, name in enumerate(names):
                self.koMaps[name] = np.concatenate(
                    (self.koMaps[name], endpoint_map[i]),
                    axis=1,
                )

            self.koTimes = Time(
                np.concatenate(
                    (self.koTimes.tai.mjd, endpoint.tai.mjd)
                ),
                format="mjd",
                scale="tai",
            )

            self.koTimes_mjd = self.koTimes.mjd
            grid = (self.koTimes - TK.missionStart).to_value(u.day)
            visible = self.koMaps[mode["syst"]["name"]]

        # First unavailable sample at or after every grid point.
        next_bad = np.minimum.accumulate(
            np.where(
                visible,
                grid.size,
                np.arange(grid.size)[None, :],
            )[:, ::-1],
            axis=1,
        )[:, ::-1]

        options = []

        for sInd in range(TL.nStars):
            matrix = self.Completeness.get_ppop_detection_times(
                TL,
                sInd,
                mode,
            ).to_value(u.day)

            if matrix.ndim != 2 or matrix.shape[0] == 0:
                raise ValueError("Invalid planning detection-time matrix.")

            finite = matrix[np.isfinite(matrix) & (matrix > 0)]

            times, counts = np.unique(
                finite,
                return_counts=True,
            )

            # Small numerical margin for unit-conversion roundoff.
            times = times + 1e-10

            rewards = np.cumsum(counts) / matrix.shape[0]

            valid = times <= cutoff

            times = times[valid]
            rewards = rewards[valid]

            rates = rewards / (overhead + multiplier * times)

            options.append((times, rewards, rates))

        self._life_lookahead_config = {
            "depth": depth,
            "beam_width": beam_width,
            "mode": mode,
            "overhead": overhead,
            "multiplier": multiplier,
            "cutoff": cutoff,
            "grid": grid,
            "next_bad": next_bad,
            "end": mission_end,
            "options": options,
        }

    def _life_lookahead_actions(self, now, visited):
        """Return feasible target and exposure choices at a future epoch."""
        config = self._life_lookahead_config

        grid = config["grid"]
        overhead = config["overhead"]
        multiplier = config["multiplier"]

        start = now + overhead

        if start < grid[0] or start >= config["end"]:
            return []

        # Include the grid sample preceding the exposure start.
        lo = max(
            np.searchsorted(grid, start - 1e-9) - 1,
            0,
        )

        last_good = config["next_bad"][:, lo] - 1

        actions = []

        for sInd, (times, rewards, rates) in enumerate(config["options"]):
            if sInd in visited or last_good[sInd] < lo or times.size == 0:
                continue

            end = min(
                config["end"],
                grid[last_good[sInd]],
            )

            capacity = min(
                config["cutoff"],
                (end - start - 1e-9) / multiplier,
            )

            n = np.searchsorted(
                times,
                capacity,
                side="right",
            )

            if n == 0:
                continue

            # Consider the most efficient exposure and the exposure
            # with the highest feasible expected detection count.
            best_rate = int(np.argmax(rates[:n]))

            for j in sorted({best_rate, n - 1}):
                exposure = float(times[j])
                reward = float(rewards[j])
                cost = overhead + multiplier * exposure

                actions.append((sInd, exposure, cost, reward))

        actions.sort(
            key=lambda a: (
                -a[3] / a[2],
                -a[3],
                a[0],
                a[1],
            )
        )

        return actions

    def _life_future_actions(self, now, visited):
        """Find the next feasible epoch, including forced waiting."""
        actions = self._life_lookahead_actions(now, visited)

        if actions:
            return now, actions

        config = self._life_lookahead_config

        if not any(
            i not in visited and option[0].size > 0
            for i, option in enumerate(config["options"])
        ):
            return None, []

        for epoch in config["grid"]:
            if epoch <= now + 1e-9:
                continue

            if epoch >= config["end"]:
                break

            actions = self._life_lookahead_actions(
                float(epoch),
                visited,
            )

            if actions:
                return float(epoch), actions

        return None, []

    def _life_lookahead_search(self, now, visited):
        """Return the first action of a bounded lookahead search."""
        config = self._life_lookahead_config

        actions = self._life_lookahead_actions(
            now,
            visited,
        )

        if not actions:
            return None

        policy = config.get("policy", "lookahead")

        if policy == "greedy":

            def greedy_rank(action):
                sInd, exposure, cost, reward = action

                first = config["first_detection_times"][sInd]

                probability = (
                    np.searchsorted(
                        first,
                        exposure,
                        side="right",
                    )
                    / first.size
                )

                return (
                    -probability,
                    cost,
                    sInd,
                    exposure,
                )

            return min(actions, key=greedy_rank)

        if policy == "random":
            priority = config["random_priority"]

            return min(
                actions,
                key=lambda action: (
                    priority[action[0]],
                    -action[3] / action[2],
                    action[1],
                ),
            )

        # State: end time, visited targets, total reward, first action.
        beam = [(now, frozenset(visited), 0.0, None)]

        terminal = []

        def rank(state):
            end, _, reward, first = state

            return (
                -reward / (end - now),
                -reward,
                first[0],
                first[1],
            )

        for _ in range(config["depth"]):
            expanded = []

            for current, used, reward, first in beam:
                epoch, actions = self._life_future_actions(
                    current,
                    used,
                )

                if not actions:
                    if first is not None:
                        terminal.append((current, used, reward, first))

                    continue

                for action in actions[: config["beam_width"]]:
                    sInd, _, cost, gain = action

                    expanded.append(
                        (
                            epoch + cost,
                            used | {sInd},
                            reward + gain,
                            action if first is None else first,
                        )
                    )

            if not expanded:
                beam = []
                break

            expanded.sort(key=rank)

            beam = expanded[: config["beam_width"]]

        candidates = beam + terminal

        if not candidates:
            return None

        return min(candidates, key=rank)[3]

    def _next_life_lookahead_target(self, mode):
        """Execute the first scheduling decision."""
        config = self._life_lookahead_config
        TK = self.TimeKeeping

        if mode is not config["mode"]:
            raise ValueError("Lookahead observing mode changed.")

        if self.nVisitsMax <= 0:
            return {}, None, None, None

        now = float(TK.currentTimeNorm.to_value(u.day))

        visited = frozenset(np.flatnonzero(self.starVisits > 0))

        action = self._life_lookahead_search(
            now,
            visited,
        )

        if action is None:
            return {}, None, None, None

        sInd, exposure, _, _ = action

        intTime = exposure * u.day

        max_time = min(
            TK.get_ObsDetectionMaxIntTime(
                self.Observatory,
                mode,
            )
        )

        if intTime > max_time:
            raise RuntimeError("Lookahead exceeded the native time constraint.")

        start = TK.currentTimeAbs + config["overhead"] * u.day

        end = start + intTime * config["multiplier"]

        start_mjd = np.full(
            self.TargetList.nStars,
            start.tai.mjd,
        )

        end_mjd = np.full(
            self.TargetList.nStars,
            end.tai.mjd,
        )

        valid = self.keepout_filter(
            np.array([sInd]),
            start_mjd,
            end_mjd,
            self.koMaps[mode["syst"]["name"]],
        )

        if valid.size != 1:
            raise RuntimeError("Lookahead failed the native keepout check.")

        self.starVisits[sInd] += 1

        self.lastObsTimes[sInd] = TK.currentTimeNorm + config["overhead"] * u.day

        return {}, sInd, intTime, 0.0 * u.day

    def calc_targ_intTime(self, sInds, startTimes, mode):
        """Return physical reference integration times for LIFE targets.

        Args:
            sInds (numpy.ndarray):
                Candidate target-star indices, shape (n_candidates,).
            startTimes (astropy.time.Time):
                Absolute observation start times, shape (n_candidates,).
                Unused under fixed reference observing conditions.
            mode (dict):
                Detection observing mode.

        Returns:
            astropy.units.Quantity:
                Reference science integration times in days, shape
                (n_candidates,). Undefined times remain NaN.

        Notes:
            Planning uses the reference observation configuration.
            Actual observation execution uses time-dependent planetary
            geometry and zodiacal backgrounds.
        """
        TL = self.TargetList

        if mode is not TL.filter_mode:
            raise NotImplementedError(
                "LIFE reference integration times require the TargetList "
                "reference observing mode."
            )

        sInds = np.atleast_1d(np.asarray(sInds, dtype=int))

        return TL.int_tmin[sInds].to(u.day).copy()

    def next_target(self, old_sInd, mode):
        """Select an eligible target for a single LIFE detection visit.

        Args:
            old_sInd (int or None):
                Index of the previously observed target.
            mode (dict):
                Detection observing mode.

        Returns:
            tuple:
                Observation DRM dictionary, selected target index,
                science integration time in days, and slew time in days.
                If no target is eligible, the last three values are None.

        Notes:
            Formation maneuver times and fuel costs are not yet modeled.
            Visibility is checked over the allocated exposure interval
            using the existing EXOSIMS keepout map.

            Observations extending beyond the available keepout-map
            samples are conservatively rejected.
        """
        if getattr(self, "_life_lookahead_config", None) is not None:
            return self._next_life_lookahead_target(mode)

        OS = self.OpticalSystem
        TL = self.TargetList
        Obs = self.Observatory
        TK = self.TimeKeeping

        if OS.haveOcculter:
            raise NotImplementedError(
                "LIFE scheduling does not support occulter maneuvers."
            )

        DRM = {}

        overhead = Obs.settlingTime + mode["syst"]["ohTime"]
        multiplier = float(mode["timeMultiplier"])

        if not np.isfinite(multiplier) or multiplier < 1.0:
            raise ValueError("timeMultiplier must be finite and at least one.")

        if not np.isfinite(overhead.to_value(u.day)) or overhead < 0 * u.day:
            raise ValueError("Observation overhead must be finite and nonnegative.")

        exposure_start = TK.currentTimeAbs.copy() + overhead
        exposure_start_norm = TK.currentTimeNorm.copy() + overhead

        sInds = self.revisitFilter(
            self.intTimeFilterInds,
            exposure_start_norm,
        )

        if sInds.size == 0:
            return DRM, None, None, None

        max_int_time = min(TK.get_ObsDetectionMaxIntTime(Obs, mode))

        if max_int_time <= 0 * u.day:
            return DRM, None, None, None

        slewTimes = np.zeros(TL.nStars) * u.day
        intTimes = np.zeros(TL.nStars) * u.day

        startTimes = exposure_start + slewTimes

        intTimes[sInds] = self.calc_targ_intTime(
            sInds,
            startTimes[sInds],
            mode,
        )

        candidate_times = intTimes[sInds]

        valid = (
            np.isfinite(candidate_times.to_value(u.day))
            & (candidate_times > 0 * u.day)
            & (candidate_times <= max_int_time)
            & (candidate_times * multiplier <= OS.intCutoff)
        )

        sInds = sInds[valid]

        if sInds.size == 0:
            return DRM, None, None, None

        start_mjd = startTimes.tai.mjd
        end_mjd = start_mjd.copy()

        end_mjd[sInds] = (startTimes[sInds] + intTimes[sInds] * multiplier).tai.mjd

        ko_times = self.koTimes.tai.mjd
        ko_map = self.koMaps[mode["syst"]["name"]]

        if ko_times.size == 0:
            raise ValueError("LIFE scheduling requires a nonempty keepout map.")

        covered = (start_mjd[sInds] >= ko_times[0]) & (end_mjd[sInds] <= ko_times[-1])

        sInds = sInds[covered]

        if sInds.size == 0:
            return DRM, None, None, None

        sInds = self.keepout_filter(
            sInds,
            start_mjd,
            end_mjd,
            ko_map,
        )

        if sInds.size == 0:
            return DRM, None, None, None

        sInd, waitTime = self.choose_next_target(
            old_sInd,
            sInds,
            slewTimes,
            intTimes[sInds],
        )

        if sInd is None:
            return DRM, None, None, waitTime

        self.starVisits[sInd] += 1
        self.lastObsTimes[sInd] = exposure_start_norm

        return DRM, sInd, intTimes[sInd], waitTime

    def revisitFilter(self, sInds, tmpCurrentTimeNorm):
        """Restrict LIFE scheduling to previously unvisited targets.

        Args:
            sInds (numpy.ndarray):
                Candidate target-star indices, shape (n_candidates,).
            tmpCurrentTimeNorm (astropy.units.Quantity):
                Normalized mission time in days. Unused for single-visit
                scheduling.

        Returns:
            numpy.ndarray:
                Eligible unvisited target-star indices.

        Notes:
            LIFE revisit completeness is not yet implemented. Each target
            may be observed at most once, irrespective of an inherited
            nVisitsMax value greater than one.
        """
        sInds = np.atleast_1d(np.asarray(sInds, dtype=int))

        return sInds[(self.starVisits[sInds] == 0) & (self.nVisitsMax > 0)]

    def choose_next_target(self, old_sInd, sInds, slewTimes, intTimes):
        """Select the LIFE target with maximum single-visit completeness.

        Args:
            old_sInd (int or None):
                Index of the previous target. Unused by the initial
                single-visit selection policy.
            sInds (numpy.ndarray):
                Eligible target-star indices, shape (n_candidates,).
            slewTimes (astropy.units.Quantity):
                Slew times for all target stars, in days, shape (n_stars,).
            intTimes (astropy.units.Quantity):
                Candidate science integration times in days, shape
                (n_candidates,), aligned with sInds.

        Returns:
            tuple:
                Selected target-star index and its slew time, or
                (None, None) when no candidates are available.

        Notes:
            Candidates must already satisfy visibility, visit and
            observation-time constraints.

            Completeness is evaluated using the independent planning
            population under fixed reference observing conditions.

            Equal probabilities are resolved deterministically using
            the smallest target-star index.
        """
        sInds = np.atleast_1d(np.asarray(sInds, dtype=int))

        if sInds.size == 0:
            return None, None

        mode = next(
            mode for mode in self.OpticalSystem.observingModes if mode["detectionMode"]
        )

        statistics = self.Completeness.get_ppop_detection_statistics(
            intTimes,
            self.TargetList,
            sInds,
            mode,
        )

        probabilities = statistics["probability_at_least_one"]

        best_candidates = sInds[probabilities == np.max(probabilities)]

        sInd = int(np.min(best_candidates))

        return sInd, slewTimes[sInd]

    def observation_detection(self, sInd, intTime, mode):
        """Execute a photon-noise-limited LIFE detection observation.

        Args:
            sInd (int):
                Index of the observed target star.
            intTime (astropy.units.Quantity):
                Positive science integration time.
            mode (dict):
                EXOSIMS detection observing mode.

        Returns:
            tuple:
                Integer detection status per planet, local-zodi
                diagnostic in 1 / arcsec2, exozodi reference intensity
                in photon / (s m2 arcsec2), averaged system parameters,
                per-planet SNR, and false-alarm status.

        Notes:
            Uses deterministic SNR-threshold detection. The scalar
            zodiacal quantities are compatibility diagnostics only.
            Physical noise is calculated from spectral photon rates.

            False alarms and revisit scheduling are not yet modeled.
            Empty planetary systems consume observation time normally
            and return empty per-planet detection arrays.
        """
        TL = self.TargetList
        SU = self.SimulatedUniverse
        TK = self.TimeKeeping
        Obs = self.Observatory
        ZL = self.ZodiacalLight

        if (
            not isinstance(sInd, (int, np.integer))
            or isinstance(sInd, (bool, np.bool_))
            or sInd < 0
            or sInd >= TL.nStars
        ):
            raise ValueError("sInd must identify a valid target star.")

        if not isinstance(intTime, u.Quantity):
            raise TypeError("intTime must have time units.")

        duration = intTime.to_value(u.day)

        if np.ndim(duration) != 0 or not np.isfinite(duration) or duration <= 0:
            raise ValueError("intTime must be finite and positive.")

        if self.ntFlux < 1:
            raise ValueError("ntFlux must be positive.")

        threshold = float(mode["SNR"])

        if not np.isfinite(threshold) or threshold <= 0:
            raise ValueError("Detection SNR must be finite and positive.")

        local_model = mode.get(
            "LIFE_local_zodi_model",
            "mennesson",
        )

        if local_model not in ("mennesson", "darwinsim"):
            raise ValueError(
                "Time-dependent LIFE observations require "
                "Mennesson or Darwinsim local zodiacal light."
            )

        pInds = np.flatnonzero(SU.plan2star == sInd)

        dust_levels = np.asarray(SU.nEZ[pInds], dtype=float)

        if dust_levels.size and (
            not np.all(np.isfinite(dust_levels))
            or np.any(dust_levels < 0)
            or not np.all(dust_levels == dust_levels[0])
        ):
            raise ValueError("Expected one finite, nonnegative system dust level.")

        config = TL._outspec.get("life_reference_observation")

        if config is None:
            raise ValueError("LIFE observation configuration is required.")

        context = TL.life_reference_context(
            TL,
            sInd,
            None,
            None,
            mode,
            TK,
        )

        rotation_angles = u.Quantity(
            config["rotation_angles_deg"],
            u.deg,
        )

        multiplier = float(mode["timeMultiplier"])

        if not np.isfinite(multiplier) or multiplier < 1:
            raise ValueError("timeMultiplier must be finite and at least one.")

        overhead = Obs.settlingTime + mode["syst"]["ohTime"]

        if not np.isfinite(overhead.to_value(u.day)) or overhead < 0 * u.day:
            raise ValueError("Observation overhead must be finite and nonnegative.")

        exposure_start = TK.currentTimeNorm.copy() + overhead

        allocated_time = intTime.to(u.day) * multiplier + overhead

        first_midpoint = exposure_start + intTime / (2.0 * self.ntFlux)

        if first_midpoint < self.propagTimes[sInd]:
            raise ValueError("Observation would require backward orbital propagation.")

        # Preserve the conventional EXOSIMS time-allocation interface.
        success = TK.allocate_time(allocated_time, True)

        if not success:
            raise RuntimeError(
                f"Could not allocate LIFE detection time " f"({allocated_time})."
            )

        result = self.get_life_temporal_detection_metrics(
            sInd,
            intTime,
            mode,
            exposure_start=exposure_start,
            rotation_angles=rotation_angles,
            sky_positions=context["sky_positions"],
            pixel_solid_angles=context["pixel_solid_angles"],
            detector_pixels_per_output=context["detector_pixels_per_output"],
            rotation_fractions=context["rotation_fractions"],
        )

        snr = result["snr"]
        detected = (snr >= threshold).astype(int)

        system_params = result["system_params"]

        # Conventional scalar local-zodi diagnostic at the mode's
        # reference wavelength, using the actual selected dust model.
        flux_density = mode["F0"] / mode["deltaLam"]

        fz_samples = []

        for longitude, latitude in zip(
            result["local_zodi_longitudes"],
            result["local_zodi_latitudes"],
        ):
            radiance = ZL.get_local_zodi_spectral_radiance(
                mode["lam"],
                longitude,
                latitude,
                model=local_model,
            )[0]

            fz_samples.append((radiance / flux_density).to(self.fZ_unit))

        fZ = np.mean(u.Quantity(fz_samples))

        # Reference exozodi intensity at 1 AU, not the integrated
        # photon rate of the full thermal disk.
        JEZ = (dust_levels * TL.JEZ0[mode["hex"]][sInd]).to(self.JEZ_unit)

        # Preserve the inherited detection-record structure.
        self.lastDetected[sInd, :] = [
            detected == 1,
            JEZ.flatten(),
            system_params["dMag"],
            system_params["WA"].to_value(u.arcsec),
        ]

        return detected, fZ, JEZ, system_params, snr, False

    def get_life_temporal_detection_metrics(
        self,
        sInd: int,
        intTime: u.Quantity,
        mode: dict,
        *,
        exposure_start: u.Quantity,
        rotation_angles: u.Quantity,
        sky_positions: u.Quantity | None,
        pixel_solid_angles: u.Quantity | None,
        detector_pixels_per_output: float | np.ndarray,
        rotation_fractions: np.ndarray | None = None,
    ) -> dict:
        """Integrate LIFE detection sensitivity over temporal intervals.

        Args:
            sInd (int):
                Index of the observed target star.
            intTime (astropy.units.Quantity):
                Positive total science exposure duration.
            mode (dict):
                EXOSIMS observing-mode configuration.
            exposure_start (astropy.units.Quantity):
                Science exposure start relative to mission start.
                Settling and observation overheads must already be included.
            rotation_angles (astropy.units.Quantity):
                Projected array rotation angles.
            sky_positions (astropy.units.Quantity or None):
                Angular integration grid, shape (n_sky, 2).
            pixel_solid_angles (astropy.units.Quantity or None):
                Integration pixel solid angles in sr.
            detector_pixels_per_output (float or numpy.ndarray):
                Effective detector pixels per channel and output.
            rotation_fractions (numpy.ndarray or None):
                Exposure fractions assigned to array rotations.

        Returns:
            dict:
                Planet indices, combined per-planet SNR, interval SNRs,
                normalized midpoint times, and local-zodi coordinates.

        Notes:
            Updates the observed planetary system and its propagation time.
            Does not allocate mission time or update detection bookkeeping.

            Independent photon-noise-limited intervals are combined in
            quadrature using their individual matched-filter SNRs.
        """
        TL = self.TargetList
        SU = self.SimulatedUniverse
        TK = self.TimeKeeping
        ZL = self.ZodiacalLight
        Obs = self.Observatory
        OS = self.OpticalSystem

        if (
            not isinstance(sInd, (int, np.integer))
            or isinstance(sInd, (bool, np.bool_))
            or sInd < 0
            or sInd >= TL.nStars
        ):
            raise ValueError("sInd must identify a valid target star.")

        if not isinstance(intTime, u.Quantity):
            raise TypeError("intTime must have time units.")

        if not isinstance(exposure_start, u.Quantity):
            raise TypeError("exposure_start must have time units.")

        duration = intTime.to_value(u.day)
        start = exposure_start.to_value(u.day)

        if np.ndim(duration) != 0 or not np.isfinite(duration) or duration <= 0:
            raise ValueError("intTime must be finite and positive.")

        if np.ndim(start) != 0 or not np.isfinite(start) or start < 0:
            raise ValueError("exposure_start must be finite and nonnegative.")

        if self.ntFlux < 1:
            raise ValueError("ntFlux must be positive.")

        if exposure_start + intTime > TK.missionLife:
            raise ValueError("Exposure exceeds mission lifetime.")

        if mode.get("LIFE_local_zodi_model", "mennesson") == "jwst":
            raise ValueError(
                "The static JWST local-zodi model does not support "
                "time-dependent observations."
            )

        pInds = np.flatnonzero(SU.plan2star == sInd)

        wavelengths, bin_widths = OS.get_spectral_bins_from_mode(mode)

        dt = intTime.to(u.day) / self.ntFlux

        midpoint_times = exposure_start.to(u.day) + (np.arange(self.ntFlux) + 0.5) * dt

        if midpoint_times[0] < self.propagTimes[sInd]:
            raise ValueError("Exposure would require backward orbital propagation.")

        interval_snr = np.zeros((self.ntFlux, pInds.size))
        system_params = []

        longitudes = np.zeros(self.ntFlux) * u.deg
        latitudes = np.zeros(self.ntFlux) * u.deg

        for k, midpoint in enumerate(midpoint_times):
            absolute_time = TK.missionStart + midpoint

            longitude, latitude = ZL.get_life_local_zodi_coordinates(
                Obs,
                TL,
                sInd,
                absolute_time,
            )

            if pInds.size:
                SU.propag_system(
                    sInd,
                    midpoint - self.propagTimes[sInd],
                )

                self.propagTimes[sInd] = midpoint

                result = self.get_life_target_detection_metrics(
                    sInd=sInd,
                    wavelengths=wavelengths,
                    bin_widths=bin_widths,
                    sky_positions=sky_positions,
                    pixel_solid_angles=pixel_solid_angles,
                    rotation_angles=rotation_angles,
                    mode=mode,
                    local_zodi_longitude=longitude,
                    local_zodi_latitude=latitude,
                    integration_time=dt,
                    detector_pixels_per_output=detector_pixels_per_output,
                    rotation_fractions=rotation_fractions,
                )

                interval_snr[k] = result["snr"]

            system_params.append(SU.dump_system_params(sInd))

            longitudes[k] = longitude
            latitudes[k] = latitude

        averaged_params = {
            key: sum(params[key] for params in system_params) / self.ntFlux
            for key in system_params[0]
        }

        return {
            "planet_indices": pInds,
            "system_params": averaged_params,
            "snr": np.sqrt(np.sum(interval_snr**2, axis=0)),
            "interval_snr": interval_snr,
            "midpoint_times": midpoint_times,
            "local_zodi_longitudes": longitudes,
            "local_zodi_latitudes": latitudes,
        }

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

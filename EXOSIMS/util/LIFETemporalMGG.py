"""Opt-in LIFE MGG with fixed visit reservations and temporal sensitivities."""
from collections import OrderedDict
from dataclasses import dataclass
import json
from pathlib import Path
import subprocess

import numpy as np

from EXOSIMS.util.LIFETemporalDetectionCache import (
    LIFETemporalDetectionCache, file_sha256,
)


@dataclass(frozen=True)
class Reservation:
    star: int
    departure: float
    start: float
    end: float
    exposure: float


def intersect_windows(native, temporal):
    """Intersect native closed keepout windows with cache science windows."""
    result = []
    for a, b in np.asarray(native, dtype=float).reshape(-1, 2):
        for w in temporal:
            left, right = max(a, w.times[0]), min(b, w.times[-1])
            if right > left:
                result.append((left, right))
    return np.array(result, dtype=float).reshape(-1, 2)


def allocate_temporal_mgg(stars, windows, budget, *, snr, objective="E",
                          overhead=0., multiplier=1., cutoff=np.inf,
                          max_options=512, progress=None):
    """One visit per star; accepted starts never shift.

    Greedy discrete threshold increments. For each unvisited star and
    intersected window, consider the free gap of greatest science capacity
    (earliest on ties). Existing reservations can extend into their following
    gap. Optimize E or newly covered aligned universes; E fallback for P
    only when no positive P gain remains among considered candidates.
    """
    n = len(stars)
    if (not n or len(windows) != n or objective not in ("E", "P")
            or not np.isfinite(budget) or budget < 0
            or not np.isfinite(overhead) or overhead < 0
            or not np.isfinite(multiplier) or multiplier < 1
            or np.isnan(cutoff) or cutoff <= 0 or not np.isfinite(snr) or snr <= 0
            or not isinstance(max_options, int) or max_options < 1):
        raise ValueError("Invalid temporal MGG configuration.")
    ids = stars[0].universe_ids
    if (len(ids) == 0 or any(not np.array_equal(s.universe_ids, ids) for s in stars)
            or len({s.ppop_star_id for s in stars}) != n):
        raise ValueError("Unaligned planning universes or duplicate stellar IDs.")
    intervals = [intersect_windows(w, s.windows) for w, s in zip(windows, stars)]
    allocation = np.zeros(n)
    covered = np.zeros(len(ids), dtype=bool)
    reservations = {}
    option_cache = OrderedDict()
    increments = 0

    def options(i, start):
        key = (i, start)
        if key not in option_cache:
            star = stars[i]
            # Positive margin prevents a threshold hit being lost to rounding
            # in the independently integrated SNR.
            t = star.detection_times(start, snr, cutoff)
            t = np.where(np.isfinite(t), t + 1e-10, np.inf)
            first = star.first_detection_times(t)
            times, counts = np.unique(t[np.isfinite(t)], return_counts=True)
            option_cache[key] = times, np.cumsum(counts), first, t
            if len(option_cache) > max_options:
                option_cache.popitem(last=False)
        else:
            option_cache.move_to_end(key)
        return option_cache[key]

    def placements(i, visits):
        if i in reservations:
            v = reservations[i]
            pos = next(j for j, other in enumerate(visits) if other.star == i)
            right = visits[pos + 1].departure if pos + 1 < len(visits) else budget
            for a, b in intervals[i]:
                if a <= v.start <= b:
                    yield v.start, min(cutoff, (min(right, b, budget) - v.start) / multiplier)
            return
        left = np.array([0.] + [v.end for v in visits])
        right = np.array([v.departure for v in visits] + [budget])
        for a, b in intervals[i]:
            starts = np.maximum(left + overhead, a)
            caps = (np.minimum(right, min(b, budget)) - starts) / multiplier
            j = int(np.argmax(caps))
            if caps[j] > 0:
                yield float(starts[j]), min(cutoff, float(caps[j]))

    while True:
        visits = sorted(reservations.values(), key=lambda v: v.departure)
        best_key = best = None
        for i in sorted(range(n), key=lambda j: stars[j].ppop_star_id):
            old = allocation[i]
            for start, cap in placements(i, visits):
                # Guard the native charged endpoint against float roundoff.
                cap = max(0., cap - 1e-10)
                if cap <= old:
                    continue
                times, cumulative, first, _ = options(i, start)
                lo = np.searchsorted(times, old, side="right")
                hi = np.searchsorted(times, cap, side="right")
                if hi <= lo:
                    continue
                ts = times[lo:hi]
                cost = multiplier * (ts - old) + (overhead if old == 0 else 0.)
                egain = cumulative[lo:hi] - (cumulative[lo - 1] if lo else 0)
                if objective == "P":
                    pgain = np.searchsorted(np.sort(first[~covered]), ts, side="right")
                    priority = (pgain > 0).astype(int)
                    gain = np.where(priority > 0, pgain, egain)
                else:
                    priority = np.ones_like(egain)
                    gain = egain
                rates = gain / cost
                j = np.lexsort((ts, cost, -gain, -rates, -priority))[0]
                key = (int(priority[j]), float(rates[j]), int(gain[j]), -float(cost[j]))
                if best_key is None or key > best_key:
                    best_key = key
                    best = i, start, float(ts[j])
        if best is None:
            break
        i, start, exposure = best
        v = Reservation(i, start - overhead, start,
                        start + multiplier * exposure, exposure)
        allocation[i] = exposure
        reservations[i] = v
        _, _, first, _ = options(i, start)
        covered |= first <= exposure
        increments += 1
        if progress is not None and increments % 25 == 0:
            progress(increments, len(reservations), float(np.mean(covered)))

    visits = tuple(sorted(reservations.values(), key=lambda v: v.departure))
    counts = np.zeros((n, len(ids)), dtype=np.int64)
    now = 0.
    for v in visits:
        if (v.departure < now - 1e-10 or v.end > budget + 1e-10
                or not any(a <= v.start and v.end <= b + 1e-10
                           for a, b in intervals[v.star])):
            raise RuntimeError("Invalid temporal MGG schedule.")
        counts[v.star] = stars[v.star].counts(v.start, v.exposure, snr)
        _, _, _, thresholds = options(v.star, v.start)
        expected = np.bincount(stars[v.star].owner_ids[thresholds <= v.exposure],
                               minlength=len(ids))
        if not np.array_equal(expected, counts[v.star]):
            raise RuntimeError("Threshold inversion/forward count disagreement.")
        now = v.end
    actual_covered = np.any(counts > 0, axis=0)
    if not np.array_equal(actual_covered, covered):
        raise RuntimeError("Threshold inversion/forward coverage disagreement.")
    diagnostics = {
        "increments": increments,
        "planned_E": float(counts.sum() / len(ids)),
        "planned_P": float(np.mean(actual_covered)),
        "heuristic": "fixed_reservations_largest_gap_per_window",
    }
    return allocation, visits, counts, diagnostics


_RUNTIME_KEYS = {"verbose", "logfile", "loglevel", "nopar", "checkInputs",
                 "seed", "ppop_universe_id"}


def _validate_specs(original, current):
    """Require archived input specs, apart from explicit run-only keys.

    Mission duration is intentionally NOT whitelisted in this first gate.
    """
    def relevant(specs):
        return {k: v for k, v in specs.items() if k not in _RUNTIME_KEYS}
    if relevant(original) != relevant(current):
        a, b = relevant(original), relevant(current)
        changed = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
        raise ValueError("Temporal cache mission specs differ: " + ", ".join(changed))


def configure_temporal_mgg(mission, directory, *, expected_config_hash,
                           objective="E", progress=None):
    """Bind a verified temporal cache to a fresh MissionSim, then schedule.

    Use the archived input_specs.json to construct MissionSim. The first
    implementation deliberately rejects different science configurations.
    """
    cache = LIFETemporalDetectionCache(directory,
                                      expected_config_hash=expected_config_hash,
                                      max_loaded_stars=207)
    original = json.loads((cache.directory / "input_specs.json").read_text())
    _validate_specs(original, mission.specs0)
    import astropy
    import scipy
    import sys
    versions = cache.provenance["versions"]
    if (sys.version.split()[0] != versions["python"].split()[0]
            or np.__version__ != versions["numpy"]
            or astropy.__version__ != versions["astropy"]
            or scipy.__version__ != versions["scipy"]):
        raise ValueError("Temporal cache dependency versions differ.")
    # Check physics sources against the recorded build revision. Only the
    # two deliberately edited scheduling/dispatch modules are exempt.
    root = Path(__file__).resolve().parents[2]
    baseline = cache.provenance["exosims_commit"]
    changed = subprocess.check_output(
        ["git", "-C", str(root), "diff", "--name-only", baseline, "--", "EXOSIMS"],
        text=True).splitlines()
    allowed = {"EXOSIMS/util/LIFEScheduling.py",
               "EXOSIMS/SurveySimulation/LIFESurveySimulation.py",
               "EXOSIMS/util/LIFETemporalDetectionCache.py",
               "EXOSIMS/util/LIFETemporalMGG.py"}
    if set(changed) - allowed:
        raise ValueError("Temporal cache physics source differs: " +
                         ", ".join(sorted(set(changed) - allowed)))
    ss = mission.SurveySimulation
    tl = ss.TargetList
    pop = ss.Completeness.PlanetPopulation
    catalog = getattr(tl, "StarCatalog", None)
    catalog_hash = getattr(catalog, "_outspec", {}).get("catalog_sha256")
    if catalog_hash is None:
        catalog_hash = file_sha256(original["catalogpath"])
    if (pop.ppop_sha256 != cache.population_sha256
            or pop.ppop_total_universes != cache.n_universes
            or catalog_hash != cache.catalog_sha256
            or tl.filter_mode.get("LIFE_local_zodi_model") != cache.provenance["local_zodi_model"]):
        raise ValueError("Live population, catalog or zodiacal model differs from cache.")
    stars = tuple(cache.load(pop.get_ppop_star_id(name), name=str(name))
                  for name in tl.Name)
    if len(stars) != cache.n_stars or {s.ppop_star_id for s in stars} != set(cache.star_ids):
        raise ValueError("Live target list differs from the validated full cache.")
    # The public wrapper owns the binding; do not set private config by hand.
    return ss.configure_life_chronological_policy(
        policy="mgg", objective=objective,
        _temporal_mgg=(stars, cache.config_hash, progress))

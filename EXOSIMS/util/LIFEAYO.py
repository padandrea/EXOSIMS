"""LIFE-specific AYO-style allocation using native expected-yield PCHIP curves."""

import numpy as np


def allocate_ayo(curves, options, budget, overhead, multiplier):
    """Sacrifice inefficient targets and redistribute time by marginal yield.

    ``curves`` are native expected-count PCHIP interpolants, with time in
    seconds. ``options`` are exact threshold times (days), cumulative counts
    per universe, and efficiencies from the same planning population.
    All resource arguments are in days except the dimensionless multiplier.
    The result is science integration time in days for every target.

    This is a LIFE adaptation of AYO, not an exact reproduction of a published
    implementation. It uses one interpolation-bin-sized redistribution step,
    charges overhead for active targets, and retains the best exact allocation
    visited. No keepout or chronological decisions are made here.
    """
    n = len(curves)
    if n != len(options) or not np.isfinite(budget) or budget < 0:
        raise ValueError("Invalid AYO inputs.")
    if not np.isfinite(overhead) or overhead < 0:
        raise ValueError("Invalid AYO overhead.")
    if not np.isfinite(multiplier) or multiplier < 1:
        raise ValueError("Invalid AYO multiplier.")
    if not n or budget <= overhead:
        return np.zeros(n)

    edges = np.asarray(curves[0].x, dtype=float)
    if edges.size < 2 or edges[0] != 0 or not np.all(np.diff(edges) > 0):
        raise ValueError("Invalid AYO interpolation grid.")
    if not all(np.array_equal(c.x, edges) for c in curves):
        raise ValueError("AYO curves must use the same interpolation grid.")
    upper = edges[-1] / 86400.0
    step = (edges[1] - edges[0]) / 86400.0
    if upper <= 0 or not np.isclose(np.diff(edges), edges[1] - edges[0]).all():
        raise ValueError("AYO requires a uniform interpolation grid.")
    coefficients = np.stack([c.c for c in curves], axis=-1)
    ids = np.arange(n)

    def smooth(t, derivative=False):
        seconds = np.clip(t * 86400.0, edges[0], edges[-1])
        j = np.clip(
            np.searchsorted(edges, seconds, side="right") - 1, 0, edges.size - 2
        )
        dx = seconds - edges[j]
        a, b, c, d = coefficients[:, j, ids]
        if derivative:
            return ((3 * a * dx + 2 * b) * dx + c) * 86400.0
        return ((a * dx + b) * dx + c) * dx + d

    def exact(t):
        total = 0.0
        for exposure, (times, rewards, _) in zip(t, options):
            j = np.searchsorted(times, exposure, side="right")
            if j:
                total += rewards[j - 1]
        return float(total)

    def cost(t):
        return float(multiplier * np.sum(t) + overhead * np.count_nonzero(t))

    def sacrifice(t):
        active = np.flatnonzero(t > 0)
        efficiency = smooth(t)[active] / (overhead + multiplier * t[active])
        victim = active[np.argmin(efficiency)]
        t[victim] = 0.0

    def redistribute(t):
        # Once sacrificed, a target cannot re-enter this AYO allocation.
        active = t > 0
        for _ in range(int(np.ceil(budget / (multiplier * step))) + n + 2):
            remaining = (budget - cost(t)) / multiplier
            if remaining <= 1e-10:
                break
            increments = np.minimum(
                np.minimum(step, remaining), np.maximum(upper - t, 0)
            )
            feasible = active & (increments > 1e-10)
            if not np.any(feasible):
                break
            gradient = np.maximum(smooth(t, derivative=True), 0)
            gradient[~feasible] = -np.inf
            i = int(np.argmax(gradient))
            if gradient[i] <= 0:
                break
            t[i] += increments[i]
        return t

    # Seed at peak expected yield per charged time on the common grid.
    positive = edges[1:] / 86400.0
    grid_yield = np.stack([c(edges[1:]) for c in curves])
    grid_rates = grid_yield / (overhead + multiplier * positive)
    j = np.argmax(grid_rates, axis=1)
    t = positive[j].copy()
    t[grid_rates[ids, j] <= 0] = 0.0

    while cost(t) > budget:
        sacrifice(t)
    best = t.copy()
    best_yield = exact(best)
    t = redistribute(t)
    score = exact(t)
    if score > best_yield:
        best, best_yield = t.copy(), score
    smooth_yield = float(smooth(t).sum())

    while np.count_nonzero(t) > 1:
        candidate = t.copy()
        sacrifice(candidate)
        candidate = redistribute(candidate)
        score = exact(candidate)
        if score > best_yield:
            best, best_yield = candidate.copy(), score
        new_smooth = float(smooth(candidate).sum())
        if new_smooth <= smooth_yield + 1e-10:
            break
        t, smooth_yield = candidate, new_smooth

    if cost(best) > budget + 1e-9 or np.any(best > upper + 1e-9):
        raise RuntimeError("AYO returned an infeasible allocation.")
    return best

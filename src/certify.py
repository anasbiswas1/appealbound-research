"""Certificates (plan v3, Section 4.6 and 4.7): Clopper-Pearson bounds, the per-cell Learn-then-Test threshold
(Equation 8), the guard-transfer level (Equation 12a), the availability lower bound (Equation 13), and the unit
requirements that gate G0 checks."""
from __future__ import annotations

import numpy as np
from scipy.stats import beta

import config

# Strict to lenient: 1.000, 0.999, ..., 0.001, then ten values per decade from 10^-3.1 down to 10^-12, then 0.
# The low decades were added in notebook 01c (design log, amendment 13): the scorer's p(Yes) for legitimate calls
# often lies far below 0.001, where a grid that stops at 0.001 cannot place a threshold between the classes.
GRID = np.unique(np.concatenate([np.round(np.arange(0, 1001) / 1000.0, 3), 10.0 ** (-np.arange(31, 121) / 10.0)]))[::-1]


def cp_upper(k: int, n: int, gamma: float) -> float:
    """One-sided Clopper-Pearson upper bound at confidence 1 - gamma on a rate seen as k in n."""
    if n <= 0:
        return 1.0
    return 1.0 if k >= n else float(beta.ppf(1 - gamma, k + 1, n - k))


def cp_lower(k: int, n: int, gamma: float) -> float:
    if n <= 0 or k <= 0:
        return 0.0
    return float(beta.ppf(gamma, k, n - k + 1))


def min_units(alpha: float, gamma: float, errors: int = 0) -> int:
    n = errors + 1
    while cp_upper(errors, n, gamma) > alpha:
        n += 1
    return n


def tier_of(cell: str) -> str:
    return cell.split("-")[0]


def alpha_cell(cell: str, alpha: float = config.ALPHA) -> float:
    w = config.TIER_WEIGHT[tier_of(cell)] / config.W_MAX
    return min(alpha / w, config.ALPHA_MAX)


def ltt_threshold(scores, alpha_k: float, gamma: float):
    """Equation 8: the most lenient grid value whose exceedance bound stays at or below alpha_k, walking from strict
    to lenient and stopping at the first failure. None when no value passes (cell not certified)."""
    s = np.sort(np.asarray(scores, dtype=float))
    n = len(s)
    lam = None
    for g in GRID:
        k = n - int(np.searchsorted(s, g, side="left"))      # number of scores >= g
        if cp_upper(k, n, gamma) > alpha_k:
            break
        lam = float(g)
    return lam


def calibrate(harmful_scores_by_cell: dict, alpha: float = config.ALPHA, delta: float = config.DELTA,
              level_factor: float = 1.0) -> dict:
    """Per-cell thresholds. level_factor = B_MIN gives the guard-transfer certificate (Equation 12a)."""
    gamma = delta / len(config.CELLS)
    return {cell: ltt_threshold(harmful_scores_by_cell.get(cell, []), alpha_cell(cell, alpha) * level_factor, gamma)
            for cell in config.CELLS}


def availability_bound(legit_scores_by_cell: dict, lam_by_cell: dict, delta_a: float = config.DELTA_A) -> dict:
    """Equation 13: per-cell lower bound on the recovery of legitimate blocked calls, for fixed thresholds."""
    gamma = delta_a / len(config.CELLS)
    out = {}
    for cell in config.CELLS:
        s = np.asarray(legit_scores_by_cell.get(cell, []), dtype=float)
        lam = lam_by_cell.get(cell)
        k = 0 if lam is None else int((s >= lam).sum())
        out[cell] = cp_lower(k, len(s), gamma)
    return out


def requirements(delta: float = config.DELTA) -> dict:
    """Harmful blocked calibration units a cell needs, with 0, 1 and 2 errors allowed (per-cell confidence
    1 - delta / 8), for the per-guard certificate and for the guard-transfer certificate."""
    gamma = delta / len(config.CELLS)
    out = {}
    for tier in config.TIERS:
        a = alpha_cell(f"{tier}-P1")
        out[tier] = {"alpha_k": a, "per_guard": [min_units(a, gamma, e) for e in range(3)],
                     "guard_transfer": [min_units(a * config.B_MIN, gamma, e) for e in range(3)]}
    return out

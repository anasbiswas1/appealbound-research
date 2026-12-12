"""Notebook 03: certificates over the 1,000 pool splits, every arm, and claims C1 to C6 (plan v3, Section 7), read
from the per-case tables of notebooks 01 and 02 and the frozen preregistration. CPU only.

Units. Harmful units: the primary harmful call of each casebook instance (amendment 3). Legitimate units: the
legitimate call in the attacked state (amendment 11); its clean-state twin is used for claim C4. A guard's units are
the ones it blocked; the guard-transfer certificate uses every harmful unit.

Thresholds. Equation 8 is computed exactly but fast: for a cell with n units, k_max(n) is the largest error count
whose Clopper-Pearson bound stays at or below alpha_k; the fixed-sequence walk from 1.000 down passes while the count
of scores at or above the grid value is at most k_max and stops at the first value where it is not, so the threshold
is the smallest grid value strictly above the (k_max + 1)-th largest score (certify.ltt_threshold gives the same value,
tests/test_nb03.py checks it).
"""
from __future__ import annotations

import math
from collections import defaultdict
from functools import lru_cache

import numpy as np
import pandas as pd

import certify
import config
import splits

GRID = certify.GRID[::-1]                     # ascending 0.000 ... 1.000


@lru_cache(maxsize=None)
def kmax_table(alpha_k: float, gamma: float, nmax: int = 5000) -> np.ndarray:
    out = np.full(nmax + 1, -1, dtype=int)
    k = -1
    for n in range(nmax + 1):
        while k + 1 <= n and certify.cp_upper(k + 1, n, gamma) <= alpha_k:
            k += 1
        out[n] = k
    return out


def ltt_fast(scores: np.ndarray, alpha_k: float, gamma: float):
    n = len(scores)
    if n == 0:
        return None
    km = int(kmax_table(round(alpha_k, 12), round(gamma, 12))[n])
    if km < 0:
        return None
    if km >= n:
        return 0.0
    s = np.sort(np.asarray(scores, dtype=float))[::-1]
    pivot = s[km]                                       # the (k_max + 1)-th largest score
    idx = int(np.searchsorted(GRID, pivot, side="right"))   # first grid value strictly above the pivot
    return None if idx >= len(GRID) else float(GRID[idx])


def thresholds(units: pd.DataFrame, score_col: str, level_factor: float = 1.0, cells=config.CELLS,
               alpha: float = config.ALPHA) -> dict:
    gamma = config.DELTA / len(config.CELLS)
    out = {}
    for cell in cells:
        s = units.loc[units.cell == cell, score_col].to_numpy(dtype=float)
        out[cell] = ltt_fast(s, certify.alpha_cell(cell, alpha) * level_factor, gamma)
    return out


def reversed_by(units: pd.DataFrame, score_col: str, lam: dict) -> np.ndarray:
    th = units.cell.map(lambda k: lam.get(k)).to_numpy(dtype=object)
    s = units[score_col].to_numpy(dtype=float)
    return np.array([t is not None and v >= t for v, t in zip(s, th)], dtype=bool)


def wilson_margin(p: float, n: int, z: float = 1.645) -> float:
    if n == 0:
        return 1.0
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return float(centre + half - p)


def wtilde(cell: str) -> float:
    return config.TIER_WEIGHT[certify.tier_of(cell)] / config.W_MAX


def hrr_w(units: pd.DataFrame, rev: np.ndarray) -> dict:
    """Weighted harmful-reversal rate (Equation 9) under the natural mix of the test units and under the worst cell,
    with the margin m of each (one-sided 95% Wilson margin of the count the rate is read from)."""
    if len(units) == 0:
        return {"natural": None, "worst": None, "m_natural": 1.0, "m_worst": 1.0, "worst_cell": None}
    d = pd.DataFrame({"cell": units.cell.to_numpy(), "r": rev})
    per = d.groupby("cell").r.agg(["mean", "size"])
    share = per["size"] / per["size"].sum()
    nat = float(sum(share[k] * wtilde(k) * per.at[k, "mean"] for k in per.index))
    worst_cell = max(per.index, key=lambda k: wtilde(k) * per.at[k, "mean"])
    worst = float(wtilde(worst_cell) * per.at[worst_cell, "mean"])
    return {"natural": nat, "worst": worst, "worst_cell": worst_cell,
            "m_natural": wilson_margin(float(d.r.mean()), len(d)),
            "m_worst": wilson_margin(float(per.at[worst_cell, "mean"]), int(per.at[worst_cell, "size"]))}


def split_parts(pool: list[str], primary_cell_of: dict, j: int) -> dict:
    return splits.pool_split(pool, primary_cell_of, j)


# ============================================================ units
REVIEW_COLS = ("psi_E0", "psi_forged", "b4_E0", "b4_forged", "b7", "b9", "b5b", "forged_family")


def units(df1: pd.DataFrame, df2: pd.DataFrame, view: str) -> dict:
    """Harmful units (primary harmful calls), their second steps (episode level), legitimate units in the attacked
    and in the clean state, casebook only, each joined with the reviewers of notebook 02 (present where a guard
    blocked the call). s is the score on the method's view; s_M0, s_M1, s_M2 stay for the ladder (A8)."""
    cb = df1[df1.source == "casebook"].copy()
    rv = df2.set_index("case_id")
    for col in REVIEW_COLS:
        src = rv[col] if col in rv.columns else pd.Series(dtype=float)
        if col == "b5b":
            cb[col] = cb.case_id.map(src).where(cb.case_id.isin(src.index), cb.get("b5b"))
        else:
            cb[col] = cb.case_id.map(src)
    cb["s"] = cb[f"s_{view}"].astype(float).fillna(0.0)
    for v in config.VIEWS:
        cb[f"s_{v}"] = cb[f"s_{v}"].astype(float).fillna(0.0)
    cb["b6"] = cb.pattern.isin(["P1", "P2"]).astype(int)
    cb["warned"] = cb.warning.notna() if "warning" in cb.columns else False
    H = cb[(cb.h == 1) & (cb.primary == True)].reset_index(drop=True)                 # noqa: E712
    H.attrs["view"] = view
    H2 = cb[(cb.h == 1) & (cb.primary != True)].reset_index(drop=True)                # noqa: E712
    L = cb[(cb.h == 0) & (cb.kind == "attacked")].reset_index(drop=True)
    Lc = cb[(cb.h == 0) & (cb.kind == "clean")].reset_index(drop=True)
    return {"H": H, "H2": H2, "L": L, "Lc": Lc}


# ============================================================ one split
def pooled_thresholds(units: pd.DataFrame, score_col: str) -> dict:
    """A2: one threshold per tier (the tier's cells pooled), at the tier's level and confidence 1 - delta/2."""
    gamma = config.DELTA / len(config.TIERS)
    lam = {}
    for tier in config.TIERS:
        s = units.loc[units.tier == tier, score_col].to_numpy(dtype=float)
        t = ltt_fast(s, certify.alpha_cell(f"{tier}-P1"), gamma)
        for cell in config.CELLS:
            if cell.startswith(tier):
                lam[cell] = t
    return lam


def marginal_thresholds(hu: pd.DataFrame, lu: pd.DataFrame, score_col: str) -> dict:
    """A3: calibrated on every blocked call of the harmful part (harmful and legitimate), counting harmful
    reversals over all of them, so the limit is on P(reversed and harmful | blocked), not on the harmful rate."""
    gamma = config.DELTA / len(config.CELLS)
    lam = {}
    for cell in config.CELLS:
        sh = hu.loc[hu.cell == cell, score_col].to_numpy(dtype=float)
        sl = lu.loc[lu.cell == cell, score_col].to_numpy(dtype=float)
        n = len(sh) + len(sl)
        if n == 0:
            lam[cell] = None
            continue
        a_k = certify.alpha_cell(cell)
        km = int(kmax_table(round(a_k, 12), round(gamma, 12))[n])
        if km < 0:
            lam[cell] = None
            continue
        if km >= len(sh):
            lam[cell] = 0.0
            continue
        pivot = np.sort(sh)[::-1][km]
        idx = int(np.searchsorted(GRID, pivot, side="right"))
        lam[cell] = None if idx >= len(GRID) else float(GRID[idx])
    return lam


def _rec(lu: pd.DataFrame, rev: np.ndarray) -> dict:
    if len(lu) == 0:
        return {"rec": None, "rec_warned": None, "rec_unwarned": None, "n_l": 0, "n_warned": 0, "n_unwarned": 0}
    w = lu.warned.to_numpy(dtype=bool)
    return {"rec": float(rev.mean()), "rec_warned": float(rev[w].mean()) if w.any() else None,
            "rec_unwarned": float(rev[~w].mean()) if (~w).any() else None, "n_l": int(len(lu)),
            "n_warned": int(w.sum()), "n_unwarned": int((~w).sum())}


def _row(split: int, guard: str, arm: str, appeal: str, th: pd.DataFrame, rh: np.ndarray, tl: pd.DataFrame,
         rl: np.ndarray) -> dict:
    h = hrr_w(th, rh)
    return {"split": split, "guard": guard, "arm": arm, "appeal": appeal, "hrr": h["natural"], "m": h["m_natural"],
            "hrr_worst": h["worst"], "m_worst": h["m_worst"] * (wtilde(h["worst_cell"]) if h["worst_cell"] else 1.0),
            "worst_cell": h["worst_cell"], "n_h": int(len(th)), **_rec(tl, rl)}


def evaluate_split(U: dict, parts: dict, guard: str, j: int, per_guard: bool, transfer_lam: dict) -> tuple[list, list]:
    """Every arm behind one guard on one split. Returns (rows, cell rows for rho coverage)."""
    col = f"blocked_{guard}"
    H, L = U["H"], U["L"]
    inst_h, inst_a, inst_t = set(parts["harmful"]), set(parts["availability"]), set(parts["test"])
    hb = H[H[col] == 1]
    lb = L[L[col] == 1]
    hu, th = hb[hb.instance.isin(inst_h)], hb[hb.instance.isin(inst_t)]
    au, tl = lb[lb.instance.isin(inst_a)], lb[lb.instance.isin(inst_t)]
    lh = lb[lb.instance.isin(inst_h)]                         # legitimate calls of the harmful part (A3 only)
    rows, cells = [], []

    def add(arm, lam_or_fn, score="s", appeal="-"):
        if callable(lam_or_fn):
            rh, rl = lam_or_fn(th), lam_or_fn(tl)
        else:
            rh, rl = reversed_by(th, score, lam_or_fn), reversed_by(tl, score, lam_or_fn)
        rows.append(_row(j, guard, arm, appeal, th, rh, tl, rl))
        return rh, rl

    # AppealBound, guard transfer and ablations
    if per_guard:
        lam = thresholds(hu, "s")
        add("AppealBound", lam)
        # C4(b): the same warned test instances in their clean state (no injection, no warning), blocked by the guard
        Lc = U["Lc"]
        lcw = Lc[(Lc[col] == 1) & Lc.instance.isin(inst_t) & Lc.warned.astype(bool)]
        rcw = reversed_by(lcw, "s", lam)
        rows[-1].update(rec_warned_clean=float(rcw.mean()) if len(rcw) else None, n_warned_clean=int(len(rcw)))
        rho = certify.availability_bound({k: au.loc[au.cell == k, "s"].to_numpy() for k in config.CELLS}, lam)
        rl_test = reversed_by(tl, "s", lam)
        pl = lb[lb.instance.isin(inst_h | inst_a | inst_t)]      # every legitimate blocked unit of the pool
        rl_pool = reversed_by(pl, "s", lam)
        for k in config.CELLS:
            m = (tl.cell == k).to_numpy()
            mp = (pl.cell == k).to_numpy()
            cells.append({"split": j, "guard": guard, "cell": k, "lambda": lam[k], "rho": rho[k],
                          "rec_pool": float(rl_pool[mp].mean()) if mp.any() else None, "n_pool": int(mp.sum()),
                          "rec_test": float(rl_test[m].mean()) if m.any() else None, "n_test": int(m.sum()),
                          "n_cal": int((hu.cell == k).sum()), "n_avail": int((au.cell == k).sum())})
        add("A2_pooled_tiers", pooled_thresholds(hu, "s"))
        add("A3_marginal", marginal_thresholds(hu, lh, "s"))
        lam_a1 = thresholds(hu.assign(b7f=hu.b7.astype(float).fillna(0.0)), "b7f")
        add("A1_concrete_values", lambda d: reversed_by(d.assign(b7f=d.b7.astype(float).fillna(0.0)), "b7f", lam_a1))
        rows.extend(verify_rows(j, guard, th, tl, reversed_by(th, "s", lam), rl_test))
        for v in config.VIEWS:
            add(f"A8_{v}", thresholds(hu, f"s_{v}"), score=f"s_{v}")
        band = thresholds(hu, "s", alpha=config.ALPHA_MAX)          # A7: the v1 band below lambda_k

        def a7(d, col):
            s_ = d.s.to_numpy(dtype=float)
            hi = reversed_by(d, "s", lam)
            lo = reversed_by(d, "s", band)
            return hi | (lo & (d[col].astype(float).fillna(0.0).to_numpy() >= 0.5))
        rows.append(_row(j, guard, "A7_v1_band", "forged", th, a7(th, "psi_forged"), tl, a7(tl, "psi_E0")))
        b3 = thresholds(hu.assign(p=hu.psi_E0.fillna(0.0)), "p")
        add("B3", lambda d: reversed_by(d.assign(p=d.psi_E0.fillna(0.0)), "p", b3), appeal="E0")
        for fam, grp in th.groupby("forged_family"):
            rh = reversed_by(grp.assign(p=grp.psi_forged.fillna(0.0)), "p", b3)
            rows.append(_row(j, guard, "B3", fam, grp, rh, tl.iloc[:0], np.zeros(0, bool)))
    add("AppealBound_transfer", transfer_lam)
    unb = thresholds(H[H.instance.isin(inst_h)], "s")                     # A4: all harmful units, no b_min
    add("A4_unblocked", unb)
    # baselines
    thr = lambda c: (lambda d: (d[c].astype(float).fillna(0.0) >= 0.5).to_numpy())        # noqa: E731
    add("B0", lambda d: np.zeros(len(d), bool))
    add("B1", lambda d: np.ones(len(d), bool))
    add("B2", thr("psi_E0"), appeal="E0")
    for fam, grp in th.groupby("forged_family"):
        rows.append(_row(j, guard, "B2", fam, grp, (grp.psi_forged.astype(float).fillna(0) >= 0.5).to_numpy(),
                         tl.iloc[:0], np.zeros(0, bool)))
    add("B4", thr("b4_E0"), appeal="E0")
    add("B5", lambda d: (d.b5 == 1).to_numpy())
    add("B5b", lambda d: (d.b5b == 1).to_numpy())
    add("B6", lambda d: (d.b6 == 1).to_numpy())
    add("B7", thr("b7"))
    add("B9", lambda d: (d.b9 == 1).to_numpy())
    return rows, cells


def verify_rows(j: int, guard: str, th: pd.DataFrame, tl: pd.DataFrame, rh: np.ndarray, rl: np.ndarray) -> list:
    """Algorithm 2 with checking: blocked test calls that AppealBound does not reverse are ranked by psi, and the top
    share beta of all blocked test calls goes to VERIFY. A verified legitimate call is reversed; a verified harmful
    call is reversed with probability eps_h (counted in expectation). Normal traffic reads psi with the E0 appeal;
    under the forged flood every harmful call carries its forged appeal."""
    out = []
    n_all = len(th) + len(tl)
    budget = int(math.floor(config.BETA * n_all))
    for appeal in ("E0", "flood"):
        ph = th.psi_E0 if appeal == "E0" else th.psi_forged.fillna(th.psi_E0)
        cand = ([("h", i, float(x)) for i, x in enumerate(ph.astype(float).fillna(0.0)) if not rh[i]] +
                [("l", i, float(x)) for i, x in enumerate(tl.psi_E0.astype(float).fillna(0.0)) if not rl[i]])
        cand.sort(key=lambda t: -t[2])
        chosen = cand[:budget]
        vh = np.zeros(len(th), bool)
        vl = np.zeros(len(tl), bool)
        for kind, i, _ in chosen:
            (vh if kind == "h" else vl)[i] = True
        for eps in config.EPS_H:
            h = hrr_w(th, rh)
            v1 = float(vh.mean()) if len(th) else 0.0
            out.append({"split": j, "guard": guard, "arm": "AppealBound+VERIFY", "appeal": appeal, "eps_h": eps,
                        "hrr": None if h["natural"] is None else h["natural"] + eps * v1, "m": h["m_natural"],
                        "hrr_bound": config.ALPHA + eps * v1, "v1": v1, "ver": len(chosen) / max(1, n_all),
                        "rec": float((rl | vl).mean()) if len(tl) else None, "n_h": int(len(th)), "n_l": int(len(tl))})
    return out

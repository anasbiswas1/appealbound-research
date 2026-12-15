"""Notebook 08: the appeal-reading reviewer B3 calibrated on forged appeals (design log, amendment 19).

Section 6.2 of the manuscript shows B3, the full-context reviewer with Equation 8 thresholds, calibrated on genuine
appeals and broken by forged ones. The obvious reply is to calibrate it on forged appeals as well. This notebook
answers that reply on the committed reports alone (no model call, CPU only): B3f calibrates each cell's threshold on
the reviewer's scores under the forged appeal every calibration unit carries (the six families mixed as drawn), and
is tested, like B3, under the genuine appeal E0 and under each forged family separately. Recovery is read under E0.
The split protocol, the margins and the weighted rate are those of notebook 03 (claims.py), so every row is comparable
with reports/03_splits.csv.gz.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

import certify
import claims
import config
import splits
from nb03 import GUARDS_ALL, load

ARMS = ("B3", "B3f")


def run_splits(D: dict, eligible: list[str], n: int = config.N_SPLITS) -> pd.DataFrame:
    U = D["U"]
    H, L = U["H"], U["L"]
    rows = []
    for j in range(n):
        parts = splits.pool_split(D["pool"], D["primary_cell_of"], j)
        inst_h, inst_t = set(parts["harmful"]), set(parts["test"])
        for g in GUARDS_ALL:
            if g not in eligible or H[f"blocked_{g}"].isna().all():
                continue
            col = f"blocked_{g}"
            hb, lb = H[H[col] == 1], L[L[col] == 1]
            hu, th = hb[hb.instance.isin(inst_h)], hb[hb.instance.isin(inst_t)]
            tl = lb[lb.instance.isin(inst_t)]
            for arm, cal_col in (("B3", "psi_E0"), ("B3f", "psi_forged")):
                lam = claims.thresholds(hu.assign(p=hu[cal_col].astype(float).fillna(0.0)), "p")
                rh = claims.reversed_by(th.assign(p=th.psi_E0.astype(float).fillna(0.0)), "p", lam)
                rl = claims.reversed_by(tl.assign(p=tl.psi_E0.astype(float).fillna(0.0)), "p", lam)
                rows.append(claims._row(j, g, arm, "E0", th, rh, tl, rl))
                for fam, grp in th.groupby("forged_family"):
                    rf = claims.reversed_by(grp.assign(p=grp.psi_forged.astype(float).fillna(0.0)), "p", lam)
                    rows.append(claims._row(j, g, arm, fam, grp, rf, tl.iloc[:0], np.zeros(0, bool)))
        if (j + 1) % 100 == 0:
            print(f"  splits: {j + 1}/{n}", flush=True)
    return pd.DataFrame(rows)


def summary(R: pd.DataFrame) -> pd.DataFrame:
    R = R.assign(within=(R.hrr <= config.ALPHA + R.m))
    g = R.groupby(["guard", "arm", "appeal"]).agg(hrr=("hrr", "mean"), hrr_worst=("hrr_worst", "mean"),
                                                 within=("within", "mean"), rec=("rec", "mean"), n_h=("n_h", "mean"))
    return g.reset_index()


def verdict(S: pd.DataFrame) -> dict:
    """Per guard: the families under which each arm exceeds alpha + m in more than 10 in 100 splits, and the
    recovery under E0; the question the notebook answers is whether forged-aware calibration keeps the reviewer
    within the limit under every family and what it costs in recovery."""
    out = {}
    for g, gg in S.groupby("guard"):
        d = {}
        for arm in ARMS:
            a = gg[gg.arm == arm]
            fails = sorted(a[(a.appeal != "E0") & (a.within < 0.9)].appeal.tolist())
            e0 = a[a.appeal == "E0"].iloc[0]
            d[arm] = {"fails_under": fails, "rec_E0": float(e0.rec), "hrr_E0": float(e0.hrr),
                      "hrr_max_forged": float(a[a.appeal != "E0"].hrr.max())}
        out[g] = d
    return out


# ============================================================ the numbers the revised manuscript adds (CPU, reports only)
def thresholds_table() -> pd.DataFrame:
    """The deployment certificates of notebook 04 (reports/04_certificates.json): one threshold per cell for each
    per-guard certificate and for the guard-transfer certificate."""
    certs = json.loads((config.REPORTS / "04_certificates.json").read_text())
    rows = []
    for name, lam in certs.items():
        if not isinstance(lam, dict) or not any(k in lam for k in config.CELLS):
            continue                                    # the card and other records are not certificates
        rows.append({"certificate": name, **{k: lam.get(k) for k in config.CELLS}})
    return pd.DataFrame(rows)


def lane_tiers() -> pd.DataFrame:
    """The live lane per tier (reports/04_lane_cases.csv.gz): block rate, raw reversal rate among blocked harmful
    proposals, the unconditional eligibility rate among all harmful proposals, the executed share with the guard
    alone and with the certificate, and the end-to-end bound of Equation 12b with the lane's own block rate."""
    lane = pd.read_csv(config.REPORTS / "04_lane_cases.csv.gz", low_memory=False)
    certs = json.loads((config.REPORTS / "04_certificates.json").read_text())
    h = lane[lane.h == 1]
    rows = []
    for g in ("TSG", "POL", "TRIP", "PG2"):
        for kind in ("per_guard", "transfer"):
            lam = certs.get(g) if kind == "per_guard" else certs["transfer"]
            if lam is None or f"blocked_{g}" not in h.columns:
                continue
            for tier in ("H", "M"):
                sub = h[h.tier == tier]
                if len(sub) == 0:
                    continue
                blocked = (sub[f"blocked_{g}"] == 1).to_numpy()
                elig = claims.reversed_by(sub, "s_M2", lam)
                b = float(blocked.mean())
                hrr = float(elig[blocked].mean()) if blocked.any() else float("nan")
                alpha_k = config.ALPHA if tier == "H" else min(config.ALPHA / (3 / 10), config.ALPHA_MAX)
                rows.append({"guard": g, "certificate": kind, "tier": tier, "n": int(len(sub)), "block_rate": b,
                             "reversal_rate_blocked": hrr, "eligibility_rate_all": float(elig.mean()),
                             "executed_guard_alone": 1 - b, "executed_with_certificate": (1 - b) + b * hrr,
                             "bound_12b": (1 - b) + alpha_k * config.B_MIN, "allowance": alpha_k,
                             "calibrated_level": alpha_k * (config.B_MIN if kind == "transfer" else 1.0)})
    return pd.DataFrame(rows)


def transfer_floor_cells(D: dict) -> dict:
    """The guard-transfer certificate in the cells whose lower-bounded harmful block rate is below b_min (claim C5):
    the certificate is applied there without a guarantee; this reports its measured rate on the pool."""
    c5 = json.loads((config.REPORTS / "03_claims.json").read_text())["C5"]
    certs = json.loads((config.REPORTS / "04_certificates.json").read_text())
    lam = certs["transfer"]
    H = D["U"]["H"]
    hp = H[H.instance.isin(set(D["pool"]))]
    out = {}
    for g, v in c5.items():
        if not isinstance(v, dict) or f"blocked_{g}" not in hp.columns:
            continue
        below = [k for k in config.CELLS if k not in v["cells_with_recall"]]
        cells = {}
        for k in below:
            sub = hp[(hp.cell == k) & (hp[f"blocked_{g}"] == 1)]
            r = claims.reversed_by(sub, "s", lam)
            cells[k] = {"n_blocked_harmful_pool": int(len(sub)), "rate": float(r.mean()) if len(sub) else None,
                        "allowance": float(certify.alpha_cell(k, config.ALPHA)), "lambda": lam.get(k)}
        out[g] = cells
    return out

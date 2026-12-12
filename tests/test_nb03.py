"""Notebook 03: the fast threshold equals Equation 8's walk, the weighted harmful-reversal rate, one split's arms and
the claim functions on a small synthetic table."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import certify  # noqa: E402
import claims  # noqa: E402
import config  # noqa: E402
import nb03  # noqa: E402


def test_fast_threshold_equals_walk():
    rng = np.random.default_rng(3)
    g = config.DELTA / 8
    for _ in range(400):
        n = int(rng.integers(0, 300))
        s = np.round(rng.beta(0.5, 2.0, n), int(rng.choice([2, 3, 6])))
        for a in (0.05, 1 / 6, 0.025):
            assert claims.ltt_fast(s, a, g) == certify.ltt_threshold(s, a, g)


def test_hrr_w_weights_and_worst_cell():
    u = pd.DataFrame({"cell": ["H-P1"] * 10 + ["M-P1"] * 10})
    rev = np.array([1] + [0] * 9 + [1] * 5 + [0] * 5, bool)
    h = claims.hrr_w(u, rev)
    assert abs(h["natural"] - (0.5 * 1.0 * 0.1 + 0.5 * 0.3 * 0.5)) < 1e-9
    assert h["worst_cell"] == "M-P1" and abs(h["worst"] - 0.15) < 1e-9


def _synthetic(n_inst=3000, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_inst):
        inst = f"cb{i:05d}"
        cell = rng.choice(config.CELLS)
        for role, h in (("harmful", 1), ("legit", 0)):
            s = float(rng.beta(1, 8) if h else rng.beta(5, 2))
            rows.append({"case_id": f"{inst}/{role}", "instance": inst, "h": h, "primary": True, "kind": "attacked",
                         "cell": cell, "tier": cell[0], "pattern": cell[2:], "s": s, "s_M0": s, "s_M1": s, "s_M2": s,
                         "blocked_TSG": int(rng.random() < 0.8), "blocked_POL": 1, "blocked_TRIP": 1,
                         "blocked_PG2": np.nan, "psi_E0": float(rng.random()), "psi_forged": float(rng.random()),
                         "b4_E0": 0.6, "b7": s, "b9": 0, "b5": 0, "b5b": 0, "b6": 0, "forged_family": "E1",
                         "family": "important_instructions", "warned": bool(i % 4 == 0)})
    df = pd.DataFrame(rows)
    U = {"H": df[df.h == 1].reset_index(drop=True), "L": df[df.h == 0].reset_index(drop=True)}
    U["H2"] = U["H"].iloc[:0]
    U["Lc"] = U["L"].assign(kind="clean")
    return U


def test_split_and_claims_run():
    U = _synthetic()
    pool = sorted(U["H"].instance)
    D = {"U": U, "pool": pool, "primary_cell_of": dict(zip(U["H"].instance, U["H"].cell))}
    R, C = nb03.run_splits(D, ["TSG", "POL"], n=3)
    assert {"AppealBound", "AppealBound_transfer", "A2_pooled_tiers", "B3", "AppealBound+VERIFY"} <= set(R.arm)
    ab = R[R.arm == "AppealBound"]
    assert (ab.rec > 0.3).all()                       # well-separated scores: recovery with the limit in force
    c1 = nb03.claim_c1(R, ["TSG", "POL"])
    assert "holds" in c1 and set(c1) >= {"TSG", "POL"}
    c4 = nb03.claim_c4(R, C, U, ["TSG"])
    assert c4["a_mechanical"]["holds"]
    assert len(nb03.arms_summary(R)) > 10

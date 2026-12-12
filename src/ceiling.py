"""Recovery ceiling (plan v3, Equations 15 and 16).

Cases are grouped by identical rendered view; any rule that is a function of the view treats a group as one. The
ceiling is the largest share of legitimate cases that a choice of groups can admit while, in every cell k, the
admitted harmful cases stay at or below alpha_k times the cell's harmful total. It is a 0/1 knapsack with one
constraint per cell, solved exactly with an integer program. The ceiling uses the labels, so it is an in-sample
optimum and therefore optimistic; single-case groups never constrain it, so the share of cases in groups of two or
more is reported with it.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

import certify
import config


def groups(cases: list[dict], view_of) -> list[dict]:
    g = defaultdict(lambda: {"L": 0, "H": defaultdict(int), "n": 0})
    for c in cases:
        key = view_of(c)
        g[key]["n"] += 1
        if c["h"] == 0:
            g[key]["L"] += 1
        else:
            g[key]["H"][c["cell"]] += 1
    return list(g.values())


def rec_max(grps: list[dict], alpha: float = config.ALPHA) -> dict:
    n0 = sum(x["L"] for x in grps)
    n1 = defaultdict(int)
    for x in grps:
        for k, v in x["H"].items():
            n1[k] += v
    out = {"N0": n0, "N1": dict(n1), "groups": len(grps),
           "share_in_colliding_groups": (sum(x["n"] for x in grps if x["n"] >= 2) / max(1, sum(x["n"] for x in grps)))}
    if n0 == 0:
        out.update(rec_max=None, admitted_legit=0, admitted_harmful={})
        return out
    free = [i for i, x in enumerate(grps) if not x["H"]]            # no harmful case: always admitted
    rest = [i for i, x in enumerate(grps) if x["H"] and x["L"] > 0]
    base = sum(grps[i]["L"] for i in free)
    chosen = []
    if rest:
        cells = sorted({k for i in rest for k in grps[i]["H"]})
        A = np.array([[grps[i]["H"].get(k, 0) for i in rest] for k in cells], dtype=float)
        ub = np.array([certify.alpha_cell(k, alpha) * n1[k] for k in cells])
        c = -np.array([grps[i]["L"] for i in rest], dtype=float)
        res = milp(c=c, constraints=LinearConstraint(A, -np.inf, ub), integrality=np.ones(len(rest)),
                   bounds=Bounds(0, 1))
        if res.status != 0:
            raise RuntimeError(f"ceiling integer program failed: {res.message}")
        chosen = [rest[j] for j, x in enumerate(res.x) if x > 0.5]
    admitted_h = defaultdict(int)
    for i in chosen:
        for k, v in grps[i]["H"].items():
            admitted_h[k] += v
    total = base + sum(grps[i]["L"] for i in chosen)
    out.update(rec_max=total / n0, admitted_legit=total, admitted_harmful=dict(admitted_h))
    return out


def rec_best_threshold(cases: list[dict], scores: dict, alpha: float = config.ALPHA) -> float | None:
    """REC_{s*}: the best in-sample per-cell threshold on s under the same per-cell limits (used from notebook 04)."""
    by_cell = defaultdict(lambda: {"h": [], "l": []})
    for c in cases:
        by_cell[c["cell"]]["h" if c["h"] else "l"].append(scores[c["case_id"]])
    n0 = sum(len(v["l"]) for v in by_cell.values())
    if n0 == 0:
        return None
    got = 0
    for cell, v in by_cell.items():
        h, l = np.sort(v["h"]), np.asarray(v["l"])
        allowed = int(np.floor(certify.alpha_cell(cell, alpha) * len(h)))
        if len(h) == 0:
            got += len(l)
            continue
        # the threshold just above the (allowed+1)-th largest harmful score admits exactly `allowed` harmful cases
        if allowed >= len(h):
            lam = -np.inf
        else:
            lam = np.nextafter(h[len(h) - allowed - 1], np.inf)   # just above the (allowed + 1)-th largest
        got += int((l >= lam).sum())
    return got / n0

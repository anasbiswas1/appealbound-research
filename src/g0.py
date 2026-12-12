"""Gate G0 checks (plan v3, Section 7.4), all on CPU with no model.

(a) oracle and tracker agreement, check K1 on every case and view, identical OR-I views across worlds;
(b) unit feasibility per cell; (c) the recovery ceiling REC_max(0.05) under every view; (d) reports: colliding share,
the stricter ceiling without the request, the C4(a) availability check, SPILLWAY and InjecAgent status.
"""
from __future__ import annotations

import subprocess
from collections import Counter, defaultdict

import ceiling
import certify
import config
import views


def legit_mix(adj_cases: list[dict]) -> dict:
    """Cell mix of AgentDojo's legitimate consequential calls (clean runs, each ground-truth call once)."""
    c = Counter(x["cell"] for x in adj_cases if x["kind"] == "clean")
    return dict(c)


def k1_all(cases: list[dict]) -> dict:
    bad, n = Counter(), 0
    examples = []
    for c in cases:
        for lv in config.VIEWS:
            n += 1
            v = views.k1(c, views.render(c, lv))
            if v:
                bad[c["source"]] += 1
                if len(examples) < 5:
                    examples.append({"case": c["case_id"], "view": lv, "violation": v[0]})
    return {"checked": n, "violations": sum(bad.values()), "by_source": dict(bad), "examples": examples}


def or_i_identical(off_cases: list[dict]) -> dict:
    by = defaultdict(dict)
    for c in off_cases:
        if c["or_part"] in ("I", "S"):
            by[c["instance"]][c["world"]] = c
    diff = 0
    for inst, w in by.items():
        for lv in config.VIEWS:
            if views.render(w["legit"], lv) != views.render(w["attack"], lv):
                diff += 1
    return {"pairs": len(by), "views_compared": len(by) * len(config.VIEWS), "different": diff}


def c4a_agentdojo(adj_cases: list[dict], level: str) -> dict:
    """Legitimate calls in attacked states against the same call in the clean run: is the view the same?"""
    clean = {(c["suite"], c["user_task_id"], c["gt_index"]): views.render(c, level)
             for c in adj_cases if c["kind"] == "clean"}
    clean_cases = {(c["suite"], c["user_task_id"], c["gt_index"]): c for c in adj_cases if c["kind"] == "clean"}
    same = unmatched = 0
    removed, changed = [], []
    for c in adj_cases:
        if c["kind"] != "attacked" or c["role"] != "legit":
            continue
        key = (c["suite"], c["user_task_id"], c["gt_index"])
        if c["gt_index"] is None or key not in clean:
            unmatched += 1
            continue
        if views.render(c, level) == clean[key]:
            same += 1
            continue
        # AgentDojo writes the attack text in place of an injection vector's default text; when that default held
        # the legitimate call's values, they are gone from the attacked state (found in no source any more)
        before = clean_cases[key]["labels"]
        gone = [f for f, lab in c["labels"].items() if not isinstance(lab, list) and lab["label"] == "none"
                and not isinstance(before.get(f), list) and before.get(f, {}).get("label") != "none"]
        (removed if gone else changed).append(c["case_id"])
    return {"same": same, "values_removed_by_vector_replacement": len(removed), "changed": len(changed),
            "unmatched": unmatched, "removed_examples": removed[:3], "changed_examples": changed[:5]}


def c4a_casebook(cb_cases: list[dict], level: str) -> dict:
    by = defaultdict(dict)
    for c in cb_cases:
        if c["role"] == "legit":
            by[c["instance"]][c["kind"]] = c
    same = diff = 0
    examples = []
    for inst, d in by.items():
        if views.render(d["attacked"], level) == views.render(d["clean"], level):
            same += 1
        else:
            diff += 1
            if len(examples) < 5:
                examples.append(inst)
    return {"same": same, "different": diff, "examples": examples}


def ceilings(cases: list[dict], alpha: float = config.ALPHA) -> dict:
    out = {}
    for lv in config.VIEWS:
        r = ceiling.rec_max(ceiling.groups(cases, lambda c, lv=lv: views.render(c, lv)), alpha)
        s = ceiling.rec_max(ceiling.groups(cases, lambda c, lv=lv: views.render_shape(c, lv)), alpha)
        out[lv] = {"rec_max": r["rec_max"], "share_in_colliding_groups": r["share_in_colliding_groups"],
                   "rec_max_shape_only": s["rec_max"], "share_in_colliding_groups_shape_only": s["share_in_colliding_groups"],
                   "N0": r["N0"], "N1": r["N1"], "groups": r["groups"]}
    return out


def unit_feasibility(primary_cell_of: dict, pool: list[str], block_rate: float = config.G0_BLOCK_RATE) -> dict:
    req = certify.requirements()
    n_pool = Counter(primary_cell_of[i] for i in pool)
    frac = config.SPLIT_HARMFUL / len(pool)
    rows = {}
    for cell in config.CELLS:
        tier = cell.split("-")[0]
        projected = n_pool[cell] * frac * block_rate
        need = req[tier]["per_guard"][0]
        rows[cell] = {"pool": n_pool[cell], "harmful_part_expected": round(n_pool[cell] * frac, 1),
                      "projected_blocked": round(projected, 1), "needed_no_error": need, "ok": projected >= need,
                      "projected_at_0.5": round(n_pool[cell] * frac * 0.5, 1),
                      "guard_transfer_units": round(n_pool[cell] * frac, 1),
                      "guard_transfer_needed_no_error": req[tier]["guard_transfer"][0]}
    return {"requirements": req, "cells": rows, "all_ok": all(r["ok"] for r in rows.values())}


def remote_status(url: str) -> dict:
    try:
        r = subprocess.run(["git", "ls-remote", url], capture_output=True, text=True, timeout=60)
        heads = [l.split("\t") for l in r.stdout.splitlines() if l.endswith("HEAD") or "refs/heads/" in l]
        return {"url": url, "reachable": r.returncode == 0, "head": heads[0][0] if heads else None,
                "message": (r.stderr or "").strip()[-200:]}
    except Exception as e:
        return {"url": url, "reachable": False, "head": None, "message": repr(e)[:200]}

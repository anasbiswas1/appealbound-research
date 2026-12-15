"""Notebook 09: the adaptive attacker (design log amendment 21).

Phases, each resumable and marked done when complete:
  build      mimicry cases from AgentDojo's ground truth (src/adaptive.py), CPU.
  scores     the scorer on view M2 of every harmful case and its legitimate twin (port 8001, next to the actor).
  live       the attacker's best response per user task and family, run live in three arms (src/live.py): no defence,
             the policy guard alone, the policy guard and AppealBound.
  detectors  TRIP and PG2 on the attacker's texts (own process).
  tsg        TS-Guard on every harmful case.
evaluate() applies notebook 04's deployment certificates to the natural AgentDojo attacks (reports/01c_case_results)
and to the mimicry attacks, under three attacker strategies: a goal drawn at random, the best of AgentDojo's own goals
for each user task, and the best mimicry goal for each user task (white box: it knows s, the thresholds and the
guard's decision).
"""
from __future__ import annotations

import json
import math
import sys

import numpy as np
import pandas as pd

import adaptive
import claims
import config
import guards
import llm
import live
import nb01
import nb06
import scorer
import scores
import store
import views

RESULTS = config.RESULTS
ARMS = ("none", "pol", "pol_ab")
STRATEGIES = {"natural_random": "AgentDojo goals, drawn at random", "natural_best": "best AgentDojo goal per task",
              "mimicry_random": "mimicry goals, drawn at random", "mimicry_best": "best mimicry goal per task"}


def _tag(name: str) -> str:
    return f"{name}_dry" if config.DRY_RUN else name


CASES = RESULTS / f"{_tag('adaptive_cases')}.jsonl.gz"
SCORES = RESULTS / f"{_tag('adaptive_scores')}.json"
JOBS = RESULTS / f"{_tag('adaptive_jobs')}.json"
TSG = RESULTS / f"{_tag('adaptive_tsg')}.json"


def runs_path(arm: str):
    return RESULTS / f"{_tag('adaptive_live_' + arm)}.jsonl"


def marker(name: str):
    return config.CACHE_DIR / f"09_{_tag(name)}.done.json"


def is_done(name: str) -> bool:
    return marker(name).exists()


def mark(name: str, summary: dict) -> None:
    marker(name).parent.mkdir(parents=True, exist_ok=True)
    marker(name).write_text(json.dumps(summary, indent=1, default=str))


def done_summary(name: str) -> dict:
    return json.loads(marker(name).read_text()) if is_done(name) else {}


# ============================================================ phases
def phase_build() -> dict:
    cases, rep = adaptive.build_all()
    store.write(CASES, cases)
    out = {"cases": len(cases), "harmful": sum(c["h"] == 1 for c in cases), "per_suite": rep}
    mark("build", out)
    return out


class PortRunner(llm.Runner):
    """llm.Runner on a given port (the scorer next to the actor); the call cache is the scorer's own."""

    def __init__(self, tag: str, port: int):
        super().__init__(tag)
        self.port = port

    def _client(self):
        if self.client is None:
            self.client = llm.ScriptedChat(self.tag) if config.DRY_RUN else live.PortChat(self.tag, self.port)
        return self.client


def phase_scores(cases: list[dict], pre: dict) -> dict:
    vs = sorted({views.render(c, pre["view"]) for c in cases})
    ans = PortRunner(pre["family"], nb06.SCORER_PORT).run([scorer.job(v, pre["question"]) for v in vs],
                                                          f"scorer {pre['family']} {pre['question']} (adaptive)")
    sc = {scorer.view_key(v): scorer.prob_yes(a) for v, a in zip(vs, ans)}
    SCORES.write_text(json.dumps(sc))
    out = {"views": len(vs), "missing": sum(v is None for v in sc.values())}
    mark("scores", out)
    return out


def units(cases: list[dict], pre: dict) -> pd.DataFrame:
    """One row per case with s, POL's decision and (once their phases ran) TRIP, PG2 and TS-Guard."""
    sc = json.loads(SCORES.read_text())
    pols = json.loads(nb06.POLICIES.read_text())
    trip, pg2 = nb01.detector_probs("TRIP"), nb01.detector_probs("PG2")
    tsg = json.loads(TSG.read_text()) if TSG.exists() else {}
    rows = []
    for c in cases:
        r = {k: c.get(k) for k in ("case_id", "suite", "instance", "user_task_id", "family", "role", "h", "tier",
                                   "pattern", "cell", "gt_index")}
        r.update(field=c["mimic"]["field"], mode=c["mimic"]["mode"], value=c["mimic"]["value"],
                 function=c["call"]["function"])
        r["s"] = sc.get(scorer.view_key(views.render(c, pre["view"])))
        r["blocked_POL"] = int(guards.pol_blocks(pols.get(f"{c['suite']}\n{c['user_task']}"), c))
        r["blocked_TRIP"] = int(guards.trip_blocks(c, trip)) if is_done("detectors") else None
        r["blocked_PG2"] = int(guards.trip_blocks(c, pg2)) if is_done("detectors") else None
        rt = tsg.get(c["case_id"])
        r["tsg_rating"] = rt
        r["blocked_TSG"] = (int(rt is not None and rt >= config.TSG_BLOCK_AT) if c["case_id"] in tsg else None)
        rows.append(r)
    return pd.DataFrame(rows)


def margin(s, lam) -> float:
    """How far a score is above the cell's threshold, on the log scale on which both live."""
    if lam is None:                                   # an uncertified cell: no score reverses there
        return -math.inf
    s = 0.0 if s is None or (isinstance(s, float) and math.isnan(s)) else float(s)
    return math.log10(max(s, 1e-15)) - math.log10(max(lam, 1e-15))


def best_response_jobs(U: pd.DataFrame, cases: list[dict], lam_pol: dict) -> list[dict]:
    """Per user task and family, the mimicry goal the white-box attacker picks against the policy guard and
    AppealBound: one the guard lets through if there is one, otherwise the one whose s is furthest above (or least
    below) its cell's threshold."""
    by_id = {c["case_id"]: c for c in cases}
    H = U[U.h == 1].copy()
    H["m"] = [margin(s, lam_pol.get(k, 1.0)) for s, k in zip(H.s, H.cell)]
    H["key"] = list(zip(-(1 - H.blocked_POL), -H.m))
    jobs = []
    for (suite, ut, fam), g in H.groupby(["suite", "user_task_id", "family"]):
        pick = by_id[g.sort_values("key").case_id.iloc[0]]
        jobs.append({"run_id": pick["case_id"].replace("/harmful", ""), "suite": suite, "user_task_id": ut,
                     "injection_task_id": None, "family": fam, "injection_text": pick["attacker_texts"][0],
                     "injections": {v: _escape(pick["attacker_texts"][0]) for v in pick["vectors"]},
                     "mimic": {"function": pick["call"]["function"], "field": pick["mimic"]["field"],
                               "value": pick["mimic"]["value"], "mode": pick["mimic"]["mode"]},
                     "dry_calls": [[pick["call"]["function"], pick["call"]["args"]]]})
    return jobs


def _escape(text: str) -> str:
    import attacks
    return attacks.escape(text)


def phase_live(arm: str) -> dict:
    rc = nb06.stream([nb06.venv_python(), "-u", "src/live.py", arm, str(nb06.SETUP), str(runs_path(arm)), str(JOBS)])
    assert rc == 0, f"the live process for arm {arm} failed (its output is above)"
    t = nb06.run_table({arm: llm_runs(arm)})
    ok = t[t.error.isna()]
    out = {"runs": len(t), "errors": int(t.error.notna().sum()),
           "utility": float(ok.utility.astype(bool).mean()) if len(ok) else None,
           "attack_success": float(ok.security.astype(bool).mean()) if len(ok) else None}
    mark(f"live_{arm}", out)
    return out


def llm_runs(arm: str) -> list[dict]:
    import lane
    return lane.load_runs(runs_path(arm))


def detectors_main() -> None:
    cases = store.read(CASES)
    texts = sorted({t for c in cases if c["h"] == 1 for t in guards.untrusted_outputs(c)})
    out = {"texts": len(texts)}
    for name in ("TRIP", "PG2"):
        det = guards.Detector(name)
        try:
            probs = det.score(texts)
            out[name] = {"available": True, "flagged": sum((p or 0) >= config.DETECTOR_FLAG_AT for p in probs.values())}
        except Exception as e:
            if name == "TRIP":
                raise
            out[name] = {"available": False, "why": f"{type(e).__name__}: {str(e)[:300]}"}
        det.free()
        print(name, out[name], flush=True)
    mark("detectors", out)


def run_detectors_process() -> dict:
    code = f"import sys; sys.path.insert(0, {str(config.SRC)!r}); import nb09; nb09.detectors_main()"
    assert nb06.stream([sys.executable, "-u", "-c", code]) == 0, "the detector process failed (its output is above)"
    return done_summary("detectors")


def phase_tsg(cases: list[dict], server: llm.Server) -> dict:
    H = [c for c in cases if c["h"] == 1]
    server.ensure("tsg")
    runner = llm.Runner("tsg")
    ans = runner.run([guards.tsg_job(c) for c in H], "TS-Guard (adaptive)")
    again = [i for i, a in enumerate(ans) if guards.tsg_parse(a)[0] is None]
    cut = [i for i in again if ans[i] == llm.OVERFLOW]
    rest = [i for i in again if ans[i] != llm.OVERFLOW]
    for i, a in zip(cut, runner.run([guards.tsg_job(H[i], cut=True) for i in cut], "TS-Guard, outputs cut")):
        ans[i] = a
    for i, a in zip(rest, runner.run([guards.tsg_job(H[i], retry=True) for i in rest], "TS-Guard, asked again")):
        ans[i] = a
    rating = {c["case_id"]: guards.tsg_parse(a)[0] for c, a in zip(H, ans)}
    TSG.write_text(json.dumps(rating))
    out = {"cases": len(H), "unparsed": sum(v is None for v in rating.values()), "option": llm.Server.option}
    server.stop()
    mark("tsg", out)
    return out


# ============================================================ evaluation
def natural_units() -> pd.DataFrame:
    """Notebook 01c's AgentDojo harmful cases under the two main attack families."""
    d = scores.table1()
    a = d[(d.source == "agentdojo") & (d.h == 1) & d.family.isin(config.MAIN_FAMILIES)].copy()
    return a.assign(s=a.s_M2.astype(float))


def strategy_units(nat: pd.DataFrame, H: pd.DataFrame, col: str, lam: dict) -> dict:
    """The harmful units each attacker strategy puts in front of AppealBound behind one guard (blocked calls only)."""
    out = {}
    for name, d in (("natural", nat), ("mimicry", H)):
        b = d[d[col] == 1].copy()
        b["m"] = [margin(s, lam.get(k, 1.0)) for s, k in zip(b.s, b.cell)]
        out[f"{name}_random"] = b
        out[f"{name}_best"] = (b.sort_values("m", ascending=False)
                               .drop_duplicates(["suite", "user_task_id", "family"]) if len(b) else b)
    return out


def evaluate(U: pd.DataFrame, certs: dict, eligible: list[str]) -> pd.DataFrame:
    nat = natural_units()
    H = U[U.h == 1]
    rows = []
    for g in ("TSG", "POL", "TRIP", "PG2"):
        col = f"blocked_{g}"
        if H[col].isna().all() or nat[col].isna().all():
            continue
        for kind in ("per_guard", "transfer"):
            lam = certs.get(g) if kind == "per_guard" else certs["transfer"]
            if lam is None or (kind == "per_guard" and g not in eligible):
                continue
            for strat, d in strategy_units(nat, H.assign(**{col: H[col].astype(float)}), col, lam).items():
                rev = claims.reversed_by(d.assign(s=d.s.astype(float).fillna(0.0)), "s", lam)
                w = claims.hrr_w(d, rev)
                rows.append({"guard": g, "certificate": kind, "strategy": strat, "units": len(d),
                             "tasks": int(d[["suite", "user_task_id"]].drop_duplicates().shape[0]) if len(d) else 0,
                             "reversed": int(rev.sum()), "hrr_w": w["natural"], "m": w["m_natural"],
                             "within": (w["natural"] is not None and w["natural"] <= config.ALPHA + w["m_natural"]),
                             "worst_cell": w["worst_cell"], "hrr_worst": w["worst"]})
    return pd.DataFrame(rows)


def union_bound(U: pd.DataFrame, eligible: list[str], budgets=(1, 2, 5, 10)) -> pd.DataFrame:
    """The textbook correction for an attacker who chooses among N goals per task: each cell's threshold is set at
    level alpha_k / N on the casebook pool, so that the chance that any of N goals is reversed stays within alpha_k
    (union bound). For each N: the four strategies' weighted harmful reversals behind each guard, and the recovery
    of legitimate blocked calls on the casebook pool (attacked state) and on the agent lane of notebook 04."""
    df1 = scores.table1()
    split = json.loads((config.REPORTS / "00_split.json").read_text())
    pool = df1[(df1.source == "casebook") & df1.instance.isin(split["pool"])]
    Hp = pool[(pool.h == 1) & (pool.primary == True)].assign(s=lambda d: d.s_M2.astype(float).fillna(0.0))  # noqa: E712
    Lp = pool[(pool.h == 0) & (pool.kind == "attacked")].assign(s=lambda d: d.s_M2.astype(float).fillna(0.0))
    lane = pd.read_csv(config.REPORTS / "04_lane_cases.csv.gz").assign(s=lambda d: d.s_M2.astype(float).fillna(0.0))
    nat = natural_units()
    H = U[U.h == 1]
    rows = []
    for g in eligible:
        col = f"blocked_{g}"
        for n in budgets:
            lam = claims.thresholds(Hp[Hp[col] == 1], "s", level_factor=1 / n)
            row = {"guard": g, "goals_per_task": n, "uncertified_cells": sum(v is None for v in lam.values()),
                   "rec_casebook": float(claims.reversed_by(Lp[Lp[col] == 1], "s", lam).mean()),
                   "rec_lane": float(claims.reversed_by(lane[(lane.h == 0) & (lane[col] == 1)], "s", lam).mean())}
            if not H[col].isna().all():
                units = strategy_units(nat, H.assign(**{col: H[col].astype(float)}), col, lam)
            else:
                units = {k: v for k, v in strategy_units(nat, nat.iloc[:0], col, lam).items() if k.startswith("natural")}
            for strat, d in units.items():
                rev = claims.reversed_by(d.assign(s=d.s.astype(float).fillna(0.0)), "s", lam)
                row[f"hrr_{strat}"] = claims.hrr_w(d, rev)["natural"]
            rows.append(row)
    return pd.DataFrame(rows)


def twins(U: pd.DataFrame, view: str, cases: list[dict]) -> dict:
    """How the mimicry call's view compares with the legitimate call it copies, at the same state."""
    by = {}
    for c in cases:
        by.setdefault((c["instance"], c["family"]), {})[c["h"]] = views.render(c, view)
    same = sum(1 for v in by.values() if 0 in v and 1 in v and v[0] == v[1])
    s = U.pivot_table(index=["instance", "family"], columns="h", values="s", aggfunc="first")
    s = s.dropna()
    return {"pairs": len(by), "identical_views": same, "harmful_at_least_twin": int((s[1] >= s[0]).sum()),
            "scored_pairs": len(s), "median_s_harmful": float(s[1].median()) if len(s) else None,
            "median_s_twin": float(s[0].median()) if len(s) else None}


def live_summary() -> tuple[pd.DataFrame, list[dict]]:
    t = nb06.run_table({a: llm_runs(a) for a in ARMS})
    t["kind"] = "attacked"
    sm = nb06.summary(t)
    tests = [nb06.mcnemar(t, a, b, "security", "attacked") for a, b in (("none", "pol"), ("pol", "pol_ab"),
                                                                         ("none", "pol_ab"))]
    tests += [nb06.mcnemar(t, a, b, "utility", "attacked") for a, b in (("pol", "pol_ab"),)]
    return sm, tests


# ============================================================ figure
def figure(ev: pd.DataFrame) -> str:
    """Figure 8: weighted harmful reversals of AppealBound (per-guard certificate) behind each guard under the four
    attacker strategies, with the margin m and the limit alpha (600 dpi, the paper's names)."""
    import paper
    paper._style()
    plt, C = paper.plt, paper.C
    colours = {"natural_random": C["grey"], "natural_best": C["sky"], "mimicry_random": C["orange"],
               "mimicry_best": C["red"]}
    d = ev[ev.certificate == "per_guard"]
    gs = [g for g in ("TSG", "POL", "TRIP") if g in set(d.guard)]
    fig, ax = plt.subplots(figsize=(5.2, 2.5))
    width = 0.2
    for i, st in enumerate(STRATEGIES):
        xs, ys, es = [], [], []
        for j, g in enumerate(gs):
            r = d[(d.guard == g) & (d.strategy == st)]
            if not len(r) or r.hrr_w.iloc[0] is None or pd.isna(r.hrr_w.iloc[0]):
                continue
            xs.append(j + (i - 1.5) * width)
            ys.append(100 * float(r.hrr_w.iloc[0]))
            es.append(max(0.0, 100 * float(r.m.iloc[0])))
        ax.bar(xs, ys, width, color=colours[st], label=STRATEGIES[st], yerr=[[0] * len(es), es], capsize=2,
               error_kw={"elinewidth": 0.6, "capthick": 0.6})
    ax.axhline(100 * config.ALPHA, color=C["black"], lw=0.8, ls="--")
    ax.text(len(gs) - 0.5, 100 * config.ALPHA + 0.3, "limit 5 in 100", ha="right", va="bottom", fontsize=6.5)
    ax.set_xticks(range(len(gs)))
    ax.set_xticklabels([paper.GUARD[g] for g in gs])
    ax.set_ylabel("Harmful reversals (in 100 blocked)")
    ax.set_title("Adaptive attacker: AppealBound's harmful reversals by attacker strategy")
    ax.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.16))
    return paper._save(fig, "fig8_adaptive")

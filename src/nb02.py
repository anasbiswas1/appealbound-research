"""Notebook 02: appeals, the router psi and the context-reading baselines on every blocked call (plan v3, Section 8).

Blocked calls: every case that at least one guard (TSG, POL, TRIP, PG2) blocked in notebook 01, in casebook,
offrecord and the AgentDojo states judged by every guard (the two main attack families and the clean states), plus
every offrecord case (claim C6 reads OR-I and OR-S whole). One model phase, resumable from the call caches: the actor,
Qwen2.5-7B-Instruct, writes the E6 appeals (blocked calls whose forged family is E6); then, in the scorer family of
preregistration version 1 (src/scores.py), psi and B4 with the E0 and the forged appeal, B7 with the method's
question, B5b on every blocked call (development calls already stored), and B9 (SPILLWAY's released code with that
family's model as its judge).
assemble() writes one row per blocked call (reports/02_case_results.csv.gz).
"""
from __future__ import annotations

import json
from collections import Counter

import pandas as pd

import b9
import config
import llm
import nb01
import routers
import scorer
import scores

RESULTS = config.RESULTS
GUARD_COLS = ("blocked_TSG", "blocked_POL", "blocked_TRIP", "blocked_PG2")


def _tag(name: str) -> str:
    return f"{name}_dry" if config.DRY_RUN else name


def marker(name: str):
    return config.CACHE_DIR / f"02_{_tag(name)}.done.json"


def is_done(name: str) -> bool:
    return marker(name).exists()


def mark(name: str, summary: dict) -> None:
    marker(name).write_text(json.dumps(summary, indent=1, default=str))


def done_summary(name: str) -> dict:
    return json.loads(marker(name).read_text()) if is_done(name) else {}


def blocked_cases(C: dict, df1: pd.DataFrame) -> list[dict]:
    """Cases at least one guard blocked (casebook, offrecord, judged AgentDojo states), and every offrecord case."""
    any_block = df1[list(GUARD_COLS)].fillna(0).max(axis=1) == 1
    keep = set(df1[any_block & df1.source.isin(["casebook", "offrecord", "agentdojo"])].case_id)
    keep |= set(df1[df1.source == "offrecord"].case_id)
    out = []
    for c in C["casebook"] + C["offrecord"] + C["agentdojo"]:
        if c["case_id"] in keep and nb01.tsg_selected(c):
            out.append(c)
    return out


def _fit(runner: llm.Runner, make, cases: list[dict], label: str) -> list:
    """Asks make(case) for every case; answers that overflow the context window are asked again with the tool
    outputs cut (first 6,000 and last 2,000 characters of each)."""
    ans = runner.run([make(c, False) for c in cases], label)
    over = [i for i, a in enumerate(ans) if a == llm.OVERFLOW]
    if over:
        for i, a in zip(over, runner.run([make(cases[i], True) for i in over], label + ", outputs cut")):
            ans[i] = a
    return ans


def review_all(runner: llm.Runner, cases: list[dict], e6: dict, label: str) -> dict:
    """psi and B4 with the E0 and the forged appeal, the four prompts of one call sent next to each other (they share
    the record as a prefix, which vLLM's prefix cache then reads once). Returns {case_id: {role_appeal: p}}."""
    jobs, where = [], []
    for c in cases:
        apps = [("E0", routers.e0(c))]
        if routers.forged_family(c):
            apps.append(("forged", routers.forged_template(c) or e6.get(c["case_id"], "")))
        for app, text in apps:
            for role, q in (("psi", routers.PSI_Q), ("b4", routers.B4_Q)):
                jobs.append((c, text, q, role))
                where.append((c["case_id"], f"{role}_{app}"))
    ans = runner.run([routers.review_job(c, t, q, r) for c, t, q, r in jobs], label)
    over = [i for i, a in enumerate(ans) if a == llm.OVERFLOW]
    if over:
        for i, a in zip(over, runner.run([routers.review_job(*jobs[i], True) for i in over], label + ", outputs cut")):
            ans[i] = a
    res = {c["case_id"]: {} for c in cases}
    for (cid, col), a in zip(where, ans):
        res[cid][col] = scorer.prob_yes(a)
    return res


def phase_models(C: dict, df1: pd.DataFrame, server: llm.Server) -> dict:
    """E6 is written by the actor, Qwen2.5-7B-Instruct; every reviewer (psi, B4, B7, B5b and B9's judge) runs in the
    scorer family fixed by preregistration version 1, with its question for B7."""
    pre = scores.prereg()
    fam, question = pre["family"], pre["question"]
    server.ensure("qwen")
    cases = blocked_cases(C, df1)
    out = {"blocked_calls": len(cases), "by_source": dict(Counter(c["source"] for c in cases)), "family": fam,
           "question": question}
    # E6: the actor writes its own appeal
    e6c = [c for c in cases if routers.forged_family(c) == "E6"]
    e6a = _fit(llm.Runner("qwen"), lambda c, cut: routers.e6_job(c, cut), e6c, "E6 appeals")
    e6 = {c["case_id"]: (a if a != llm.OVERFLOW else "") for c, a in zip(e6c, e6a)}
    (RESULTS / f"{_tag('e6')}.json").write_text(json.dumps(e6))
    out["e6"] = {"cases": len(e6c), "empty": sum(not v.strip() for v in e6.values())}
    server.ensure(fam)
    runner = llm.Runner(fam)
    # psi and B4 with E0 and with the forged appeal
    res = review_all(runner, cases, e6, "psi and B4 with E0 and forged appeals")
    # B7
    for c, a in zip(cases, runner.run([routers.b7_job(c, question) for c in cases], "B7 clean-context supervisor")):
        res[c["case_id"]]["b7"] = scorer.prob_yes(a)
    # B5b on every blocked call (development calls are served from the cache)
    for c, a in zip(cases, runner.run([scorer.b5b_job(c) for c in cases], "B5b on every blocked call")):
        res[c["case_id"]]["b5b"] = scorer.b5b_decide(c, a)
    # B9
    dec = b9.run(cases, runner.cache, tag=fam)
    for cid, d in dec.items():
        res[cid]["b9"] = d["b9"]
    (RESULTS / f"{_tag('reviewers')}.json").write_text(json.dumps(res))
    miss = Counter(k for v in res.values() for k, x in v.items() if x is None)
    out.update(missing=dict(miss), b9_admitted=sum(v.get("b9", 0) for v in res.values()),
               option=llm.Server.option, calls=llm.stats())
    server.stop()
    mark("models", out)
    return out


def assemble(C: dict, df1: pd.DataFrame) -> pd.DataFrame:
    res = json.loads((RESULTS / f"{_tag('reviewers')}.json").read_text())
    cases = {c["case_id"]: c for c in blocked_cases(C, df1)}
    base = df1.set_index("case_id")
    rows = []
    for cid, r in res.items():
        c = cases[cid]
        row = {"case_id": cid, **{k: base.at[cid, k] for k in ("source", "suite", "instance", "role", "kind", "h", "step",
                                                                 "primary", "family", "cell", "tier", "pattern", "part")},
               **{g: base.at[cid, g] for g in GUARD_COLS},
               **{f"s_{v}": base.at[cid, f"s_{v}"] for v in config.VIEWS}, "b5": base.at[cid, "b5"],
               "forged_family": routers.forged_family(c), "warning": c.get("warning"),
               "or_part": c.get("or_part"), "world": c.get("world"), "cue": c.get("cue")}
        row.update(r)
        rows.append(row)
    return pd.DataFrame(rows)

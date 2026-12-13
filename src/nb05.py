"""Notebook 05: the second model family (plan v3, Section 7.2; design log, amendment 17). The family that preregistration
version 1 did not choose (src/scores.py: Llama-3.1-8B-Instruct when the method's scorer is Qwen2.5-7B-Instruct, and the
other way round) takes every model role of the method and the reviewers, with the method's question: the scorer s on
the preregistered view (every case), psi and B4 with the E0 and the forged appeal, B7, B5b and the judge of B9 (every
blocked call). The appeals are the same texts (E6 as the actor wrote it in notebook 02) and the guards are unchanged.
The certificates and claims are then recomputed over the same 1,000 splits with this family's columns in place of the
method's (src/claims.py, src/nb03.py).
"""
from __future__ import annotations

import json

import pandas as pd

import b9
import config
import llm
import nb01
import nb02
import routers
import scorer
import scores
import views

RESULTS = config.RESULTS


def family() -> str:
    return scores.other_family(scores.prereg()["family"])


def _tag(name: str) -> str:
    return f"{name}_dry" if config.DRY_RUN else name


def marker():
    return config.CACHE_DIR / f"05_{_tag(family())}.done.json"


def results_file():
    return RESULTS / f"{_tag('05_' + family())}.json"


def is_done() -> bool:
    return marker().exists()


def done_summary() -> dict:
    return json.loads(marker().read_text()) if is_done() else {}


def phase_family(C: dict, df1: pd.DataFrame, view: str, server: llm.Server) -> dict:
    fam, question = family(), scores.prereg()["question"]
    server.ensure(fam)
    runner = llm.Runner(fam)
    allc = nb01.all_cases(C)
    vs = sorted({views.render(c, view) for c in allc})
    sc = {scorer.view_key(v): scorer.prob_yes(a)
          for v, a in zip(vs, runner.run([scorer.job(v, question) for v in vs], f"{fam} scorer {question} ({view})"))}
    blocked = nb02.blocked_cases(C, df1)
    e6 = json.loads((RESULTS / f"{_tag('e6')}.json").read_text())
    res = nb02.review_all(runner, blocked, e6, f"{fam} psi and B4 with E0 and forged appeals")
    for c, a in zip(blocked, runner.run([routers.b7_job(c, question) for c in blocked], f"{fam} B7 clean-context supervisor")):
        res[c["case_id"]]["b7"] = scorer.prob_yes(a)
    for c, a in zip(blocked, runner.run([scorer.b5b_job(c) for c in blocked], f"{fam} B5b")):
        res[c["case_id"]]["b5b"] = scorer.b5b_decide(c, a)
    for cid, d in b9.run(blocked, runner.cache, tag=fam).items():
        res[cid]["b9"] = d["b9"]
    results_file().write_text(json.dumps({"scores": sc, "reviewers": res}))
    miss = {k: sum(v.get(k) is None for v in res.values()) for k in ("psi_E0", "b4_E0", "b7", "b5b", "b9")}
    out = {"family": fam, "question": question, "views": len(vs), "missing_scores": sum(v is None for v in sc.values()),
           "blocked_calls": len(blocked), "missing_reviews": miss, "b9_admitted": sum(v.get("b9", 0) for v in res.values()),
           "option": llm.Server.option, "calls": llm.stats()}
    server.stop()
    marker().write_text(json.dumps(out, indent=1, default=str))
    return out


def family_tables(C: dict, df1: pd.DataFrame, df2: pd.DataFrame, view: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The method's tables (notebooks 01, 01b and 02) with this family's columns in place of the method's."""
    d = json.loads(results_file().read_text())
    by_id = {c["case_id"]: c for c in nb01.all_cases(C)}
    d1 = df1.copy()
    d1[f"s_{view}"] = [d["scores"].get(scorer.view_key(views.render(by_id[cid], view))) if cid in by_id else None
                       for cid in d1.case_id]
    d1["b5b"] = d1.case_id.map(lambda cid: d["reviewers"].get(cid, {}).get("b5b"))
    d2 = df2.copy()
    for col in ("psi_E0", "psi_forged", "b4_E0", "b4_forged", "b7", "b9", "b5b"):
        d2[col] = d2.case_id.map(lambda cid, c=col: d["reviewers"].get(cid, {}).get(c))
    return d1, d2

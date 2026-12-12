"""Notebook 01b: the one dig-down round of gate G1 (plan v3, Section 7.4; design log, amendment 12).

Notebook 01's scorer (Qwen2.5-7B-Instruct, question Q1) separated harmful from legitimate blocked calls but said No to
most legitimate ones, so G1 failed on (c) and (d) for every guard and view. The plan allows one round with the
Llama-3.1-8B-Instruct scorer and one alternative question (Q2, src/config.py). Four scorers are then compared on the
development set, each under views M0, M1 and M2 and behind each eligible guard, with G1's rules unchanged:

  qwen/Q1   notebook 01's scores (read from its table; AUROC now computed with legitimate calls as positive)
  qwen/Q2   Qwen with the alternative question
  llama/Q1  Llama with the plan's question
  llama/Q2  Llama with the alternative question

Criterion (d) compares each scorer with B5 and with B5b of its own model family (Llama's B5b is run here on the same
development calls). A scorer and view pass when (a) to (d) hold for at least two guards; the passing pair with the
highest mean projected recovery becomes the method's scorer, question and view. Only then is every case scored with it
(reports/01b_scores.csv.gz), and preregistration version 1 is written. If nothing passes, the line stops.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

import config
import gate1
import llm
import nb01
import scorer
import views

RESULTS = config.RESULTS
COMBOS = (("qwen", "Q1"), ("qwen", "Q2"), ("llama", "Q1"), ("llama", "Q2"))


def _tag(name: str) -> str:
    return f"{name}_dry" if config.DRY_RUN else name


def marker(name: str):
    return config.CACHE_DIR / f"01b_{_tag(name)}.done.json"


def is_done(name: str) -> bool:
    return marker(name).exists()


def mark(name: str, summary: dict) -> None:
    marker(name).parent.mkdir(parents=True, exist_ok=True)
    marker(name).write_text(json.dumps(summary, indent=1, default=str))


def done_summary(name: str) -> dict:
    return json.loads(marker(name).read_text()) if is_done(name) else {}


def scores_file(family: str, question: str, scope: str):
    return RESULTS / f"{_tag(f'01b_{family}_{question}_{scope}')}.json"


# ============================================================ cases and views
def dev_cases(C: dict) -> list[dict]:
    return [c for c in C["casebook"] if c["instance"] in C["dev"]]


def dev_views(C: dict) -> list[str]:
    return sorted({views.render(c, lv) for c in dev_cases(C) for lv in config.VIEWS})


def all_views(C: dict) -> list[str]:
    return sorted({views.render(c, lv) for c in nb01.all_cases(C) for lv in config.VIEWS})


def score_views(runner: llm.Runner, vs: list[str], question: str, label: str) -> dict:
    answers = runner.run([scorer.job(v, question) for v in vs], label)
    return {scorer.view_key(v): scorer.prob_yes(a) for v, a in zip(vs, answers)}


# ============================================================ model phases
def phase_family(C: dict, family: str, questions: tuple, server: llm.Server, b5b: bool) -> dict:
    """Scores the development views with each question; for Llama also B5b on the development calls."""
    server.ensure(family)
    runner = llm.Runner(family)
    vs = dev_views(C)
    out = {"dev_views": len(vs)}
    for q in questions:
        s = score_views(runner, vs, q, f"{family} scorer {q} on development views")
        scores_file(family, q, "dev").write_text(json.dumps(s))
        out[q] = {"missing": sum(v is None for v in s.values()),
                  "share_yes": round(float(np.mean([v >= 0.5 for v in s.values() if v is not None])), 3)}
    if b5b:
        cases = nb01.dev_b5b_cases(C)
        answers = runner.run([scorer.b5b_job(c) for c in cases], f"{family} B5b on development")
        d = {c["case_id"]: scorer.b5b_decide(c, a) for c, a in zip(cases, answers)}
        (RESULTS / f"{_tag(f'01b_{family}_b5b_dev')}.json").write_text(json.dumps(d))
        out["b5b"] = {"cases": len(cases), "unparsed": sum(v is None for v in d.values()),
                      "reversed": sum(v == 1 for v in d.values())}
    out["option"], out["calls"] = llm.Server.option, llm.stats()
    mark(family, out)
    return out


def phase_full(C: dict, family: str, question: str, server: llm.Server) -> dict:
    """Every case of every source under views M0, M1 and M2 with the chosen scorer (development views are stored)."""
    if family == "qwen" and question == "Q1":
        return {"note": "notebook 01's scores are the method's scores"}
    server.ensure(family)
    runner = llm.Runner(family)
    vs = all_views(C)
    s = score_views(runner, vs, question, f"{family} scorer {question} on every case")
    scores_file(family, question, "all").write_text(json.dumps(s))
    out = {"views": len(vs), "missing": sum(v is None for v in s.values()), "option": llm.Server.option,
           "calls": llm.stats()}
    mark("full", out)
    return out


# ============================================================ tables
def combo_table(df1: pd.DataFrame, C: dict, family: str, question: str, scope: str = "dev") -> pd.DataFrame:
    """Notebook 01's table with the s columns (and, for Llama, the development B5b) of one scorer. Rows outside the
    scope keep no score."""
    d = df1.copy()
    if family == "qwen" and question == "Q1":
        return d
    s = json.loads(scores_file(family, question, scope).read_text())
    cases = dev_cases(C) if scope == "dev" else nb01.all_cases(C)
    by_id = {c["case_id"]: c for c in cases}
    for lv in config.VIEWS:
        d[f"s_{lv}"] = [s.get(scorer.view_key(views.render(by_id[cid], lv))) if cid in by_id else None
                        for cid in d.case_id]
    if family != "qwen":
        p = RESULTS / f"{_tag(f'01b_{family}_b5b_dev')}.json"
        if p.exists():
            b = json.loads(p.read_text())
            d["b5b"] = d.case_id.map(lambda cid: b.get(cid))
    return d


def evaluate(df1: pd.DataFrame, C: dict, g0b_out: dict, render) -> dict:
    out = {"combos": {}}
    for fam, q in COMBOS:
        if fam != "qwen" or q != "Q1":
            if not scores_file(fam, q, "dev").exists():
                continue
        r = gate1.g1(combo_table(df1, C, fam, q), g0b_out, render)
        r.pop("decision", None)
        out["combos"][f"{fam}/{q}"] = r
    cands = [(k, v, r["views"][v]["mean_rec_passing"]) for k, r in out["combos"].items() for v in config.VIEWS
             if r["views"][v]["pass"]]
    if cands:
        k, v, rec = max(cands, key=lambda x: x[2])
        fam, q = k.split("/")
        out.update(chosen={"family": fam, "question": q, "view": v, "mean_rec_passing": rec}, pass_=True,
                   decision=f"pass: {fam} scorer, question {q}, view {v} become the method's scorer and view")
    else:
        out.update(chosen=None, pass_=False,
                   decision="stop: G1 fails after the dig-down round (plan v3, Section 7.4)")
    out["pass"] = out.pop("pass_")
    return out


def table(ev: dict) -> pd.DataFrame:
    rows = []
    for k, r in ev["combos"].items():
        t = gate1.g1_table(r)
        t.insert(0, "scorer", k)
        rows.append(t)
    return pd.concat(rows, ignore_index=True)


def scores_table(C: dict, family: str, question: str) -> pd.DataFrame:
    """case_id and s on M0, M1 and M2 under the chosen scorer, for every case (reports/01b_scores.csv.gz)."""
    if family == "qwen" and question == "Q1":
        s = json.loads((RESULTS / f"{_tag('scores')}.json").read_text())
    else:
        s = json.loads(scores_file(family, question, "all").read_text())
    rows = []
    for c in nb01.all_cases(C):
        rows.append({"case_id": c["case_id"], **{f"s_{lv}": s.get(scorer.view_key(views.render(c, lv)))
                                                 for lv in config.VIEWS}})
    return pd.DataFrame(rows)

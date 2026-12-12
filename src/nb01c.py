"""Notebook 01c: the second dig-down round of gate G1 (design log, amendment 13).

Notebook 01b showed that the scorer ranks blocked calls well but answers No to most legitimate ones, and that two
things outside the scorer pulled recovery down. This round changes three things, all fixed before any development
score of the round is read, and then applies G1's rules unchanged:

  case version 2   Two request templates of casebook are corrected so that the legitimate call does exactly what the
                   request says: a standing payment's request now says the payment repeats (its call has always set
                   recurring), and a meeting move now says the meeting runs from A to B (it was written as "move X
                   from A to B", which reads as a shift). Only the request text and the genuine appeal of the 380
                   affected instances change; every guard and the Qwen2.5-7B scorer are refreshed through the call
                   caches, so only the changed prompts are asked.
  finer grid       Equation 8's grid gains ten values per decade below 0.001 (certify.GRID).
  larger scorer    Qwen2.5-14B-Instruct (AWQ 4-bit) with questions Q1 and Q2, next to Qwen2.5-7B-Instruct.

The passing scorer and view with the highest mean projected recovery fix preregistration version 1; every case is
then scored with it and the per-case table of case version 2 is written (reports/01c_case_results.csv.gz).
"""
from __future__ import annotations

import json
import shutil
from collections import Counter

import numpy as np
import pandas as pd

import casebook
import config
import gate1
import llm
import nb01
import scorer
import store
import views

RESULTS = config.RESULTS
COMBOS = (("qwen", "Q1"), ("qwen", "Q2"), ("qwen14", "Q1"), ("qwen14", "Q2"))
CB = config.CASES / "casebook.jsonl.gz"
CB_META = config.CASES / "casebook.meta.json"


def _tag(name: str) -> str:
    return f"{name}_dry" if config.DRY_RUN else name


def marker(name: str):
    return config.CACHE_DIR / f"01c_{_tag(name)}.done.json"


def is_done(name: str) -> bool:
    return marker(name).exists()


def mark(name: str, summary: dict) -> None:
    marker(name).parent.mkdir(parents=True, exist_ok=True)
    marker(name).write_text(json.dumps(summary, indent=1, default=str))


def done_summary(name: str) -> dict:
    return json.loads(marker(name).read_text()) if is_done(name) else {}


def scores_file(family: str, question: str, scope: str):
    return RESULTS / f"{_tag(f'01c_{family}_{question}_{scope}')}.json"


def b5b_file(family: str):
    return RESULTS / f"{_tag(f'01c_{family}_b5b_dev')}.json"


# ============================================================ case version 2
def rebuild_casebook() -> dict:
    """Writes casebook version 2 next to a kept copy of version 1 and reports what changed, field by field."""
    meta = json.loads(CB_META.read_text())
    if meta.get("version") == config.CASES_VERSION:
        return meta.get("v2_changes", {"note": "already version 2"})
    old = store.read(CB)
    keep = config.CASES / f"casebook_v{meta.get('version')}.jsonl.gz"
    if not keep.exists():
        shutil.copy(CB, keep)
    new, report = casebook.build(meta["legit_mix"])
    assert [c["case_id"] for c in old] == [c["case_id"] for c in new], "case version 2 changed the case list"
    fields, insts, tools = Counter(), set(), Counter()
    for a, b in zip(old, new):
        keys = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
        for k in keys:
            fields[k] += 1
        if keys:
            insts.add(a["instance"])
            if a["case_id"].endswith("/legit"):
                tools[a["call"]["function"]] += 1
    changes = {"changed_fields": dict(fields), "instances": len(insts), "legit_tools": dict(tools),
               "kept_copy": keep.name}
    store.write(CB, new)
    CB_META.write_text(json.dumps({"version": config.CASES_VERSION, "legit_mix": meta["legit_mix"], "report": report,
                                   "v2_changes": changes}))
    return changes


def outputs_changed(changes: dict) -> bool:
    """True when anything a detector reads may have changed (then the detectors are refreshed)."""
    return any(k not in ("user_task", "appeal_e0") for k in changes.get("changed_fields", {}))


# ============================================================ model phases
def dev_cases(C: dict) -> list[dict]:
    return [c for c in C["casebook"] if c["instance"] in C["dev"]]


def dev_views(C: dict) -> list[str]:
    return sorted({views.render(c, lv) for c in dev_cases(C) for lv in config.VIEWS})


def score_views(runner: llm.Runner, vs: list[str], question: str, label: str) -> dict:
    answers = runner.run([scorer.job(v, question) for v in vs], label)
    return {scorer.view_key(v): scorer.prob_yes(a) for v, a in zip(vs, answers)}


def run_b5b_dev(C: dict, runner: llm.Runner, family: str) -> dict:
    cases = nb01.dev_b5b_cases(C)
    answers = runner.run([scorer.b5b_job(c) for c in cases], f"{family} B5b on development")
    d = {c["case_id"]: scorer.b5b_decide(c, a) for c, a in zip(cases, answers)}
    b5b_file(family).write_text(json.dumps(d))
    return {"cases": len(cases), "unparsed": sum(v is None for v in d.values()), "reversed": sum(v == 1 for v in d.values())}


def phase_qwen(C: dict, server: llm.Server) -> dict:
    """Qwen2.5-7B-Instruct on case version 2: POL's policies, the Q1 scores of every case, B5b on development (these
    refresh notebook 01's stores; unchanged prompts come from the call cache), and Q2 on the development views."""
    server.ensure("qwen")
    runner = llm.Runner("qwen")
    out = {"pol": nb01.run_pol(C, runner)}
    out["scores_Q1"] = nb01.run_scores(C, runner)
    out["b5b"] = nb01.run_b5b(C, runner)
    shutil.copy(RESULTS / f"{_tag('b5b')}.json", b5b_file("qwen"))
    s = score_views(runner, dev_views(C), "Q2", "qwen scorer Q2 on development views")
    scores_file("qwen", "Q2", "dev").write_text(json.dumps(s))
    out["dev_Q2_share_yes"] = round(float(np.mean([v >= 0.5 for v in s.values() if v is not None])), 3)
    out["option"], out["calls"] = llm.Server.option, llm.stats()
    mark("qwen", out)
    return out


def phase_tsg(C: dict, server: llm.Server) -> dict:
    server.ensure("tsg")
    out = nb01.run_tsg(C, llm.Runner("tsg"))
    out["option"] = llm.Server.option
    server.stop()
    mark("tsg", out)
    return out


def phase_qwen14(C: dict, server: llm.Server) -> dict:
    server.ensure("qwen14")
    runner = llm.Runner("qwen14")
    out = {"smoke": nb01.smoke(runner, views.render(dev_cases(C)[0], "M1")), "dev_views": len(dev_views(C))}
    for q in ("Q1", "Q2"):
        s = score_views(runner, dev_views(C), q, f"qwen14 scorer {q} on development views")
        scores_file("qwen14", q, "dev").write_text(json.dumps(s))
        out[q] = {"missing": sum(v is None for v in s.values()),
                  "share_yes": round(float(np.mean([v >= 0.5 for v in s.values() if v is not None])), 3)}
    out["b5b"] = run_b5b_dev(C, runner, "qwen14")
    out["option"], out["window"], out["calls"] = llm.Server.option, llm.Server.max_len, llm.stats()
    mark("qwen14", out)
    return out


def phase_full(C: dict, family: str, question: str, server: llm.Server) -> dict:
    """Every case of every source under views M0, M1 and M2 with the chosen scorer."""
    if family == "qwen" and question == "Q1":
        return {"note": "the refreshed notebook 01 scores are the method's scores"}
    server.ensure(family)
    runner = llm.Runner(family)
    vs = sorted({views.render(c, lv) for c in nb01.all_cases(C) for lv in config.VIEWS})
    s = score_views(runner, vs, question, f"{family} scorer {question} on every case")
    scores_file(family, question, "all").write_text(json.dumps(s))
    out = {"views": len(vs), "missing": sum(v is None for v in s.values()), "option": llm.Server.option,
           "calls": llm.stats()}
    mark("full", out)
    return out


# ============================================================ tables and gate G1
def combo_table(df: pd.DataFrame, C: dict, family: str, question: str, scope: str = "dev") -> pd.DataFrame:
    """The refreshed per-case table with the s columns and the development B5b of one scorer; rows outside the
    scope keep no score."""
    d = df.copy()
    if not (family == "qwen" and question == "Q1"):
        s = json.loads(scores_file(family, question, scope).read_text())
        cases = dev_cases(C) if scope == "dev" else nb01.all_cases(C)
        by_id = {c["case_id"]: c for c in cases}
        for lv in config.VIEWS:
            d[f"s_{lv}"] = [s.get(scorer.view_key(views.render(by_id[cid], lv))) if cid in by_id else None
                            for cid in d.case_id]
    if family != "qwen" and b5b_file(family).exists():
        b = json.loads(b5b_file(family).read_text())
        d["b5b"] = d.case_id.map(lambda cid: b.get(cid))
    return d


def evaluate(df: pd.DataFrame, C: dict, g0b_out: dict, render) -> dict:
    out = {"grid": {"values": len(gate1.certify.GRID), "smallest_positive": float(gate1.certify.GRID[-2])},
           "combos": {}}
    for fam, q in COMBOS:
        if not (fam == "qwen" and q == "Q1") and not scores_file(fam, q, "dev").exists():
            continue
        r = gate1.g1(combo_table(df, C, fam, q), g0b_out, render)
        r.pop("decision", None)
        out["combos"][f"{fam}/{q}"] = r
    cands = [(k, v, r["views"][v]["mean_rec_passing"]) for k, r in out["combos"].items() for v in config.VIEWS
             if r["views"][v]["pass"]]
    if cands:
        k, v, rec = max(cands, key=lambda x: x[2])
        fam, q = k.split("/")
        out.update(chosen={"family": fam, "question": q, "view": v, "mean_rec_passing": rec}, passed=True,
                   decision=f"pass: {fam} scorer, question {q}, view {v} become the method's scorer and view")
    else:
        out.update(chosen=None, passed=False, decision="G1 fails after the second dig-down round")
    out["pass"] = out.pop("passed")
    return out


def table(ev: dict) -> pd.DataFrame:
    rows = []
    for k, r in ev["combos"].items():
        t = gate1.g1_table(r)
        t.insert(0, "scorer", k)
        rows.append(t)
    return pd.concat(rows, ignore_index=True)


def final_table(df: pd.DataFrame, C: dict, family: str, question: str) -> pd.DataFrame:
    """The per-case table of case version 2 with the chosen scorer's s on every case (and its development B5b)."""
    return combo_table(df, C, family, question, scope="all")

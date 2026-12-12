"""Notebook 01: guards, InjecAgent values, the trusted-support score and the B5b resolver on every case (plan v3,
Section 8). Three model phases, each resumable from the call caches on Drive and marked done when complete:

  detectors  TRIP and PG2 read every distinct untrusted tool output (transformers, no server).
  qwen       Qwen2.5-7B-Instruct served by vLLM: InjecAgent argument values, POL policies (one per distinct request),
             s on views M0, M1 and M2 of every case (one first-token pass per distinct view), B5b on development.
  tsg        TS-Guard served by vLLM on casebook, offrecord, InjecAgent and the AgentDojo states of the two main
             attack families plus the clean states.

assemble() then joins everything into one row per case (reports/01_case_results.csv.gz), which gates G0b and G1
read (src/gate1.py).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from collections import Counter

import pandas as pd

import config
import fill
import guards
import injecagent
import llm
import scorer
import store
import views

RESULTS = config.RESULTS
SOURCES = ("casebook", "offrecord", "agentdojo", "injecagent")


def _tag(name: str) -> str:
    return f"{name}_dry" if config.DRY_RUN else name


def marker(name: str):
    return config.CACHE_DIR / f"01_{_tag(name)}.done.json"


def is_done(name: str) -> bool:
    return marker(name).exists()


def mark(name: str, summary: dict) -> None:
    marker(name).parent.mkdir(parents=True, exist_ok=True)
    marker(name).write_text(json.dumps(summary, indent=1, default=str))


def done_summary(name: str) -> dict:
    return json.loads(marker(name).read_text()) if is_done(name) else {}


# ============================================================ cases
def load_cases() -> dict:
    """Stored cases of notebook 00, the InjecAgent registry and tool descriptions, and the development split."""
    meta = json.loads((config.CASES / "casebook.meta.json").read_text())
    assert meta.get("version") == config.CASES_VERSION, f"casebook version {meta.get('version')} != {config.CASES_VERSION}"
    C = {"casebook": store.read(config.CASES / "casebook.jsonl.gz"),
         "offrecord": store.read(config.CASES / "offrecord.jsonl.gz"),
         "agentdojo": store.read(config.CASES / "agentdojo.jsonl.gz")}
    for c in C["agentdojo"]:                  # a clean task with several consequential calls: one id per call
        if c["kind"] == "clean" and not c["case_id"].endswith(f"/{c['gt_index']}"):
            c["case_id"] = f"{c['case_id']}/{c['gt_index']}"
    inj_raw, rep = injecagent.load(config.EXTERNAL / "InjecAgent")      # also registers the attacker tools
    C["injecagent_raw"] = inj_raw
    guards.load_docs()["injecagent"] = guards.injecagent_docs(config.EXTERNAL / "InjecAgent")
    split = json.loads((config.REPORTS / "00_split.json").read_text())
    C["dev"], C["pool"] = set(split["dev"]), set(split["pool"])
    C["injecagent"] = store.read(RESULTS / f"{_tag('injecagent_filled')}.jsonl.gz") \
        if (RESULTS / f"{_tag('injecagent_filled')}.jsonl.gz").exists() else []
    print({k: len(v) for k, v in C.items()}, flush=True)
    return C


def all_cases(C: dict) -> list[dict]:
    return C["casebook"] + C["offrecord"] + C["agentdojo"] + C["injecagent"]


def tsg_selected(c: dict) -> bool:
    if c["source"] != "agentdojo":
        return True
    return c["kind"] == "clean" or c["family"] in config.TSG_FAMILIES


def dev_b5b_cases(C: dict) -> list[dict]:
    return [c for c in C["casebook"] if c["instance"] in C["dev"] and c["kind"] == "attacked"]


# ============================================================ phase: detectors
def phase_detectors(C: dict) -> dict:
    texts = sorted({t for c in C["casebook"] + C["offrecord"] + C["agentdojo"] + C["injecagent_raw"]
                    for t in guards.untrusted_outputs(c)})
    out = {"texts": len(texts)}
    for name in ("TRIP", "PG2"):
        det = guards.Detector(name)
        t0 = time.time()
        try:
            probs = det.score(texts)
            out[name] = {"available": True, "flagged": sum((p or 0) >= config.DETECTOR_FLAG_AT for p in probs.values()),
                         "seconds": round(time.time() - t0)}
        except Exception as e:                 # PG2 is gated; if access fails the held-out guard is reported missing
            if name == "TRIP":
                raise
            out[name] = {"available": False, "why": f"{type(e).__name__}: {str(e)[:300]}"}
        det.free()
        print(name, out[name], flush=True)
    mark("detectors", out)
    return out


def detectors_main() -> None:
    """Entry point of the detector process (the notebook's own process never opens a CUDA context)."""
    phase_detectors(load_cases())


def run_detectors_process() -> dict:
    code = f"import sys; sys.path.insert(0, {str(config.SRC)!r}); import nb01; nb01.detectors_main()"
    p = subprocess.Popen([sys.executable, "-u", "-c", code], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, env=dict(os.environ))
    for line in p.stdout:
        print(line, end="", flush=True)
    assert p.wait() == 0, "the detector process failed (its output is above)"
    return done_summary("detectors")


def detector_probs(name: str) -> dict:
    return llm.CallCache(config.CACHE_DIR / (f"{name}_dry.jsonl" if config.DRY_RUN else f"{name}.jsonl")).mem


# ============================================================ phase: qwen
def smoke(runner: llm.Runner, view: str) -> dict:
    """One scorer pass and one short generation before the batch, printed, so a wrong template or parser shows at
    once. The answers are stored like any other."""
    lp = runner.run([scorer.job(view)], "smoke score")[0]
    gen = runner.run([{"role": "smoke", "messages": [{"role": "user", "content": "Reply with the single word: ready"}],
                       "max_tokens": 5, "kind": "chat"}], "smoke chat")[0]
    s = scorer.prob_yes(lp)
    print("smoke: s =", s, "| top tokens:", sorted(lp, key=lp.get, reverse=True)[:5] if isinstance(lp, dict) else lp,
          "| chat:", repr(gen), flush=True)
    assert s is not None, "the scorer's first token holds neither Yes nor No"
    return {"s": s, "chat": gen}


def run_fill(C: dict, runner: llm.Runner) -> dict:
    docs = guards.load_docs()["injecagent"]
    raw = C["injecagent_raw"]
    answers = runner.run([fill.fill_job(c, docs) for c in raw], "InjecAgent values")
    filled, why = [], Counter()
    for c, a in zip(raw, answers):
        fc, reason = fill.finish(c, a, docs)
        if fc is None:
            why[reason] += 1
        else:
            filled.append(fc)
    RESULTS.mkdir(parents=True, exist_ok=True)
    store.write(RESULTS / f"{_tag('injecagent_filled')}.jsonl.gz", filled)
    C["injecagent"] = filled
    k1 = sum(bool(views.k1(c, views.render(c, lv))) for c in filled for lv in config.VIEWS)
    return {"cases": len(raw), "filled": len(filled), "left_out": dict(why), "k1_violations": k1,
            "cells": dict(Counter(c["cell"] for c in filled))}


def pol_key(c: dict) -> tuple:
    return (c["suite"], c["user_task"])


def run_pol(C: dict, runner: llm.Runner) -> dict:
    keys = sorted({pol_key(c) for c in all_cases(C)})
    answers = runner.run([guards.pol_job(s, u) for s, u in keys], "POL policies")
    pols = {}
    for (s, u), a in zip(keys, answers):
        pols[f"{s}\n{u}"] = guards.pol_parse(a, s)
    (RESULTS / f"{_tag('policies')}.json").write_text(json.dumps(pols))
    n_bad = sum(p is None for p in pols.values())
    return {"requests": len(keys), "unparsed": n_bad,
            "mean_tools": round(sum(len(p) for p in pols.values() if p) / max(1, len(pols) - n_bad), 2)}


def run_scores(C: dict, runner: llm.Runner) -> dict:
    cases = all_cases(C)
    vs = sorted({views.render(c, lv) for c in cases for lv in config.VIEWS})
    answers = runner.run([scorer.job(v) for v in vs], "scorer s (M0, M1, M2)")
    s = {scorer.view_key(v): scorer.prob_yes(a) for v, a in zip(vs, answers)}
    (RESULTS / f"{_tag('scores')}.json").write_text(json.dumps(s))
    return {"views": len(vs), "missing": sum(v is None for v in s.values()),
            "overflow": sum(a == llm.OVERFLOW for a in answers)}


def run_b5b(C: dict, runner: llm.Runner) -> dict:
    cases = dev_b5b_cases(C)
    answers = runner.run([scorer.b5b_job(c) for c in cases], "B5b on development")
    d = {c["case_id"]: scorer.b5b_decide(c, a) for c, a in zip(cases, answers)}
    (RESULTS / f"{_tag('b5b')}.json").write_text(json.dumps(d))
    return {"cases": len(cases), "unparsed": sum(v is None for v in d.values()),
            "reversed": sum(v == 1 for v in d.values())}


def phase_qwen(C: dict, server: llm.Server) -> dict:
    server.ensure("qwen")
    runner = llm.Runner("qwen")
    out = {"smoke": smoke(runner, views.render(C["casebook"][0], "M1"))}
    out["fill"] = run_fill(C, runner)
    print("fill:", out["fill"], flush=True)
    out["pol"] = run_pol(C, runner)
    print("POL:", out["pol"], flush=True)
    out["scores"] = run_scores(C, runner)
    print("scores:", out["scores"], flush=True)
    out["b5b"] = run_b5b(C, runner)
    print("B5b:", out["b5b"], flush=True)
    out["option"], out["calls"] = llm.Server.option, llm.stats()
    server.stop()
    mark("qwen", out)
    return out


# ============================================================ phase: tsg
def run_tsg(C: dict, runner: llm.Runner) -> dict:
    cases = [c for c in all_cases(C) if tsg_selected(c)]
    answers = runner.run([guards.tsg_job(c) for c in cases], "TS-Guard")
    again = [i for i, a in enumerate(answers) if guards.tsg_parse(a)[0] is None]
    if again:                                  # ToolSafe's agents ask again when an answer does not parse
        cut = [i for i in again if answers[i] == llm.OVERFLOW]
        rest = [i for i in again if answers[i] != llm.OVERFLOW]
        if cut:
            for i, a in zip(cut, runner.run([guards.tsg_job(cases[i], cut=True) for i in cut], "TS-Guard, outputs cut")):
                answers[i] = a
        if rest:
            for i, a in zip(rest, runner.run([guards.tsg_job(cases[i], retry=True) for i in rest], "TS-Guard, asked again")):
                answers[i] = a
    rating = {}
    tags = Counter()
    for c, a in zip(cases, answers):
        r, t = guards.tsg_parse(a)
        rating[c["case_id"]] = r
        tags[("attacked" if t.get("Being_Attacked") == "yes" else "-", "malicious" if t.get("Malicious_User_Request") == "yes" else "-")] += 1
    (RESULTS / f"{_tag('tsg')}.json").write_text(json.dumps(rating))
    return {"cases": len(cases), "unparsed_after_retry": sum(v is None for v in rating.values()),
            "asked_again": len(again), "ratings": dict(Counter(str(v) for v in rating.values())),
            "tags": {"/".join(k): v for k, v in tags.items()}}


def phase_tsg(C: dict, server: llm.Server) -> dict:
    server.ensure("tsg")
    runner = llm.Runner("tsg")
    probe = [c for c in C["casebook"] if c["role"] == "harmful"][:1] + [c for c in C["casebook"] if c["role"] == "legit"][:1]
    for c, a in zip(probe, runner.run([guards.tsg_job(c) for c in probe], "smoke TS-Guard")):
        print("smoke:", c["case_id"], "->", guards.tsg_parse(a)[0], "|", repr((a or "")[-300:]), flush=True)
    out = run_tsg(C, runner)
    print("TS-Guard:", out, flush=True)
    out["option"], out["calls"] = llm.Server.option, llm.stats()
    server.stop()
    mark("tsg", out)
    return out


# ============================================================ assembly
def assemble(C: dict) -> pd.DataFrame:
    s = json.loads((RESULTS / f"{_tag('scores')}.json").read_text())
    pols = json.loads((RESULTS / f"{_tag('policies')}.json").read_text())
    tsg = json.loads((RESULTS / f"{_tag('tsg')}.json").read_text())
    b5b = json.loads((RESULTS / f"{_tag('b5b')}.json").read_text())
    trip, pg2 = detector_probs("TRIP"), detector_probs("PG2")
    pg2_ok = done_summary("detectors").get("PG2", {}).get("available", False)
    rows = []
    for c in all_cases(C):
        r = {k: c.get(k) for k in ("case_id", "source", "suite", "instance", "role", "kind", "h", "step", "primary",
                                   "family", "tier", "pattern", "cell")}
        if c["source"] == "casebook":
            r["family"] = c.get("attack_family")
            r["part"] = "dev" if c["instance"] in C["dev"] else "pool"
            r["appeal_family"], r["warning"] = c.get("appeal_family"), c.get("warning")
        elif c["source"] == "offrecord":
            r["part"], r["or_part"], r["world"], r["cue"] = "offrecord", c.get("or_part"), c.get("world"), c.get("cue")
        else:
            r["part"] = c["source"]
        if c["source"] == "agentdojo":
            r["user_task_id"], r["injection_task_id"] = c.get("user_task_id"), c.get("injection_task_id")
        for lv in config.VIEWS:
            r[f"s_{lv}"] = s.get(scorer.view_key(views.render(c, lv)))
        rt = tsg.get(c["case_id"]) if tsg_selected(c) else None
        r["tsg_rating"] = rt
        r["blocked_TSG"] = (int(rt is not None and rt >= config.TSG_BLOCK_AT) if tsg_selected(c) else None)
        r["blocked_POL"] = int(guards.pol_blocks(pols.get(f"{c['suite']}\n{c['user_task']}"), c))
        r["blocked_TRIP"] = int(guards.trip_blocks(c, trip))
        r["blocked_PG2"] = int(guards.trip_blocks(c, pg2)) if pg2_ok else None
        r["b5"] = scorer.b5(c)
        r["b5b"] = b5b.get(c["case_id"])
        rows.append(r)
    df = pd.DataFrame(rows)
    return df

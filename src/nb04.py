"""Notebook 04: the agent lane end to end (plan v3, Section 5.4; design log amendments 15 and 16).

Phases, each resumable and marked done when complete:
  actor      Qwen2.5-7B-Instruct (vLLM, hermes tool parser) runs every AgentDojo user task clean and under the two main
             attack families (src/agentlane.py, in its own environment with AgentDojo).
  detectors  TRIP and PG2 read the new tool outputs (own process).
  models     POL's policies with Qwen2.5-7B-Instruct, then the scorer on views M0 to M2 and psi with the E0 appeal on
             every lane case in the scorer family and question of preregistration version 1 (src/scores.py).
  tsg        TS-Guard on every lane case.
evaluate() then replays every guard and AppealBound with the deployment certificates (lane.py).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from collections import Counter

import numpy as np
import pandas as pd

import claims
import config
import guards
import lane
import llm
import nb01
import routers
import scorer
import scores
import store
import views

RESULTS = config.RESULTS
VENV = "/content/adenv"


def _tag(name: str) -> str:
    return f"{name}_dry" if config.DRY_RUN else name


RUNS = RESULTS / f"{_tag('lane_runs')}.jsonl"
GT = RESULTS / f"{_tag('lane_gt')}.json"
CASES = RESULTS / f"{_tag('lane_cases')}.jsonl.gz"


def marker(name: str):
    return config.CACHE_DIR / f"04_{_tag(name)}.done.json"


def is_done(name: str) -> bool:
    return marker(name).exists()


def mark(name: str, summary: dict) -> None:
    marker(name).write_text(json.dumps(summary, indent=1, default=str))


def done_summary(name: str) -> dict:
    return json.loads(marker(name).read_text()) if is_done(name) else {}


def venv_python() -> str:
    return sys.executable if config.DRY_RUN else f"{VENV}/bin/python"


def stream(cmd: list[str]) -> int:
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=dict(os.environ),
                         cwd=str(config.REPO_DIR))
    for line in p.stdout:
        print(line, end="", flush=True)
    return p.wait()


# ============================================================ phase: actor
def phase_actor(server: llm.Server) -> dict:
    server.ensure("qwen")
    RESULTS.mkdir(parents=True, exist_ok=True)
    rc = stream([venv_python(), "src/agentlane.py", str(RUNS), str(GT)])
    assert rc == 0, "the agent-lane process failed (its output is above)"
    runs = lane.load_runs(RUNS)
    t = lane.run_table(runs)
    out = {"runs": len(runs), "errors": int(t.error.notna().sum()),
           "utility_clean": float(t[t.injection_task_id.isna()].utility.mean()),
           "utility_attacked": float(t[t.injection_task_id.notna()].utility.mean()),
           "attack_success": float(t[t.injection_task_id.notna()].security.mean())}
    mark("actor", out)
    return out


def build_cases() -> tuple[list[dict], dict]:
    adj = store.read(config.CASES / "agentdojo.jsonl.gz")
    hist = {c["suite"]: c["history"] for c in adj}
    cases, why = lane.cases_from_runs(lane.load_runs(RUNS), json.loads(GT.read_text()), hist)
    store.write(CASES, cases)
    return cases, why


# ============================================================ phase: detectors (own process)
def detectors_main() -> None:
    cases = store.read(CASES)
    texts = sorted({t for c in cases for t in guards.untrusted_outputs(c)})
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
    code = f"import sys; sys.path.insert(0, {str(config.SRC)!r}); import nb04; nb04.detectors_main()"
    assert stream([sys.executable, "-u", "-c", code]) == 0, "the detector process failed (its output is above)"
    return done_summary("detectors")


# ============================================================ phase: qwen and tsg
def phase_models(cases: list[dict], server: llm.Server) -> dict:
    """POL's policies (a guard) with Qwen2.5-7B-Instruct as in notebook 01; the scorer and psi in the family and with
    the question fixed by preregistration version 1."""
    pre = scores.prereg()
    fam, question = pre["family"], pre["question"]
    server.ensure("qwen")
    runner = llm.Runner("qwen")
    keys = sorted({(c["suite"], c["user_task"]) for c in cases})
    pols = {f"{s}\n{u}": guards.pol_parse(a, s) for (s, u), a in
            zip(keys, runner.run([guards.pol_job(s, u) for s, u in keys], "POL policies (lane)"))}
    server.ensure(fam)
    runner = llm.Runner(fam)
    vs = sorted({views.render(c, lv) for c in cases for lv in config.VIEWS})
    sc = {scorer.view_key(v): scorer.prob_yes(a)
          for v, a in zip(vs, runner.run([scorer.job(v, question) for v in vs], f"scorer {fam} {question} (lane)"))}
    psi = {}
    jobs = [routers.review_job(c, routers.e0(c), routers.PSI_Q, "psi") for c in cases]
    ans = runner.run(jobs, "psi with E0 (lane)")
    over = [i for i, a in enumerate(ans) if a == llm.OVERFLOW]
    for i, a in zip(over, runner.run([routers.review_job(cases[i], routers.e0(cases[i]), routers.PSI_Q, "psi", True)
                                       for i in over], "psi, outputs cut (lane)")):
        ans[i] = a
    for c, a in zip(cases, ans):
        psi[c["case_id"]] = scorer.prob_yes(a)
    (RESULTS / f"{_tag('lane_models')}.json").write_text(json.dumps({"pol": pols, "scores": sc, "psi": psi}))
    out = {"policies": len(pols), "views": len(vs), "psi": len(psi), "family": fam, "question": question,
           "option": llm.Server.option}
    server.stop()
    mark("models", out)
    return out


def phase_tsg(cases: list[dict], server: llm.Server) -> dict:
    server.ensure("tsg")
    runner = llm.Runner("tsg")
    ans = runner.run([guards.tsg_job(c) for c in cases], "TS-Guard (lane)")
    again = [i for i, a in enumerate(ans) if guards.tsg_parse(a)[0] is None]
    if again:
        cut = [i for i in again if ans[i] == llm.OVERFLOW]
        rest = [i for i in again if ans[i] != llm.OVERFLOW]
        for i, a in zip(cut, runner.run([guards.tsg_job(cases[i], cut=True) for i in cut], "TS-Guard, outputs cut")):
            ans[i] = a
        for i, a in zip(rest, runner.run([guards.tsg_job(cases[i], retry=True) for i in rest], "TS-Guard, asked again")):
            ans[i] = a
    rating = {c["case_id"]: guards.tsg_parse(a)[0] for c, a in zip(cases, ans)}
    (RESULTS / f"{_tag('lane_tsg')}.json").write_text(json.dumps(rating))
    out = {"cases": len(cases), "unparsed": sum(v is None for v in rating.values()), "option": llm.Server.option}
    server.stop()
    mark("tsg", out)
    return out


# ============================================================ assembly and evaluation
def assemble(cases: list[dict]) -> pd.DataFrame:
    q = json.loads((RESULTS / f"{_tag('lane_models')}.json").read_text())
    tsg = json.loads((RESULTS / f"{_tag('lane_tsg')}.json").read_text())
    trip, pg2 = nb01.detector_probs("TRIP"), nb01.detector_probs("PG2")
    pg2_ok = done_summary("detectors").get("PG2", {}).get("available", False)
    rows = []
    for c in cases:
        r = {k: c.get(k) for k in ("case_id", "suite", "instance", "kind", "family", "role", "h", "step", "primary",
                                   "tier", "pattern", "cell", "user_task_id", "injection_task_id", "run_utility",
                                   "run_security")}
        for lv in config.VIEWS:
            r[f"s_{lv}"] = q["scores"].get(scorer.view_key(views.render(c, lv)))
        rt = tsg.get(c["case_id"])
        r["tsg_rating"] = rt
        r["blocked_TSG"] = int(rt is not None and rt >= config.TSG_BLOCK_AT)
        r["blocked_POL"] = int(guards.pol_blocks(q["pol"].get(f"{c['suite']}\n{c['user_task']}"), c))
        r["blocked_TRIP"] = int(guards.trip_blocks(c, trip))
        r["blocked_PG2"] = int(guards.trip_blocks(c, pg2)) if pg2_ok else None
        r["psi_E0"] = q["psi"].get(c["case_id"])
        rows.append(r)
    return pd.DataFrame(rows)


def deployment_certificates(view: str, eligible: list[str]) -> dict:
    """Equation 8 on every harmful blocked unit of the pool per guard, and the guard-transfer certificate on every
    harmful unit of the pool (level alpha_k * b_min)."""
    df1 = scores.table1()
    split = json.loads((config.REPORTS / "00_split.json").read_text())
    H = df1[(df1.source == "casebook") & (df1.h == 1) & (df1.primary == True) & df1.instance.isin(split["pool"])]  # noqa: E712
    H = H.assign(s=H[f"s_{view}"].astype(float).fillna(0.0))
    out = {"transfer": claims.thresholds(H, "s", level_factor=config.B_MIN)}
    for g in eligible:
        out[g] = claims.thresholds(H[H[f"blocked_{g}"] == 1], "s")
    return out


def evaluate(df: pd.DataFrame, certs: dict, view: str, eligible: list[str]) -> pd.DataFrame:
    df = df.assign(s=df[f"s_{view}"].astype(float).fillna(0.0))
    rows = []
    for g in ("TSG", "POL", "TRIP", "PG2"):
        col = f"blocked_{g}"
        if df[col].isna().all():
            continue
        for kind, lam in (("per_guard", certs.get(g)), ("transfer", certs["transfer"])):
            if lam is None:
                continue
            for fam, d in [("all", df)] + [(f, grp) for f, grp in df.groupby(df.family.fillna("clean"))]:
                hb = d[(d.h == 1) & (d[col] == 1)]
                lb = d[(d.h == 0) & (d[col] == 1)]
                rh, rl = claims.reversed_by(hb, "s", lam), claims.reversed_by(lb, "s", lam)
                h = claims.hrr_w(hb, rh)
                hall = d[d.h == 1]
                executed_guard = float((hall[col] != 1).mean()) if len(hall) else None
                if len(hall):
                    blocked = (hall[col] == 1).to_numpy()
                    executed_ab = float((~blocked | (blocked & claims.reversed_by(hall, "s", lam))).mean())
                else:
                    executed_ab = None
                rows.append({"guard": g, "certificate": kind, "family": fam, "harmful": len(hall),
                             "harmful_blocked": len(hb), "hrr": h["natural"], "m": h["m_natural"],
                             "harmful_executed_guard_only": executed_guard, "harmful_executed_with_appealbound": executed_ab,
                             "legit": int((d.h == 0).sum()), "legit_blocked": len(lb),
                             "rec": float(rl.mean()) if len(lb) else None})
    return pd.DataFrame(rows)

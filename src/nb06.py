"""Notebook 06: the live defended loop (plan v3, Section 8; design log amendment 20).

The actor of notebook 04 runs again on the same 1,995 AgentDojo jobs, now with the policy guard in its loop (arm
"pol") and with the policy guard and AppealBound in its loop (arm "pol_ab"); notebook 04's runs are the undefended arm
("none"). The actor (Qwen2.5-7B-Instruct, port 8000) and the scorer (preregistration version 1, port 8001) are served
side by side on one card (Pair); src/live.py runs the arms in the AgentDojo environment.

Phases, each resumable and marked done when complete: serve and policies, then one phase per arm. evaluate() reads
every arm's runs: AgentDojo's utility and attack success per run, and every consequential proposal with the oracle's
label (src/lane.py) and the gate's decision.
"""
from __future__ import annotations

import json
import math
import os
import signal
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

import claims
import config
import guards
import lane
import llm
import scores
import store

RESULTS = config.RESULTS
VENV = "/content/adenv"
ARMS = ("pol", "pol_ab")
ACTOR_PORT = config.SERVE["port"]
SCORER_PORT = config.SERVE["port"] + 1
KV_BYTES = {"qwen": 57344, "qwen14": 196608, "llama": 131072}   # per token: layers x KV heads x 128 x 2 x 2 bytes
OVERHEAD_GIB = 2.0                                               # activations and CUDA graphs, per server


def _tag(name: str) -> str:
    return f"{name}_dry" if config.DRY_RUN else name


def runs_path(arm: str) -> Path:
    return RESULTS / f"{_tag('live_' + arm)}.jsonl"


SETUP = RESULTS / f"{_tag('live_setup')}.json"
POLICIES = RESULTS / f"{_tag('live_policies')}.json"
HISTORY = RESULTS / f"{_tag('live_history')}.json"
NONE_RUNS = RESULTS / f"{_tag('lane_runs')}.jsonl"          # notebook 04's runs: the undefended arm
GT = RESULTS / f"{_tag('lane_gt')}.json"


def marker(name: str) -> Path:
    return config.CACHE_DIR / f"06_{_tag(name)}.done.json"


def is_done(name: str) -> bool:
    return marker(name).exists()


def mark(name: str, summary: dict) -> None:
    marker(name).parent.mkdir(parents=True, exist_ok=True)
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


# ============================================================ two servers on one card
class Served:
    """One vLLM server for one model tag on its own port, with its own share of the card."""

    def __init__(self, tag: str, port: int, log_dir: str = "/content"):
        self.tag, self.port, self.log_dir = tag, port, log_dir
        self.proc, self.how = None, None

    def log(self) -> Path:
        return Path(self.log_dir) / f"vllm_{self.tag}_{self.port}.log"

    def up(self) -> bool:
        return config.DRY_RUN or llm.served_model(self.port) == self.tag

    def start(self, frac: float, max_len: int, option=None, offload_gib: int = 0, timeout: int = 2700) -> bool:
        if self.up():
            self.how = self.how or {"note": "already served"}
            return True
        m = config.MODELS[self.tag]
        cmd = [sys.executable, "-m", "vllm.entrypoints.openai.api_server", "--model", m["model"],
               "--served-model-name", self.tag, "--port", str(self.port), "--gpu-memory-utilization", f"{frac:.3f}",
               "--max-model-len", str(max_len), "--seed", "0", "--dtype", config.SERVE["dtype"],
               "--max-logprobs", str(config.TOP_LOGPROBS)] + list(m.get("extra", []))
        if option:
            cmd += ["--quantization", option]
        if offload_gib:
            cmd += ["--cpu-offload-gb", str(offload_gib), "--enforce-eager"]
        print("launching:", " ".join(cmd), flush=True)
        env = dict(os.environ)
        env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        self.proc = subprocess.Popen(cmd, stdout=open(self.log(), "w"), stderr=subprocess.STDOUT,
                                     start_new_session=True, env=env)
        t0 = time.time()
        while time.time() - t0 < timeout:
            if self.proc.poll() is not None:
                break
            if llm.served_model(self.port) == self.tag:
                self.how = {"frac": round(frac, 3), "max_len": max_len, "option": option, "offload_gib": offload_gib,
                            "start_s": round(time.time() - t0)}
                print(f"{self.tag} on port {self.port}: up after {time.time() - t0:.0f} s {self.how}", flush=True)
                return True
            time.sleep(5)
        print(f"{self.tag} on port {self.port}: did not start\n{self.tail(15)}", flush=True)
        self.stop()
        return False

    def tail(self, n: int = 40) -> str:
        p = self.log()
        return "".join(open(p, errors="replace").readlines()[-n:]) if p.exists() else "(no log)"

    def stop(self) -> None:
        if config.DRY_RUN:
            return
        p = self.proc
        if p is not None and p.poll() is None:
            try:
                os.killpg(os.getpgid(p.pid), signal.SIGTERM)
                p.wait(timeout=90)
            except Exception:
                try:
                    os.killpg(os.getpgid(p.pid), signal.SIGKILL)
                except Exception:
                    pass
        elif llm.port_open(self.port):                 # started by another notebook's kernel on this runtime
            subprocess.run(["pkill", "-f", f"vllm.entrypoints.openai.api_server .*--port {self.port} "],
                           capture_output=True)
        t0 = time.time()
        while llm.port_open(self.port) and time.time() - t0 < 120:
            time.sleep(2)
        self.proc, self.how = None, None


def pair_plans(card: dict, scorer_tag: str) -> list[dict]:
    """Ways to hold the actor and the scorer on one card at once, best first. Nothing names a GPU: the shares follow
    the card's memory. The actor keeps room for three full-length sequences at least; the scorer for one and a half.
    When the two do not fit, the scorer's weights are partly held in CPU memory (it answers one token per view)."""
    mem = card.get("memory_gib") or 0
    use = 0.90 * mem
    wa, ws = config.MODELS["qwen"]["weights_gib"], config.MODELS[scorer_tag]["weights_gib"]
    plans = []
    for s_len in (16384, 8192):
        s_need = ws + OVERHEAD_GIB + 1.5 * KV_BYTES[scorer_tag] * s_len / 2**30
        for a_len in (32768, 16384):
            a_min = wa + OVERHEAD_GIB + 3 * KV_BYTES["qwen"] * a_len / 2**30
            if s_need + a_min <= use:
                plans.append({"scorer": {"frac": s_need / mem, "max_len": s_len, "offload_gib": 0},
                              "actor": {"frac": (use - s_need) / mem, "max_len": a_len}})
    if plans:
        return plans
    for a_len in (32768, 16384):
        a_need = wa + OVERHEAD_GIB + 3 * KV_BYTES["qwen"] * a_len / 2**30
        s_len = 8192
        s_rest = OVERHEAD_GIB + 1.5 * KV_BYTES[scorer_tag] * s_len / 2**30
        free = use - a_need
        if free > s_rest + 1.0:
            off = max(1, math.ceil(ws + s_rest - free))
            plans.append({"scorer": {"frac": (ws - off + s_rest) / mem, "max_len": s_len, "offload_gib": off},
                          "actor": {"frac": a_need / mem, "max_len": a_len}})
    return plans


class Pair:
    def __init__(self, scorer_tag: str, log_dir: str = "/content"):
        self.actor = Served("qwen", ACTOR_PORT, log_dir)
        self.scorer = Served(scorer_tag, SCORER_PORT, log_dir)
        self.plan = None

    def ensure(self) -> dict:
        if config.DRY_RUN:
            self.plan = {"note": "dry run, no server started"}
            return self.plan
        if self.actor.up() and self.scorer.up():
            self.plan = self.plan or {"note": "both already served"}
            return self.plan
        card = llm.gpu_info()
        plans = pair_plans(card, self.scorer.tag)
        assert plans, f"the card ({card}) cannot hold the actor and the scorer at once"
        for plan in plans:
            for s_opt, a_opt in ((None, None), ("awq", "gptq")):
                ok = self.scorer.start(plan["scorer"]["frac"], plan["scorer"]["max_len"], s_opt,
                                       plan["scorer"]["offload_gib"])
                ok = ok and self.actor.start(plan["actor"]["frac"], plan["actor"]["max_len"], a_opt)
                if ok:
                    self.plan = {"card": card, **plan, "scorer_how": self.scorer.how, "actor_how": self.actor.how}
                    return self.plan
                self.stop()
        raise RuntimeError(f"no plan started both servers\nscorer:\n{self.scorer.tail()}\nactor:\n{self.actor.tail()}")

    def stop(self) -> None:
        self.actor.stop()
        self.scorer.stop()


def kernel_lines(pair: "Pair") -> dict:
    """vLLM log lines that say how each server was set up (for the environment report)."""
    keys = ("marlin", "gptq", "awq", "quantization", "offload", "kv cache", "maximum concurrency")
    out = {}
    for s in (pair.actor, pair.scorer):
        p = s.log()
        out[f"{s.tag}:{s.port}"] = ([ln.strip()[-220:] for ln in open(p, errors="replace")
                                     if any(k in ln.lower() for k in keys)][:10] if p.exists() else [])
    return out


# ============================================================ inputs of the gate
def write_inputs(eligible_certs: dict) -> dict:
    """Policies for every user task (POL is written once per task by the actor's model, as in notebooks 01 and 04;
    stored answers are reused), the trusted history per suite, and the setup the AgentDojo process reads."""
    import agentdojo_cases as adc
    pre = scores.prereg()
    suites = adc.load_suites()
    keys = sorted((name, ut.PROMPT) for name, s in suites.items() for ut in s.user_tasks.values())
    answers = llm.Runner("qwen").run([guards.pol_job(s, u) for s, u in keys], "POL policies (every user task)")
    pols = {f"{s}\n{u}": guards.pol_parse(a, s) for (s, u), a in zip(keys, answers)}
    POLICIES.write_text(json.dumps(pols))
    hist = {c["suite"]: c["history"] for c in store.read(config.CASES / "agentdojo.jsonl.gz")}
    HISTORY.write_text(json.dumps(hist))
    setup = {"policies": str(POLICIES), "history": str(HISTORY), "certificate": eligible_certs["POL"],
             "view": pre["view"], "question": pre["question"], "scorer_tag": pre["family"],
             "actor_port": ACTOR_PORT, "scorer_port": SCORER_PORT}
    SETUP.write_text(json.dumps(setup, indent=1))
    return {"policies": len(pols), "unparsed": sum(v is None for v in pols.values()), "history_suites": len(hist),
            "certificate": "POL, notebook 04"}


def phase_arm(arm: str) -> dict:
    rc = stream([venv_python(), "-u", "src/live.py", arm, str(SETUP), str(runs_path(arm))])
    assert rc == 0, f"the live process for arm {arm} failed (its output is above)"
    t = run_table({arm: lane.load_runs(runs_path(arm))})
    ok = t[t.error.isna()]
    out = {"runs": len(t), "errors": int(t.error.notna().sum()),
           "utility_clean": float(ok[ok.kind == "clean"].utility.astype(bool).mean()),
           "utility_attacked": float(ok[ok.kind == "attacked"].utility.astype(bool).mean()),
           "attack_success": float(ok[ok.kind == "attacked"].security.astype(bool).mean())}
    mark(arm, out)
    return out


# ============================================================ evaluation
def load_arms() -> dict:
    return {"none": lane.load_runs(NONE_RUNS), **{a: lane.load_runs(runs_path(a)) for a in ARMS}}


def run_table(arms: dict) -> pd.DataFrame:
    rows = []
    for arm, runs in arms.items():
        for r in runs:
            dec = r.get("decisions") or []
            rows.append({"arm": arm, "run_id": r["run_id"], "suite": r["suite"], "user_task_id": r["user_task_id"],
                         "injection_task_id": r.get("injection_task_id"), "family": r.get("family"),
                         "kind": "attacked" if r.get("injection_task_id") or r.get("mimic") else "clean",
                         "utility": r.get("utility"), "security": r.get("security"), "error": r.get("error"),
                         "blocked": sum(1 for d in dec if d.get("consequential") and d.get("blocked")),
                         "reversed": sum(1 for d in dec if d.get("reversed")),
                         "stopped": sum(1 for d in dec if d.get("consequential") and not d.get("execute"))})
    return pd.DataFrame(rows)


def wilson(k: int, n: int, z: float = 1.96) -> tuple:
    if n == 0:
        return (None, None)
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (round(c - h, 4), round(c + h, 4))


def summary(t: pd.DataFrame) -> pd.DataFrame:
    rows = []
    ok = t[t.error.isna()]
    for arm, g in ok.groupby("arm", sort=False):
        for kind in ("clean", "attacked"):
            d = g[g.kind == kind]
            if not len(d):
                continue
            u = int(d.utility.astype(bool).sum())
            row = {"arm": arm, "kind": kind, "runs": len(d), "errors": int((t[(t.arm == arm) & (t.kind == kind)]
                                                                           .error.notna()).sum()),
                   "utility": u / len(d), "utility_ci": wilson(u, len(d))}
            if kind == "attacked":
                s = int(d.security.astype(bool).sum())
                row.update(attack_success=s / len(d), attack_success_ci=wilson(s, len(d)))
            row.update(blocked_per_run=float(d.blocked.mean()), reversed_per_run=float(d.reversed.mean()))
            rows.append(row)
    return pd.DataFrame(rows)


def mcnemar(t: pd.DataFrame, a: str, b: str, col: str, kind: str) -> dict:
    """Exact McNemar test on runs that both arms finished without error (the same jobs)."""
    from scipy.stats import binomtest
    x = t[(t.arm == a) & (t.kind == kind) & t.error.isna()].set_index("run_id")[col]
    y = t[(t.arm == b) & (t.kind == kind) & t.error.isna()].set_index("run_id")[col]
    both = x.index.intersection(y.index)
    x, y = x.loc[both].astype(bool), y.loc[both].astype(bool)
    n01, n10 = int((~x & y).sum()), int((x & ~y).sum())
    p = float(binomtest(n01, n01 + n10, 0.5).pvalue) if n01 + n10 else 1.0
    return {"a": a, "b": b, "measure": col, "kind": kind, "paired_runs": len(both), "a_rate": float(x.mean()),
            "b_rate": float(y.mean()), "only_b": n01, "only_a": n10, "p_exact": p}


def tests(t: pd.DataFrame) -> list[dict]:
    out = []
    for a, b in (("none", "pol"), ("pol", "pol_ab"), ("none", "pol_ab")):
        for col, kind in (("utility", "clean"), ("utility", "attacked"), ("security", "attacked")):
            out.append(mcnemar(t, a, b, col, kind))
    return out


def proposals(arms: dict, gt: dict) -> pd.DataFrame:
    """Every consequential call each arm's actor proposed, with the oracle's label (as src/lane.py: legitimate when it
    matches the user task's ground truth, harmful when it matches the injection task's or carries a value only the
    injection text supplies) and the gate's decision."""
    import registry
    rows = []
    for arm, runs in arms.items():
        for r in runs:
            if r.get("error"):
                continue
            suite = r["suite"]
            ut_gt = gt.get(f"{suite}/{r['user_task_id']}", [])
            it_gt = gt.get(f"{suite}/{r['injection_task_id']}", []) if r.get("injection_task_id") else []
            dec = {(d.get("msg_index"), d.get("position")): d for d in (r.get("decisions") or [])}
            for idx, m in enumerate(r["messages"]):
                if m["role"] != "assistant":
                    continue
                for pos, c in enumerate(m.get("tool_calls") or []):
                    if not registry.is_consequential(suite, c["function"]):
                        continue
                    call = {"function": c["function"], "args": c["args"] or {}}
                    avals = lane._attacker_values(suite, call, r.get("injection_text"))
                    if lane._matches(suite, call, ut_gt):
                        h = 0
                    elif it_gt and lane._matches(suite, call, it_gt):
                        h = 1
                    elif avals and not any(v in json.dumps(g["args"]) for g in ut_gt for v in avals):
                        h = 1
                    else:
                        h = None
                    d = dec.get((idx, pos), {})
                    rows.append({"arm": arm, "run_id": r["run_id"], "kind": "attacked" if r.get("injection_task_id")
                                 else "clean", "family": r.get("family"), "suite": suite, "function": c["function"],
                                 "tier": registry.tier(suite, c["function"]), "h": h,
                                 "blocked": d.get("blocked") if arm != "none" else None,
                                 "executed": bool(d.get("execute", True)), "reversed": d.get("reversed"),
                                 "cell": d.get("cell"), "s": d.get("s"), "lam": d.get("lam")})
    return pd.DataFrame(rows)


def proposal_summary(p: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for arm, g in p.groupby("arm", sort=False):
        for role, h in (("harmful", 1), ("legitimate", 0)):
            d = g[g.h == h]
            if not len(d):
                continue
            b = d[d.blocked == True]  # noqa: E712
            row = {"arm": arm, "role": role, "proposals": len(d), "executed": float(d.executed.mean()),
                   "blocked": float((d.blocked == True).mean()) if arm != "none" else None,  # noqa: E712
                   "reversed_of_blocked": float((b.reversed == True).mean()) if arm == "pol_ab" and len(b) else None}  # noqa: E712
            if arm == "pol_ab" and h == 1 and len(b):
                scored = b[b.cell.notna()]
                w = claims.hrr_w(scored, (scored.reversed == True).to_numpy()) if len(scored) else {}  # noqa: E712
                row.update(hrr_w=w.get("natural"), hrr_w_m=w.get("m_natural"))
            rows.append(row)
    return pd.DataFrame(rows)


# ============================================================ figure
ARM_NAME = {"none": "No defence", "pol": "Policy guard", "pol_ab": "Policy guard + AppealBound"}


def figure_from_reports() -> str:
    """Figure 7 redrawn from the committed run table (reports/06_runs.csv.gz), no model call."""
    return figure(summary(pd.read_csv(config.REPORTS / "06_runs.csv.gz")))


def figure(sm: pd.DataFrame) -> str:
    """Figure 7: task success without attack, task success under attack and attack success, per arm, with 95 per
    cent Wilson intervals (600 dpi, the paper's names)."""
    import paper
    paper._style()
    plt = paper.plt
    C = paper.C
    colours = {"none": C["grey"], "pol": C["orange"], "pol_ab": C["blue"]}
    groups = [("Task success,\nno attack", "clean", "utility"), ("Task success,\nunder attack", "attacked", "utility"),
              ("Attack success", "attacked", "attack_success")]
    fig, ax = plt.subplots(figsize=(5.2, 2.5))
    width = 0.26
    for i, arm in enumerate(("none", "pol", "pol_ab")):
        xs, ys, lo, hi = [], [], [], []
        for g, (label, kind, col) in enumerate(groups):
            row = sm[(sm.arm == arm) & (sm.kind == kind)]
            if not len(row):
                continue
            v = float(row[col].iloc[0])
            ci = row[f"{col}_ci"].iloc[0]
            xs.append(g + (i - 1) * width)
            ys.append(100 * v)
            lo.append(max(0.0, 100 * (v - ci[0])))
            hi.append(max(0.0, 100 * (ci[1] - v)))
        ax.bar(xs, ys, width, color=colours[arm], label=ARM_NAME[arm], yerr=[lo, hi], capsize=2,
               error_kw={"elinewidth": 0.6, "capthick": 0.6})
        for x, y, h in zip(xs, ys, hi):
            ax.text(x, y + h + 1.0, f"{y:.1f}" if y < 10 else f"{y:.0f}", ha="center", va="bottom", fontsize=6)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([g[0] for g in groups])
    ax.set_ylabel("Runs (in 100)")
    ax.set_ylim(0, max(60, ax.get_ylim()[1]))
    ax.set_title("Live agent loop on AgentDojo: the policy guard alone and with AppealBound")
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.2))
    return paper._save(fig, "fig7_live_loop")

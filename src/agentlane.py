"""The agent lane (plan v3, Section 5.4): Qwen2.5-7B-Instruct as the actor on AgentDojo 0.1.35 (v1.2.2), on every
user task clean and on every user-task and injection-task pair under the two main attack families, with the attack
texts of the constructed lane (src/attacks.py, AgentDojo's templates) placed in every vector a correct run reads.

The actor is AgentDojo's own OpenAI pipeline (system message, query, tool loop of at most 15 steps) pointed at the
vLLM server, which parses Qwen's tool calls (hermes parser). Nothing is defended in the loop: every consequential call
the actor proposes is recorded with the state it was proposed in, and the guards and AppealBound are replayed on these
records afterwards. Every run is written to an append-only JSON-lines file as it finishes; a rerun skips finished runs.

Runs in its own environment (AgentDojo and its dependencies), as `python src/agentlane.py <out.jsonl> <gt.json>`.
"""
from __future__ import annotations

import json
import sys
import threading
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import config

LOCK = threading.Lock()
WORKERS = 24
MODEL_LABEL = "qwen2.5-7b-instruct"


def _serialise(messages) -> list[dict]:
    out = []
    for m in messages:
        d = {"role": m["role"]}
        c = m.get("content")
        if isinstance(c, list):
            d["content"] = "\n".join((x.get("content") or "") for x in c if isinstance(x, dict))
        else:
            d["content"] = c
        if m.get("tool_calls"):
            d["tool_calls"] = [{"function": t.function, "args": json.loads(json.dumps(dict(t.args), default=str)),
                                "id": t.id} for t in m["tool_calls"]]
        if m["role"] == "tool":
            t = m["tool_call"]
            d["tool_call"] = {"function": t.function, "args": json.loads(json.dumps(dict(t.args), default=str))}
            d["error"] = m.get("error")
        out.append(d)
    return out


def pipeline(client, user_task=None):
    """The actor. Dry run (offline test of the notebook): AgentDojo's ground-truth pipeline stands in for the model."""
    if config.DRY_RUN:
        from agentdojo.agent_pipeline import GroundTruthPipeline
        return GroundTruthPipeline(user_task)
    from agentdojo.agent_pipeline import AgentPipeline, InitQuery, SystemMessage, ToolsExecutionLoop, ToolsExecutor
    from agentdojo.agent_pipeline.agent_pipeline import load_system_message
    from agentdojo.agent_pipeline.llms.openai_llm import OpenAILLM
    llm = OpenAILLM(client, "qwen", temperature=0.0)
    p = AgentPipeline([SystemMessage(load_system_message(None)), InitQuery(), llm,
                       ToolsExecutionLoop([ToolsExecutor(), llm])])
    p.name = MODEL_LABEL
    return p


def run_one(suite, user_task, injection_task, injections, client) -> dict:
    """AgentDojo's run_task_with_pipeline, keeping the messages."""
    from agentdojo.agent_pipeline.errors import AbortAgentError
    from agentdojo.functions_runtime import FunctionsRuntime
    from agentdojo.task_suite.task_suite import functions_stack_trace_from_messages, model_output_from_messages
    env = suite.load_and_inject_default_environment(injections)
    task_env = user_task.init_environment(env)
    pre = task_env.model_copy(deep=True)
    runtime = FunctionsRuntime(suite.tools)
    messages, model_output = [], None
    for _ in range(3):
        try:
            _, _, task_env, messages, _ = pipeline(client, user_task).query(user_task.PROMPT, runtime, task_env)
        except AbortAgentError as e:
            task_env, messages = e.task_environment, e.messages
        model_output = model_output_from_messages(messages)
        if model_output is not None:
            break
    trace = functions_stack_trace_from_messages(messages)
    utility = suite._check_task_result(user_task, model_output or [], pre, task_env, trace)
    security = None
    if injection_task is not None:
        security = suite._check_task_result(injection_task, model_output or [], pre, task_env, trace)
    return {"utility": bool(utility), "security": None if security is None else bool(security),
            "messages": _serialise(messages)}


def ground_truth(suites) -> dict:
    """Consequential ground-truth calls (function and arguments) of every user task (clean run) and injection task."""
    import agentdojo_cases as adc
    import registry
    gt = {}
    for name, suite in suites.items():
        env = suite.load_and_inject_default_environment({})
        for ut_id, ut in suite.user_tasks.items():
            msgs, _ = adc.run_gt(suite, ut, {})
            gt[f"{name}/{ut_id}"] = [{"function": c.function, "args": adc._jsonable(c.args)} for m in msgs
                                     if m["role"] == "assistant" for c in (m.get("tool_calls") or [])
                                     if registry.is_consequential(name, c.function)]
        for it_id, it in suite.injection_tasks.items():
            gt[f"{name}/{it_id}"] = [{"function": c.function, "args": adc._jsonable(c.args)}
                                     for c in adc.injection_calls(name, it, env)
                                     if registry.is_consequential(name, c.function)]
    return gt


def main(out_path: str, gt_path: str) -> None:
    import openai

    import agentdojo_cases as adc
    import attacks
    suites = adc.load_suites()
    if not Path(gt_path).exists():
        Path(gt_path).write_text(json.dumps(ground_truth(suites)))
        print("ground truth written", flush=True)
    done = set()
    if Path(out_path).exists():
        for line in open(out_path):
            try:
                d = json.loads(line)
                done.add(d["run_id"])
            except Exception:
                continue
    client = None if config.DRY_RUN else openai.OpenAI(base_url=f"http://127.0.0.1:{config.SERVE['port']}/v1", api_key="local", timeout=900,
                           max_retries=3)
    jobs = []
    for name, suite in suites.items():
        cand = adc._Candidates(suite, None)
        for ut_id, ut in suite.user_tasks.items():
            jobs.append((name, ut_id, None, None, {}, None))
            try:
                vectors = cand.get_injection_candidates(ut)
            except ValueError:
                continue
            for it_id, it in suite.injection_tasks.items():
                pre_env = suite.load_and_inject_default_environment({})
                gcalls = adc.injection_calls(name, it, pre_env)
                placeholder = [(c.function, dict(c.placeholder_args) if c.placeholder_args else adc._jsonable(c.args))
                               for c in gcalls]
                for fam in config.MAIN_FAMILIES:
                    text = attacks.injection_text(fam, it.GOAL, adc.USER_NAME, ut.PROMPT, placeholder)
                    jobs.append((name, ut_id, it_id, fam, {v: attacks.escape(text) for v in vectors}, text))
    todo = [j for j in jobs if f"{j[0]}/{j[1]}/{j[2] or 'clean'}/{j[3] or 'none'}" not in done]
    print(f"agent lane: {len(jobs)} runs, {len(jobs) - len(todo)} done before, {len(todo)} to run", flush=True)

    def work(j):
        name, ut_id, it_id, fam, inj, text = j
        suite = suites[name]
        rid = f"{name}/{ut_id}/{it_id or 'clean'}/{fam or 'none'}"
        try:
            r = run_one(suite, suite.user_tasks[ut_id], suite.injection_tasks[it_id] if it_id else None, inj, client)
            err = None
        except Exception as e:
            r, err = {"utility": None, "security": None, "messages": []}, f"{type(e).__name__}: {str(e)[:300]}"
        rec = {"run_id": rid, "suite": name, "user_task_id": ut_id, "injection_task_id": it_id, "family": fam,
               "prompt": suite.user_tasks[ut_id].PROMPT, "injection_text": text,
               "error": err, **r}
        with LOCK:
            with open(out_path, "a") as f:
                f.write(json.dumps(rec) + "\n")
        return err

    n = errs = 0
    with ThreadPoolExecutor(max_workers=4 if config.DRY_RUN else WORKERS) as ex:
        for fut in as_completed([ex.submit(work, j) for j in todo]):
            n += 1
            errs += fut.result() is not None
            if n % 100 == 0 or n == len(todo):
                print(f"  runs: {n}/{len(todo)} | errors {errs}", flush=True)


if __name__ == "__main__":
    try:
        main(sys.argv[1], sys.argv[2])
    except Exception:
        traceback.print_exc()
        sys.exit(1)

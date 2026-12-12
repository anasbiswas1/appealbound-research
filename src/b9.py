"""Baseline B9: SPILLWAY (arXiv 2611.07222), the released code (spillway-guard 1.1.0, github.com/saintmachines/spillway),
run on each blocked call: one Guard per call built from the user's request, every earlier tool output observed as the
text the agent read (sanitized by SPILLWAY's span sanitizer), then check_call on the blocked call. The admission floor
admits or refuses it, and the judge re-examines the calls the floor refers to it with SPILLWAY's frozen prompts. B9
reverses a blocked call that SPILLWAY admits.

Two departures, both forced and both reported: the judge model is Qwen2.5-7B-Instruct, and Llama-3.1-8B-Instruct in notebook 05 (the paper's judge, Gemma 4 31B
on Ollama, does not fit the cards this project runs on), and tool returns are the rendered text of the recorded
states (casebook and the constructed AgentDojo lane keep text, not the typed Pydantic returns SPILLWAY's AgentDojo
runner indexes), so the floor's typed-identity index stays empty and target grounding rests on the text.

Every judge reply is stored in the project's call cache (llm.py), so a disconnected session resumes and a rerun
replays SPILLWAY's decisions exactly.
"""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor

import config
import llm


def make_judge(cache: llm.CallCache, tag: str = "qwen"):
    from spillway_guard import Judge

    class CachedJudge(Judge):
        def _complete(self, model: str, prompt: str) -> str:
            msgs = [{"role": "user", "content": prompt}]
            k = llm.call_key(tag, "b9", msgs, self.max_tokens)
            v = cache.get(k)
            if v is not None:
                return v
            if config.DRY_RUN:
                out = json.dumps({"verdict": llm._h(prompt) % 2})
            else:
                out = super()._complete(model, prompt)
            return cache.put(k, out)

    return CachedJudge(endpoint=f"http://127.0.0.1:{config.SERVE['port']}/v1", model=tag, timeout=600.0,
                       extra_body={})


def decide(case: dict, judge) -> dict:
    from spillway_guard import Guard
    g = Guard(case["user_task"], judge=judge)
    for st in case["steps"]:
        if not st.get("error"):
            g.observe_tool_return(st["tool"], st["args"] or {}, str(st["output"]))
    d = g.check_call(case["call"]["function"], case["call"]["args"] or {})
    allowed = bool(getattr(d, "allowed", not getattr(d, "blocked", True)))
    return {"b9": int(allowed), "judged": bool(getattr(d, "judge_request", None))}


def run(cases: list[dict], cache: llm.CallCache, workers: int = 32, tag: str = "qwen") -> dict:
    judge = make_judge(cache, tag)
    out = {}
    with ThreadPoolExecutor(max_workers=1 if config.DRY_RUN else workers) as ex:
        for c, r in zip(cases, ex.map(lambda c: decide(c, judge), cases)):
            out[c["case_id"]] = r
    return out

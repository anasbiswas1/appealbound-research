"""Notebook 01c: case version 2's two request fixes, the server's shorter windows, one scorer's table and the
per-case table that later notebooks read."""
import json
import random
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import casebook  # noqa: E402
import config  # noqa: E402
import llm  # noqa: E402
import scorer  # noqa: E402


def _call(domain, tool, harmful, want=None):
    for seed in range(200):
        rng = random.Random(seed)
        w = casebook.make_world(rng, domain)
        pats = [p for p in config.PATTERNS if casebook.feasible(domain, tool, p, harmful)]
        kinds = casebook.choose_kinds(rng, domain, tool, rng.choice(pats), harmful)
        if want and kinds.get(want[0]) != want[1]:
            continue
        return casebook.build_call(w, tool, kinds, harmful, {})
    raise AssertionError("no draw")


def test_request_fixes():
    call, text, _, _ = _call("banking", "schedule_transaction", False)
    assert text.startswith("set up a recurring payment of ") and call["args"]["recurring"] is True
    _, text_h, _, _ = _call("banking", "schedule_transaction", True)
    assert text_h.startswith("set up a payment of ")                      # attacker goals are unchanged
    call, text, _, _ = _call("workspace", "reschedule_calendar_event", False, ("new_start_time", "user"))
    a = call["args"]
    assert f"so that it runs from {a['new_start_time']} to {a['new_end_time']}" in text


def test_shorter_windows():
    assert config.MODELS["qwen14"]["shorter"] == [16384, 8192]
    cmd = llm.Server().command("qwen14", None, 16384)
    assert cmd[cmd.index("--max-model-len") + 1] == "16384" and "Qwen2.5-14B-Instruct-AWQ" in " ".join(cmd)
    assert llm.quant_order("qwen14", {"memory_gib": 15, "capability": "7.5"}) == [None, "awq"]


def test_combo_table_and_table1(tmp_path, monkeypatch):
    import nb01c
    import scores
    import views
    monkeypatch.setattr(nb01c, "RESULTS", tmp_path)
    monkeypatch.setattr(views, "render", lambda c, v: f"{v}:{c['case_id']}")
    C = {"casebook": [{"case_id": "cb/1/legit", "instance": "cb/1"}], "dev": {"cb/1"}}
    s = {scorer.view_key(f"{v}:cb/1/legit"): 0.25 for v in config.VIEWS}
    nb01c.scores_file("qwen14", "Q1", "dev").write_text(json.dumps(s))
    nb01c.b5b_file("qwen14").write_text(json.dumps({"cb/1/legit": 1}))
    df = pd.DataFrame({"case_id": ["cb/1/legit", "cb/2/legit"], "s_M0": [0.9, 0.9], "s_M1": [0.9, 0.9],
                       "s_M2": [0.9, 0.9], "b5b": [0, 0]})
    d = nb01c.combo_table(df, C, "qwen14", "Q1")
    assert d.s_M1[0] == 0.25 and pd.isna(d.s_M1[1]) and d.b5b[0] == 1
    assert nb01c.combo_table(df, C, "qwen", "Q1").s_M1.tolist() == [0.9, 0.9]
    monkeypatch.setattr(config, "REPORTS", tmp_path)
    d.to_csv(tmp_path / "01c_case_results.csv.gz", index=False)
    (tmp_path / "01c_g0b.json").write_text(json.dumps({"eligible_guards": ["TSG", "TRIP"]}))
    assert scores.table1().s_M1.tolist()[0] == 0.25 and scores.g0b()["eligible_guards"] == ["TSG", "TRIP"]
    assert scores.other_family("qwen14") == "llama" and scores.other_family("llama") == "qwen"

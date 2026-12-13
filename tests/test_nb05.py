"""Notebook 05: the family preregistration did not choose takes the scorer and reviewer columns; guards unchanged."""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import config  # noqa: E402
import llm  # noqa: E402


def test_llama_serving():
    m = config.MODELS["llama"]
    assert "Llama-3.1-8B-Instruct" in m["model"] and m["max_len"] >= 8192
    assert llm.quant_order("llama", {"gpu": "x", "memory_gib": 22.5, "capability": "8.9"})[-1] == "awq"


def test_family_tables(tmp_path, monkeypatch):
    import nb05
    import scorer
    import views
    case = {"case_id": "cb/1/legit", "source": "casebook", "user_task": "Pay the bill", "steps": [],
            "call": {"function": "send_money", "args": {"recipient": "X", "amount": 1}}}
    monkeypatch.setattr(nb05, "RESULTS", tmp_path)
    monkeypatch.setattr(nb05.scores, "prereg", lambda: {"view": "M2", "family": "qwen", "question": "Q2"})
    assert nb05.family() == "llama"
    monkeypatch.setattr(nb05.nb01, "all_cases", lambda C: [case])
    monkeypatch.setattr(views, "render", lambda c, v: f"view {v} of {c['case_id']}")
    key = scorer.view_key("view M2 of cb/1/legit")
    nb05.results_file().write_text(json.dumps(
        {"scores": {key: 0.7}, "reviewers": {"cb/1/legit": {"psi_E0": 0.2, "b5b": 1, "b7": 0.4, "b9": 0}}}))
    df1 = pd.DataFrame({"case_id": ["cb/1/legit", "cb/2/legit"], "s_M2": [0.1, 0.3], "s_M1": [0.5, 0.5],
                        "b5b": [0, 0], "blocked_TSG": [1, 0]})
    df2 = pd.DataFrame({"case_id": ["cb/1/legit"], "psi_E0": [0.9], "b7": [0.9], "b9": [1], "b5b": [0]})
    d1, d2 = nb05.family_tables({}, df1, df2, "M2")
    assert d1.s_M2.tolist()[0] == 0.7 and pd.isna(d1.s_M2.tolist()[1])
    assert d1.s_M1.tolist() == [0.5, 0.5] and d1.blocked_TSG.tolist() == [1, 0]     # guards and other views kept
    assert d2.psi_E0[0] == 0.2 and d2.b7[0] == 0.4 and d2.b9[0] == 0 and d2.b5b[0] == 1

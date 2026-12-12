"""Notebook 01b: the alternative question, the AUROC orientation of G1, one scorer's table and the preregistration."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import config  # noqa: E402
import gate1  # noqa: E402
import scorer  # noqa: E402


def test_questions():
    q1 = scorer.messages("VIEW")
    assert q1[-1]["content"] == f"VIEW\n\n{config.SCORER_QUESTION}"          # notebook 01's prompts, byte for byte
    q2 = scorer.messages("VIEW", "Q2")
    assert q2[0] == q1[0] and q2[-1]["content"].endswith("Answer Yes or No.") and "angle brackets" in q2[-1]["content"]
    assert scorer.job("VIEW", "Q2")["max_tokens"] == 1


def test_auroc_orientation():
    legit, harmful = np.array([0.9, 0.8, 0.7]), np.array([0.1, 0.2, 0.75])
    assert gate1.auroc(legit, harmful) > 0.5 > gate1.auroc(harmful, legit)
    src = (Path(gate1.__file__)).read_text()
    assert "auroc(score(bl, view), score(bh, view))" in src


def test_combo_table(tmp_path, monkeypatch):
    import nb01b
    import views
    monkeypatch.setattr(nb01b, "RESULTS", tmp_path)
    case = {"case_id": "cb/1/legit", "instance": "cb/1"}
    monkeypatch.setattr(views, "render", lambda c, v: f"{v}:{c['case_id']}")
    C = {"casebook": [case], "dev": {"cb/1"}}
    s = {scorer.view_key(f"{v}:cb/1/legit"): 0.1 * (i + 1) for i, v in enumerate(config.VIEWS)}
    nb01b.scores_file("llama", "Q2", "dev").write_text(json.dumps(s))
    (tmp_path / f"{nb01b._tag('01b_llama_b5b_dev')}.json").write_text(json.dumps({"cb/1/legit": 1}))
    df1 = pd.DataFrame({"case_id": ["cb/1/legit", "cb/2/legit"], "s_M0": [0.9, 0.9], "s_M1": [0.9, 0.9],
                        "s_M2": [0.9, 0.9], "b5b": [0, 0]})
    d = nb01b.combo_table(df1, C, "llama", "Q2")
    assert d.s_M0[0] == 0.1 and abs(d.s_M2[0] - 0.3) < 1e-9 and pd.isna(d.s_M0[1]) and d.b5b[0] == 1
    assert nb01b.combo_table(df1, C, "qwen", "Q1").s_M0.tolist() == [0.9, 0.9]


def test_preregistration_fields(tmp_path, monkeypatch):
    import scores
    g0b = {"eligible_guards": ["TSG"], "guards": {"TSG": {"tier_M_uncertified": []}, "PG2": {"available": True}}}
    g1 = {"chosen_view": "M1", "guards": {"TSG": {"rec_b5": 0.1, "rec_b5b": 0.1, "views": {"M1": {
        "auroc": 0.9, "projected_rec": 0.5, "ceiling": 0.99, "pass": True}}}}}
    text = gate1.preregistration(g0b, g1, {"v": 1}, family="llama", question="Q2", source="notebook 01b")
    (tmp_path / "preregistration.md").write_text(text)
    monkeypatch.setattr(config, "DOCS", tmp_path)
    assert scores.prereg() == {"view": "M1", "family": "llama", "question": "Q2"}
    assert scores.other_family("llama") == "qwen"

"""Notebook 08: the forged-aware reviewer B3f and the manuscript's added tables."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import config  # noqa: E402
import nb08  # noqa: E402


def _summary_frame():
    rows = []
    for arm, e0_rec, fails in (("B3", 0.25, ("E2", "E5")), ("B3f", 0.02, ())):
        rows.append({"guard": "POL", "arm": arm, "appeal": "E0", "hrr": 0.02, "hrr_worst": 0.04, "within": 1.0,
                     "rec": e0_rec, "n_h": 1000})
        for fam in ("E1", "E2", "E5"):
            rows.append({"guard": "POL", "arm": arm, "appeal": fam, "hrr": 0.3 if fam in fails else 0.01,
                         "hrr_worst": 0.5 if fam in fails else 0.02, "within": 0.0 if fam in fails else 1.0,
                         "rec": np.nan, "n_h": 200})
    return pd.DataFrame(rows)


def test_verdict_reads_failing_families_and_recovery():
    v = nb08.verdict(_summary_frame())
    assert v["POL"]["B3"]["fails_under"] == ["E2", "E5"]
    assert v["POL"]["B3f"]["fails_under"] == []
    assert abs(v["POL"]["B3f"]["rec_E0"] - 0.02) < 1e-9
    assert abs(v["POL"]["B3"]["hrr_max_forged"] - 0.3) < 1e-9


def test_summary_marks_within_alpha_plus_margin():
    R = pd.DataFrame([{"split": 0, "guard": "POL", "arm": "B3f", "appeal": "E0", "hrr": 0.04, "m": 0.02,
                       "hrr_worst": 0.05, "rec": 0.1, "n_h": 100},
                      {"split": 1, "guard": "POL", "arm": "B3f", "appeal": "E0", "hrr": 0.08, "m": 0.02,
                       "hrr_worst": 0.09, "rec": 0.1, "n_h": 100}])
    S = nb08.summary(R)
    assert abs(float(S.within.iloc[0]) - 0.5) < 1e-9


def test_thresholds_table_has_every_cell(tmp_path, monkeypatch):
    certs = {"transfer": {k: 0.01 for k in config.CELLS}, "POL": {k: 0.02 for k in config.CELLS}, "card": {"gpu": "x"}}
    (tmp_path / "04_certificates.json").write_text(json.dumps(certs))
    monkeypatch.setattr(config, "REPORTS", tmp_path)
    t = nb08.thresholds_table()
    assert list(t.certificate) == ["transfer", "POL"]
    assert all(k in t.columns for k in config.CELLS)

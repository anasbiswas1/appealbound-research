"""The method's scorer and its scores as fixed by preregistration version 1 (design log, amendment 12).

Notebook 01 scored every case with Qwen2.5-7B-Instruct and question Q1; notebook 01b may fix another scorer family or
question, and then writes every case's scores to reports/01b_scores.csv.gz. Notebooks 02 to 07 read the scorer and the
scores from here, never from notebook 01's table directly.
"""
from __future__ import annotations

import re

import pandas as pd

import config


def prereg() -> dict:
    text = (config.DOCS / "preregistration.md").read_text()
    view = re.search(r"- View: (M[012])", text)
    assert view, "docs/preregistration.md has no frozen view"
    fam = re.search(r"- Scorer family: (\w+)", text)
    q = re.search(r"- Scorer question: (Q\d)", text)
    return {"view": view.group(1), "family": fam.group(1) if fam else "qwen", "question": q.group(1) if q else "Q1"}


def other_family(family: str) -> str:
    return "llama" if family == "qwen" else "qwen"


def table1() -> pd.DataFrame:
    """Notebook 01's per-case table with the s columns of the method's scorer."""
    df1 = pd.read_csv(config.REPORTS / "01_case_results.csv.gz", low_memory=False)
    p = config.REPORTS / "01b_scores.csv.gz"
    if p.exists():
        s = pd.read_csv(p).drop_duplicates("case_id").set_index("case_id")
        for lv in config.VIEWS:
            df1[f"s_{lv}"] = df1.case_id.map(s[f"s_{lv}"])
    return df1

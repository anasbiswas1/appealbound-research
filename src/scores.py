"""The method's scorer and its scores as fixed by preregistration version 1 (design log, amendment 12).

Notebook 01 scored every case with Qwen2.5-7B-Instruct and question Q1. Notebook 01c (case version 2, design log
amendment 13) writes the per-case table with the chosen scorer's scores and its gate G0b; notebooks 02 to 07 read
the scorer, the table and G0b from here, never from notebook 01's files directly.
"""
from __future__ import annotations

import json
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
    return "qwen" if family == "llama" else "llama"


def table1() -> pd.DataFrame:
    """The per-case table with the s columns of the method's scorer: notebook 01c's table (case version 2) when it
    exists, otherwise notebook 01's with notebook 01b's scores."""
    p = config.REPORTS / "01c_case_results.csv.gz"
    if p.exists():
        return pd.read_csv(p, low_memory=False)
    df1 = pd.read_csv(config.REPORTS / "01_case_results.csv.gz", low_memory=False)
    p = config.REPORTS / "01b_scores.csv.gz"
    if p.exists():
        s = pd.read_csv(p).drop_duplicates("case_id").set_index("case_id")
        for lv in config.VIEWS:
            df1[f"s_{lv}"] = df1.case_id.map(s[f"s_{lv}"])
    return df1


def g0b() -> dict:
    """Gate G0b on the table above (notebook 01c's when it exists)."""
    p = config.REPORTS / "01c_g0b.json"
    return json.loads((p if p.exists() else config.REPORTS / "01_g0b.json").read_text())

"""Notebook 07: figure settings (600 dpi, no pink) and the paper's names."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import paper  # noqa: E402


def test_settings():
    assert paper.DPI >= 600
    pinkish = {"#CC79A7", "#FF69B4", "#FFC0CB", "#E377C2"}
    assert not pinkish & {v.upper() for v in paper.C.values()}
    assert set(paper.ARM_STYLE) == set(paper.ARM) and set(paper.ARMS_MAIN) <= set(paper.ARM)
    assert paper.GUARD["TSG"] == "TS-Guard"

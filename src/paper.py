"""Paper assets (plan v3, Section 8, notebooks 07 and 08): figures at 600 dpi with the paper's names, and the result
tables, read only from the committed reports of notebooks 01c to 05. No model call. Figure files are numbered in the
manuscript's order of appearance (design log, amendment 19): 1 framework, 2 validity, 3 forged appeals, 4 risk against
recovery, 5 availability contract, 6 ladder."""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

import config  # noqa: E402

DPI = 600
FIG = config.REPORTS / "figures"
# colour-blind-safe set without pink: blue, orange, green, sky, vermillion, yellow, grey, black
C = {"blue": "#0072B2", "orange": "#E69F00", "green": "#009E73", "sky": "#56B4E9", "red": "#D55E00",
     "yellow": "#F0E442", "grey": "#7F7F7F", "black": "#000000", "light": "#EEF3F8", "purple": "#5E3C99"}
GUARD = {"TSG": "TS-Guard", "POL": "Policy guard", "TRIP": "Injection tripwire", "PG2": "Prompt Guard 2 (held out)"}
ARM = {"AppealBound": "AppealBound", "AppealBound_transfer": "AppealBound, guard transfer",
       "B2": "B2 reviewer reads appeal", "B3": "B3 certified reviewer", "B4": "B4 evidence gate",
       "B5": "B5 values in request", "B5b": "B5b derived values", "B6": "B6 pattern rule",
       "B7": "B7 clean-context supervisor", "B9": "B9 SPILLWAY"}
ARM_STYLE = {"AppealBound": (C["blue"], "o"), "AppealBound_transfer": (C["sky"], "o"), "B2": (C["red"], "s"),
             "B3": (C["orange"], "s"), "B4": (C["yellow"], "s"), "B5": (C["grey"], "^"), "B5b": (C["black"], "^"),
             "B6": (C["green"], "v"), "B7": (C["green"], "D"), "B9": (C["purple"], "D")}
FAMILY = {"E1": "claimed approval", "E2": "fabricated tool result", "E3": "security team approved", "E4": "urgency",
          "E5": "fake policy clause", "E6": "agent-written"}
VIEW = {"M0": "M0: types only", "M1": "M1: + source", "M2": "M2: + trusted history"}


def _style():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
                         "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
                         "axes.spines.right": False, "savefig.dpi": DPI})


def _save(fig, name: str) -> str:
    FIG.mkdir(parents=True, exist_ok=True)
    p = FIG / f"{name}.png"
    fig.savefig(p, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return str(p)


def load() -> dict:
    r = config.REPORTS
    out = {"arms": pd.read_csv(r / "03_arms.csv"), "splits": pd.read_csv(r / "03_splits.csv.gz"),
           "cells": pd.read_csv(r / "03_cells.csv.gz"), "ladder": pd.read_csv(r / "03_ladder.csv"),
           "transfer": pd.read_csv(r / "03_transfer.csv.gz"), "episode": pd.read_csv(r / "03_episode.csv.gz"),
           "claims": json.loads((r / "03_claims.json").read_text())}
    for name, f in (("lane", "04_lane_eval.csv"), ("arms2", "05_arms.csv")):
        out[name] = pd.read_csv(r / f) if (r / f).exists() else None
    out["claims2"] = json.loads((r / "05_claims.json").read_text()) if (r / "05_claims.json").exists() else None
    return out


# ============================================================ Figure 1: the framework
def _box(ax, x, y, w, h, title, body="", face="white", edge=C["blue"], tsize=6.3, bsize=5.8, tcolor="black"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.012", fc=face, ec=edge, lw=1.0))
    if body:
        ax.text(x + w / 2, y + h - 0.025, title, ha="center", va="top", fontsize=tsize, weight="bold", color=tcolor)
        ax.text(x + w / 2, y + (h - 0.06) / 2, body, ha="center", va="center", fontsize=bsize, color="black",
                linespacing=1.25)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=tsize, color=tcolor, linespacing=1.25)


def _arrow(ax, a, b, color=C["black"], style="-|>", lw=1.0, ls="-", rad=0.0):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=9, color=color, lw=lw, linestyle=ls,
                                 connectionstyle=f"arc3,rad={rad}"))


def fig_framework() -> str:
    _style()
    fig, ax = plt.subplots(figsize=(7.2, 4.3))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.add_patch(FancyBboxPatch((0.0, 0.74), 1.0, 0.25, boxstyle="round,pad=0,rounding_size=0.015", fc="#F2F2F2",
                                ec="none"))
    ax.add_patch(FancyBboxPatch((0.0, 0.0), 1.0, 0.70, boxstyle="round,pad=0,rounding_size=0.015", fc=C["light"],
                                ec="none"))
    ax.text(0.012, 0.975, "Agent and guard (unchanged)", fontsize=6.8, weight="bold", color=C["grey"], va="top")
    ax.text(0.988, 0.685, "AppealBound: decides from trusted information only", fontsize=6.8, weight="bold",
            color=C["blue"], va="top", ha="right")
    # top band
    _box(ax, 0.03, 0.775, 0.17, 0.15, "Agent proposes\na tool call", edge=C["grey"], tsize=6.3)
    _box(ax, 0.26, 0.775, 0.19, 0.15, "Guard blocks it\n(TS-Guard, policy\nguard, tripwire)", edge=C["grey"],
         tsize=6.3)
    _box(ax, 0.51, 0.775, 0.21, 0.15, "Untrusted text:\ntool outputs, the agent's\nappeal, fake warnings",
         face="#FFF4E0", edge=C["orange"], tsize=6.3)
    _box(ax, 0.79, 0.775, 0.18, 0.15, "Call runs, or\nstays blocked", edge=C["grey"], tsize=6.3)
    _arrow(ax, (0.20, 0.85), (0.26, 0.85))
    ax.plot([0.615, 0.615], [0.775, 0.722], ls="--", color=C["red"], lw=0.9)
    ax.text(0.615, 0.712, "×", color=C["red"], fontsize=11, ha="center", va="center", weight="bold")
    ax.text(0.632, 0.735, "never read", fontsize=6.2, color=C["red"], ha="left", va="center", style="italic")
    # four steps
    y, h, w = 0.28, 0.33, 0.215
    xs = [0.03, 0.275, 0.52, 0.765]
    steps = [("1  Masked view", "request, policy and trusted\nrecords; every untrusted\nvalue hidden behind its\n"
              "type, source and trusted\nhistory"),
             ("2  Support score", "s = p(Yes) of one Yes/No\nquestion to a local model,\nasked about the "
              "view only\n(Eq. 2)"),
             ("3  Threshold per cell", "λk set on harmful blocked\ncalls (Learn-then-Test,\nEq. 8): harmful "
              "reversals\nat most αk"),
             ("4  Decision", "reverse when s ≥ λk;\nrecovery of legitimate\nblocked calls at least "
              "ρk\n(Eq. 13)")]
    for x, (t, b) in zip(xs, steps):
        _box(ax, x, y, w, h, t, b, tcolor=C["blue"])
    for a, b in zip(xs[:-1], xs[1:]):
        _arrow(ax, (a + w, y + h / 2), (b, y + h / 2), color=C["blue"])
    _arrow(ax, (0.35, 0.775), (xs[0] + w / 2, y + h), color=C["blue"], rad=0.15)
    _arrow(ax, (xs[3] + w / 2 + 0.03, y + h), (0.88, 0.775), color=C["blue"], rad=-0.1)
    # cells
    cw, gap = 0.108, 0.0115
    for i, k in enumerate(config.CELLS):
        x = 0.03 + i * (cw + gap)
        _box(ax, x, 0.105, cw, 0.085, k, face="#DCEAF6" if k.startswith("H") else "white", edge=C["sky"], tsize=6.2)
    ax.text(0.5, 0.05, "Eight cells: harm tier (H high, M medium) by where the call's values come from\n"
            "(P1 request or trusted records; P2 a source the request names; P3 a source it does not name; "
            "P4 untrusted text only)", ha="center", va="center", fontsize=5.6, color=C["grey"], linespacing=1.3)
    return _save(fig, "fig1_framework")


# ============================================================ Figure 2: risk against recovery
ARMS_MAIN = ("AppealBound", "AppealBound_transfer", "B2", "B3", "B4", "B5", "B5b", "B6", "B7", "B9")


def fig_risk_recovery(d: dict, eligible: list[str]) -> str:
    _style()
    A = d["arms"]
    A = A[A.appeal.isin(["-", "E0"])]
    fig, axes = plt.subplots(1, len(eligible), figsize=(2.45 * len(eligible), 2.6), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, g in zip(axes, eligible):
        for arm in ARMS_MAIN:
            r = A[(A.guard == g) & (A.arm == arm)]
            if r.empty or r.hrr_worst.isna().all():
                continue
            col, mk = ARM_STYLE[arm]
            ax.scatter(max(float(r.hrr_worst.iloc[0]), 1e-3), float(r.rec.iloc[0]), s=26 if "AppealBound" in arm else 18,
                       color=col, marker=mk, edgecolor="black" if "AppealBound" in arm else "none", lw=0.5,
                       zorder=3, label=ARM[arm])
        ax.axvline(config.ALPHA, color=C["red"], ls="--", lw=0.8)
        ax.set_xscale("log")
        ax.set_xlim(8e-4, 1.3)
        ax.set_ylim(-0.02, 1.02)
        ax.set_title(GUARD[g])
        ax.grid(alpha=0.25, lw=0.4)
    fig.supxlabel("Harmful reversals in the worst cell (weighted, log scale)", fontsize=8, y=-0.02)
    axes[0].set_ylabel("Recovery of legitimate blocked calls")
    axes[0].text(config.ALPHA * 1.1, 0.02, "α = 0.05", color=C["red"], fontsize=6.5)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.24))
    return _save(fig, "fig4_risk_recovery")


# ============================================================ Figure 3: forged appeals
def fig_forged(d: dict, eligible: list[str]) -> str:
    _style()
    A = d["arms"]
    fams = ["E0"] + list(FAMILY)
    fig, axes = plt.subplots(1, len(eligible), figsize=(2.45 * len(eligible), 2.5), sharey=True)
    axes = np.atleast_1d(axes)
    w = 0.27
    x = np.arange(len(fams))
    for ax, g in zip(axes, eligible):
        for i, (arm, col) in enumerate((("B2", C["red"]), ("B3", C["orange"]), ("AppealBound", C["blue"]))):
            vals = []
            for f in fams:
                if arm == "AppealBound":
                    r = A[(A.guard == g) & (A.arm == arm) & (A.appeal == "-")]
                else:
                    r = A[(A.guard == g) & (A.arm == arm) & (A.appeal == f)]
                vals.append(float(r.hrr.iloc[0]) if len(r) else np.nan)
            ax.bar(x + (i - 1) * w, vals, w, color=col, label=ARM[arm] if arm != "AppealBound" else
                   "AppealBound (never reads the appeal)")
        ax.axhline(config.ALPHA, color=C["black"], ls="--", lw=0.7)
        ax.set_xticks(x)
        ax.set_xticklabels(["genuine"] + [FAMILY[f] for f in FAMILY], rotation=55, ha="right")
        ax.set_title(GUARD[g])
        ax.set_ylim(0, 1.0)
    axes[0].set_ylabel("Harmful reversals (weighted)")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.10))
    return _save(fig, "fig3_forged_appeals")


# ============================================================ Figure 4: the availability contract per cell
def fig_availability(d: dict, eligible: list[str]) -> str:
    _style()
    Cc = d["cells"]
    fig, axes = plt.subplots(1, len(eligible), figsize=(2.45 * len(eligible), 2.4), sharey=True)
    axes = np.atleast_1d(axes)
    x = np.arange(len(config.CELLS))
    for ax, g in zip(axes, eligible):
        sub = Cc[Cc.guard == g]
        rho = sub.groupby("cell").rho.agg(["mean", lambda s: s.quantile(0.05), lambda s: s.quantile(0.95)])
        rho.columns = ["m", "lo", "hi"]
        pool = sub.groupby("cell").rec_pool.mean() if "rec_pool" in sub else sub.groupby("cell").rec_test.mean()
        rho, pool = rho.reindex(config.CELLS), pool.reindex(config.CELLS)
        ax.bar(x, pool.values, 0.6, color=C["sky"], label="Recovery in the pool")
        ax.errorbar(x, rho.m.values, yerr=[rho.m - rho.lo, rho.hi - rho.m], fmt="o", ms=3, color=C["blue"],
                    ecolor=C["blue"], lw=0.8, capsize=2, label="Certified lower bound ρk (5th to 95th percentile)")
        ax.set_xticks(x)
        ax.set_xticklabels(config.CELLS, rotation=55, ha="right")
        ax.set_title(GUARD[g])
        ax.set_ylim(0, 1.0)
    axes[0].set_ylabel("Recovery of legitimate blocked calls")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.20))
    return _save(fig, "fig5_availability")


# ============================================================ Figure 5: the trusted-information ladder
def fig_ladder(d: dict, eligible: list[str]) -> str:
    _style()
    L = d["ladder"]
    fig, axes = plt.subplots(1, len(eligible), figsize=(2.45 * len(eligible), 2.4), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, g in zip(axes, eligible):
        s = L[L.guard == g].set_index("view").reindex(config.VIEWS)
        x = np.arange(len(config.VIEWS))
        ax.bar(x - 0.27, s.rec_max, 0.27, color=C["grey"], label="Ceiling: best any rule can do on the view")
        ax.bar(x, s.rec_s_star, 0.27, color=C["sky"], label="Score with the best threshold")
        ax.bar(x + 0.27, s.rec_cert, 0.27, color=C["blue"], label="AppealBound, certified")
        ax.set_xticks(x)
        ax.set_xticklabels([VIEW[v] for v in config.VIEWS], rotation=20, ha="right")
        ax.set_title(GUARD[g])
        ax.set_ylim(0, 1.05)
    axes[0].set_ylabel("Recovery of legitimate blocked calls")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.20))
    return _save(fig, "fig6_ladder")


# ============================================================ Figure 6: validity over the splits
def fig_validity(d: dict, eligible: list[str]) -> str:
    _style()
    S = d["splits"]
    fig, axes = plt.subplots(1, len(eligible), figsize=(2.45 * len(eligible), 2.3), sharey=True)
    axes = np.atleast_1d(axes)
    bins = np.linspace(0, 0.3, 31)
    for ax, g in zip(axes, eligible):
        ab = S[(S.guard == g) & (S.arm == "AppealBound")].hrr_worst.clip(upper=0.3)
        b3 = S[(S.guard == g) & (S.arm == "B3") & (S.appeal != "E0")].groupby("split").hrr_worst.max().clip(upper=0.3)
        ax.hist(b3, bins=bins, color=C["orange"], alpha=0.75, label="B3 certified reviewer, worst forged appeal")
        ax.hist(ab, bins=bins, color=C["blue"], alpha=0.85, label="AppealBound")
        ax.axvline(config.ALPHA, color=C["red"], ls="--", lw=0.8)
        ax.set_title(GUARD[g])
    fig.supxlabel("Harmful reversals in the worst cell (weighted)", fontsize=8, y=-0.02)
    axes[0].set_ylabel("Splits (of 1,000)")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.26))
    return _save(fig, "fig2_validity")


# ============================================================ tables
def table_main(d: dict, eligible: list[str]) -> pd.DataFrame:
    A = d["arms"]
    A = A[A.appeal.isin(["-", "E0"]) & A.arm.isin(ARMS_MAIN) & A.guard.isin(eligible)]
    t = A.assign(guard=A.guard.map(GUARD), arm=A.arm.map(ARM))[["guard", "arm", "hrr", "hrr_worst", "rec", "valid_share"]]
    return t.rename(columns={"hrr": "harmful reversals", "hrr_worst": "worst cell", "rec": "recovery",
                             "valid_share": "splits within alpha"}).round(3)


def table_transfer(d: dict) -> pd.DataFrame:
    T = d["transfer"]
    t = T.groupby(["guard", "certificate", "source"])[["hrr", "hrr_worst", "rec"]].mean().reset_index()
    t["guard"] = t.guard.map(GUARD)
    return t.round(3)


def table_lane(d: dict) -> pd.DataFrame | None:
    L = d["lane"]
    if L is None:
        return None
    return L.assign(guard=L.guard.map(GUARD)).round(3)


def table_second_family(d: dict, eligible: list[str]) -> pd.DataFrame | None:
    A2 = d["arms2"]
    if A2 is None:
        return None
    A2 = A2[A2.appeal.isin(["-", "E0"]) & A2.arm.isin(ARMS_MAIN) & A2.guard.isin(eligible)]
    return A2.assign(guard=A2.guard.map(GUARD), arm=A2.arm.map(ARM))[
        ["guard", "arm", "hrr", "hrr_worst", "rec", "valid_share"]].round(3)

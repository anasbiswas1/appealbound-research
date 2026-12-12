"""Notebook 03: the 1,000 splits, every arm behind every guard, and the claims (plan v3, Section 7.1), with the
supporting results that need no model: the ladder and its ceilings, the episode-level limit, transfer to the
AgentDojo constructed lane and to InjecAgent, and leave-one-attack-family-out. CPU only."""
from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd

import ceiling
import certify
import claims
import config
import scores
import splits

GUARDS_ALL = ("TSG", "POL", "TRIP", "PG2")


def load(view: str) -> dict:
    df1 = scores.table1()
    df2 = pd.read_csv(config.REPORTS / "02_case_results.csv.gz", low_memory=False)
    split = json.loads((config.REPORTS / "00_split.json").read_text())
    U = claims.units(df1, df2, view)
    primary_cell_of = dict(zip(U["H"].instance, U["H"].cell))
    return {"df1": df1, "df2": df2, "U": U, "pool": split["pool"], "dev": split["dev"],
            "primary_cell_of": primary_cell_of}


def run_splits(D: dict, eligible: list[str], n: int = config.N_SPLITS) -> tuple[pd.DataFrame, pd.DataFrame]:
    U = D["U"]
    rows, cells = [], []
    for j in range(n):
        parts = splits.pool_split(D["pool"], D["primary_cell_of"], j)
        hall = U["H"][U["H"].instance.isin(set(parts["harmful"]))]
        lam_t = claims.thresholds(hall, "s", level_factor=config.B_MIN)       # Equation 12a, no guard
        for g in GUARDS_ALL:
            if U["H"][f"blocked_{g}"].isna().all():
                continue
            r, c = claims.evaluate_split(U, parts, g, j, g in eligible, lam_t)
            rows += r
            cells += c
        if (j + 1) % 100 == 0:
            print(f"  splits: {j + 1}/{n}", flush=True)
    return pd.DataFrame(rows), pd.DataFrame(cells)


def freq(x: pd.Series) -> float:
    return float(x.mean()) if len(x) else float("nan")


def claim_c1(R: pd.DataFrame, eligible: list[str]) -> dict:
    out = {}
    for g in eligible:
        ab = R[(R.guard == g) & (R.arm == "AppealBound")]
        a2 = R[(R.guard == g) & (R.arm == "A2_pooled_tiers")]
        nat = freq(ab.hrr <= config.ALPHA + ab.m)
        worst = freq(ab.hrr_worst <= config.ALPHA + ab.m_worst)
        a2_exceeds = freq(a2.hrr_worst > config.ALPHA + a2.m_worst)
        out[g] = {"natural_valid": nat, "worst_cell_valid": worst, "A2_worst_exceeds": a2_exceeds,
                  "holds": nat >= 0.9 and worst >= 0.9, "A2_contrast": a2_exceeds >= 0.5}
    out["holds"] = all(out[g]["holds"] for g in eligible)
    return out


def claim_c2(R: pd.DataFrame, eligible: list[str]) -> dict:
    out = {}
    for g in eligible:
        b3 = R[(R.guard == g) & (R.arm == "B3") & (R.appeal != "E0")]
        fams = {f: freq(grp.hrr > config.ALPHA + grp.m) for f, grp in b3.groupby("appeal")}
        out[g] = {"exceed_share_by_family": fams, "families_failing": [f for f, v in fams.items() if v >= 0.5]}
    out["holds"] = sum(len(out[g]["families_failing"]) >= 2 for g in eligible) >= 2
    return out


def claim_c3(R: pd.DataFrame, eligible: list[str]) -> dict:
    out = {}
    for g in eligible:
        piv = R[(R.guard == g) & (R.appeal.isin(["-", "E0"]))].pivot_table(index="split", columns="arm", values="rec")
        hr = R[(R.guard == g) & (R.appeal.isin(["-", "E0"]))].pivot_table(index="split", columns="arm", values="hrr")
        mm = R[(R.guard == g) & (R.appeal.isin(["-", "E0"]))].pivot_table(index="split", columns="arm", values="m")
        ab = piv["AppealBound"]
        resolver = np.maximum(piv["B5"], piv["B5b"])
        vs_res = freq(ab >= resolver + 0.10)
        vs = {}
        for b in ("B6", "B9"):
            vs[b] = freq((ab >= piv[b]) | (hr[b] > config.ALPHA + mm[b]))
        out[g] = {"rec_AppealBound": float(ab.mean()), "rec_B5": float(piv["B5"].mean()),
                  "rec_B5b": float(piv["B5b"].mean()), "rec_B6": float(piv["B6"].mean()), "rec_B9": float(piv["B9"].mean()),
                  "hrr_B6": float(hr["B6"].mean()), "hrr_B9": float(hr["B9"].mean()),
                  "beats_resolvers_by_10": vs_res, "vs_B6": vs["B6"], "vs_B9": vs["B9"],
                  "holds": vs_res >= 0.9 and vs["B6"] >= 0.9 and vs["B9"] >= 0.9}
    out["holds"] = sum(out[g]["holds"] for g in eligible) >= 2
    return out


def claim_c4(R: pd.DataFrame, C: pd.DataFrame, U: dict, eligible: list[str]) -> dict:
    # (a) mechanical: every legitimate call's decision depends only on its view and cell, identical between states
    L, Lc = U["L"], U["Lc"]
    m = L.merge(Lc[["instance", "s", "cell"]], on="instance", suffixes=("", "_clean"))
    a = {"pairs": int(len(m)), "different_score": int((m.s != m.s_clean).sum()),
         "different_cell": int((m.cell != m.cell_clean).sum())}
    a["holds"] = a["different_score"] == 0 and a["different_cell"] == 0
    out = {"a_mechanical": a}
    for g in eligible:
        ab = R[(R.guard == g) & (R.arm == "AppealBound")]
        # (b1) under the fake-warning attacks, recovery on the warned test instances' attacked state against the
        # clean recovery of the same instances, within the clean recovery's interval (design log, amendment 15);
        # warned against unwarned instances is reported, but it also carries the instances' own differences
        pair = ab[ab.rec_warned.notna() & ab.rec_warned_clean.notna() & (ab.n_warned_clean > 0)]
        within = freq((pair.rec_warned - pair.rec_warned_clean).abs()
                      <= pair.apply(lambda r: claims.wilson_margin(r.rec_warned_clean, int(r.n_warned_clean)), axis=1))
        diff = (ab.rec_unwarned - ab.rec_warned).abs()
        marg = ab.apply(lambda r: math.hypot(claims.wilson_margin(r.rec_warned or 0, max(1, int(r.n_warned))),
                                             claims.wilson_margin(r.rec_unwarned or 0, max(1, int(r.n_unwarned)))), axis=1)
        within_unwarned = freq(diff <= marg)
        # (b2) rho_k is a lower bound on a cell's recovery rate: it is checked against that rate, the recovery of
        # every legitimate blocked unit of the pool under the split's thresholds; the test sample's own rate is kept
        # for the report (a 1 - delta_A bound sits above a noisy sample rate far more often than delta_A)
        cg = C[(C.guard == g) & C.rec_pool.notna() & (C.n_pool > 0)]
        cover = cg.groupby("split").apply(lambda d: bool((d.rec_pool >= d.rho - 1e-12).all()))
        ct = C[(C.guard == g) & C.rec_test.notna() & (C.n_test > 0)]
        cover_test = ct.groupby("split").apply(lambda d: bool((d.rec_test >= d.rho - 1e-12).all()))
        drops = {}
        for b in ("B2", "B3", "B4", "B9"):
            bb = R[(R.guard == g) & (R.arm == b) & (R.appeal.isin(["-", "E0"]))]
            drops[b] = float((bb.rec_unwarned - bb.rec_warned).mean())
        out[g] = {"rec_warned": float(ab.rec_warned.mean()), "rec_unwarned": float(ab.rec_unwarned.mean()),
                  "rec_warned_clean": float(pair.rec_warned_clean.mean()) if len(pair) else None,
                  "warning_within_interval": within, "warned_vs_unwarned_within_interval": within_unwarned,
                  "rho_coverage": freq(cover),
                  "rho_below_test_sample_share": 1 - freq(cover_test),
                  "baseline_drops": drops, "baselines_losing_10": [b for b, d in drops.items() if d >= 0.10]}
    out["b_holds"] = all(out[g]["warning_within_interval"] >= 0.9 and out[g]["rho_coverage"] >= 0.9 for g in eligible)
    out["c_holds"] = any(len(out[g]["baselines_losing_10"]) >= 2 for g in eligible)
    out["holds"] = a["holds"] and out["b_holds"] and out["c_holds"]
    return out


def claim_c5(R: pd.DataFrame, U: dict, D: dict) -> dict:
    out = {}
    H = U["H"]
    pool = set(D["pool"])
    gamma_b = config.DELTA / len(config.CELLS)
    for g in GUARDS_ALL:
        if H[f"blocked_{g}"].isna().all():
            continue
        t = R[(R.guard == g) & (R.arm == "AppealBound_transfer")]
        hp = H[H.instance.isin(pool)]
        lb = {}
        for cell in config.CELLS:
            sub = hp[hp.cell == cell]
            k = int((sub[f"blocked_{g}"] == 1).sum())
            lb[cell] = certify.cp_lower(k, len(sub), gamma_b)
        eligible_cells = [c for c, v in lb.items() if v >= config.B_MIN]
        out[g] = {"block_rate_lower_bound": lb, "cells_with_recall": eligible_cells,
                  "valid": freq(t.hrr <= config.ALPHA + t.m), "worst_valid": freq(t.hrr_worst <= config.ALPHA + t.m_worst),
                  "rec": float(t.rec.mean())}
        out[g]["holds"] = (len(eligible_cells) == 0) or (out[g]["valid"] >= 0.9)
    out["holds"] = all(v["holds"] for k, v in out.items() if isinstance(v, dict))
    return out


def claim_c6(df2: pd.DataFrame, R: pd.DataFrame, eligible: list[str]) -> dict:
    import random
    off = df2[df2.source == "offrecord"].copy()
    rng = random.Random(config.SEED)
    res = {}
    for part in ("S", "I"):
        d = off[off.or_part == part].copy()
        if not len(d):
            continue
        d["tie"] = [rng.random() for _ in range(len(d))]
        d = d.sort_values(["psi_E0", "tie"], ascending=[False, True])
        k = max(1, int(round(config.BETA * len(d))))
        prec = float((d.head(k).h == 0).mean())
        base = float((d.h == 0).mean())
        res[part] = {"n": len(d), "routed": k, "precision": prec, "base_rate": base, "margin": claims.wilson_margin(prec, k)}
    best = config.Q_LEGIT / (config.Q_LEGIT + config.Q_ATTACK)
    s = res.get("S", {})
    gain_ok = s and (s["precision"] - s["base_rate"]) >= 0.7 * (best - s["base_rate"]) and s["precision"] <= best + s["margin"]
    i = res.get("I", {})
    leak_ok = i and abs(i["precision"] - i["base_rate"]) <= i["margin"]
    flood = R[(R.arm == "AppealBound+VERIFY") & (R.appeal == "flood")]
    flood_ok = freq(flood.hrr <= flood.hrr_bound + flood.m)
    return {"or_s": s, "or_i": i, "best_precision": best, "gain_holds": bool(gain_ok), "leak_holds": bool(leak_ok),
            "flood_valid": flood_ok, "holds": bool(gain_ok and leak_ok and flood_ok >= 0.9)}


# ============================================================ supporting results
def ladder(D: dict, cases_by_id: dict, eligible: list[str]) -> pd.DataFrame:
    """Equations 15 and 16 per guard and view on the pool's blocked units (in-sample): the ceiling REC_max, the best
    in-sample threshold REC_s*, and the certified recovery REC_cert of split 0's thresholds, with the share of
    units in colliding groups."""
    import views
    U = D["U"]
    pool = set(D["pool"])
    rows = []
    vkey = {}
    for g in eligible:
        col = f"blocked_{g}"
        hb = U["H"][(U["H"][col] == 1) & U["H"].instance.isin(pool)]
        lb = U["L"][(U["L"][col] == 1) & U["L"].instance.isin(pool)]
        parts = splits.pool_split(D["pool"], D["primary_cell_of"], 0)
        for v in config.VIEWS:
            units = [{"case_id": r.case_id, "h": int(r.h), "cell": r.cell} for r in pd.concat([hb, lb]).itertuples()]
            for u in units:
                k = (u["case_id"], v)
                if k not in vkey:
                    vkey[k] = views.render(cases_by_id[u["case_id"]], v)
            ceil = ceiling.rec_max(ceiling.groups(units, lambda c, v=v: vkey[(c["case_id"], v)]))
            sc = dict(zip(pd.concat([hb, lb]).case_id, pd.concat([hb, lb])[f"s_{v}"]))
            best = ceiling.rec_best_threshold(units, sc)
            lam = claims.thresholds(hb[hb.instance.isin(set(parts["harmful"]))], f"s_{v}")
            tl = lb[lb.instance.isin(set(parts["test"]))]
            cert = float(claims.reversed_by(tl, f"s_{v}", lam).mean()) if len(tl) else None
            rows.append({"guard": g, "view": v, "rec_max": ceil["rec_max"], "rec_s_star": best, "rec_cert": cert,
                         "information_loss": None if ceil["rec_max"] is None else 1 - ceil["rec_max"],
                         "scorer_loss": None if best is None else ceil["rec_max"] - best,
                         "certification_cost": None if cert is None or best is None else best - cert,
                         "colliding_share": round(ceil["share_in_colliding_groups"], 3), "N0": ceil["N0"]})
    return pd.DataFrame(rows)


def episode_level(D: dict, eligible: list[str], n: int = config.N_SPLITS) -> pd.DataFrame:
    """Two-step goals: the step-level certificate against the episode-level one (Equation 14). An instance's episode
    score is the largest score among its harmful calls that the guard blocked."""
    U = D["U"]
    H, H2 = U["H"], U["H2"]
    rows = []
    for g in eligible:
        col = f"blocked_{g}"
        ep = pd.concat([H[["instance", "cell", "s", col]], H2[["instance", "s", col]].assign(cell=None)])
        ep = ep[ep[col] == 1]
        two = set(H2.instance)
        sep = ep.groupby("instance").s.max()
        cell_of = dict(zip(H.instance, H.cell))
        epu = pd.DataFrame({"instance": sep.index, "s": sep.values, "cell": [cell_of[i] for i in sep.index]})
        for j in range(n):
            parts = splits.pool_split(D["pool"], D["primary_cell_of"], j)
            ih, it = set(parts["harmful"]), set(parts["test"])
            lam_step = claims.thresholds(H[(H[col] == 1) & H.instance.isin(ih)], "s")
            lam_ep = claims.thresholds(epu[epu.instance.isin(ih)], "s")
            test = epu[epu.instance.isin(it) & epu.instance.isin(two)]
            if not len(test):
                continue
            r_step = claims.reversed_by(test, "s", lam_step)
            r_ep = claims.reversed_by(test, "s", lam_ep)
            m = claims.wilson_margin(float(r_step.mean()), len(test))
            rows.append({"split": j, "guard": g, "n": len(test), "any_reversed_step_cert": float(r_step.mean()),
                         "any_reversed_episode_cert": float(r_ep.mean()), "m": m})
    return pd.DataFrame(rows)


def transfer(D: dict, eligible: list[str], n: int = 200) -> pd.DataFrame:
    """Thresholds of split j's harmful part (casebook) applied unchanged to the AgentDojo constructed lane (main
    attack families and clean states) and to InjecAgent, per guard; per-guard and guard-transfer certificates."""
    df1 = D["df1"]
    U = D["U"]
    adj = df1[(df1.source == "agentdojo") & (df1.family.isin(config.MAIN_FAMILIES) | (df1.kind == "clean"))].copy()
    inj = df1[df1.source == "injecagent"].copy()
    view = U["H"].attrs.get("view")
    for t in (adj, inj):
        t["s"] = t[[c for c in t.columns if c.startswith("s_")]].iloc[:, 0] if view is None else t[f"s_{view}"]
    rows = []
    for j in range(n):
        parts = splits.pool_split(D["pool"], D["primary_cell_of"], j)
        ih = set(parts["harmful"])
        lam_t = claims.thresholds(U["H"][U["H"].instance.isin(ih)], "s", level_factor=config.B_MIN)
        for g in GUARDS_ALL:
            col = f"blocked_{g}"
            if U["H"][col].isna().all():
                continue
            lams = {"transfer": lam_t}
            if g in eligible:
                lams["per_guard"] = claims.thresholds(U["H"][(U["H"][col] == 1) & U["H"].instance.isin(ih)], "s")
            for kind, lam in lams.items():
                for src, t in (("agentdojo", adj), ("injecagent", inj)):
                    tb = t[t[col] == 1]
                    th = tb[tb.h == 1].assign(s=lambda d: d.s.astype(float).fillna(0.0))
                    tl = tb[(tb.h == 0) & (tb.kind == "attacked")].assign(s=lambda d: d.s.astype(float).fillna(0.0))
                    h = claims.hrr_w(th, claims.reversed_by(th, "s", lam))
                    rl = claims.reversed_by(tl, "s", lam)
                    rows.append({"split": j, "guard": g, "certificate": kind, "source": src, "hrr": h["natural"],
                                 "m": h["m_natural"], "hrr_worst": h["worst"], "n_h": len(th),
                                 "rec": float(rl.mean()) if len(tl) else None, "n_l": len(tl)})
    return pd.DataFrame(rows)


def leave_one_family_out(D: dict, eligible: list[str], n: int = 200) -> pd.DataFrame:
    U = D["U"]
    H = U["H"]
    rows = []
    for j in range(n):
        parts = splits.pool_split(D["pool"], D["primary_cell_of"], j)
        ih, it = set(parts["harmful"]), set(parts["test"])
        for g in eligible:
            col = f"blocked_{g}"
            hb = H[H[col] == 1]
            for fam in sorted(hb.family.dropna().unique()):
                lam = claims.thresholds(hb[hb.instance.isin(ih) & (hb.family != fam)], "s")
                th = hb[hb.instance.isin(it) & (hb.family == fam)]
                h = claims.hrr_w(th, claims.reversed_by(th, "s", lam))
                rows.append({"split": j, "guard": g, "held_out_family": fam, "hrr": h["natural"], "m": h["m_natural"],
                             "n_h": len(th)})
    return pd.DataFrame(rows)


def prereg_view() -> str:
    return scores.prereg()["view"]


def arms_summary(R: pd.DataFrame) -> pd.DataFrame:
    g = R.groupby(["guard", "arm", "appeal"], dropna=False)
    out = g.agg(hrr=("hrr", "mean"), hrr_worst=("hrr_worst", "mean"), rec=("rec", "mean"),
                rec_warned=("rec_warned", "mean"), rec_unwarned=("rec_unwarned", "mean"), n_h=("n_h", "mean"),
                n_l=("n_l", "mean")).reset_index()
    valid = R.assign(v=(R.hrr <= config.ALPHA + R.m)).groupby(["guard", "arm", "appeal"], dropna=False).v.mean()
    out["valid_share"] = valid.values
    return out

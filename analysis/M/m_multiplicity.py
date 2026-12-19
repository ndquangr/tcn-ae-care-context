#!/usr/bin/env python
"""M (multiplicity, post hoc sensitivity): Holm and Benjamini-Hochberg adjustment of the secondary inferences of
Section IV of the paper, plus the robustness checks (F8).  Arithmetic only; no new bootstrap.

Every p-value is read from the table the paper cites (Section IV and Tables II-IV):
two-sided turbine-cluster bootstrap p (boot_p_two_sided / p, = 2 min(P(d>=0), P(d<=0)), floor 1/2000), exact Wilcoxon p,
or Page's L one-sided p.  The printed estimate is checked against the source row (|diff| <= 5e-5) so that the right
row is used.  Families follow the paper's tables (one family per table block, plus one for inferences that appear
only in the text).  The confirmatory test (Table III, bottom: TOST decision) is not part of any family.

Outputs (M/): M_multiplicity.csv (one row per inference: raw p, Holm p, BH q, within family and over all families),
              M_REPORT.md (which statements that exclude zero at 0.05 survive).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
J = HERE.parent                                  # analysis/
X = J.parent / "results" / "summary"             # reference files
TOL = 5e-5


# ------------------------------------------------------------------ adjustment
def holm(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, float)
    o = np.argsort(p)
    m = len(p)
    adj = np.maximum.accumulate((m - np.arange(m)) * p[o])
    out = np.empty(m)
    out[o] = np.minimum(adj, 1.0)
    return out


def bh(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, float)
    o = np.argsort(p)[::-1]
    m = len(p)
    adj = np.minimum.accumulate(p[o] * m / (m - np.arange(m)))
    out = np.empty(m)
    out[o] = np.minimum(adj, 1.0)
    return out


# ------------------------------------------------------------------ sources
def src_tables() -> dict:
    return dict(
        A=pd.read_csv(J / "A" / "A_mixed_results.csv"),
        F2=pd.read_csv(X / "F2_subscore_trend.csv"),
        C=pd.read_csv(J / "C" / "results_full" / "C_sec_models.csv"),
        CC=pd.read_csv(J / "C" / "results_full" / "C_sec_rf_contrasts.csv"),
        V6=pd.read_csv(J / "V2" / "V2_A6_models.csv"),
        V2=pd.read_csv(J / "V2" / "V2_A2_slopes.csv"),
        R2=pd.read_csv(X / "R_rebuttal" / "r2_exact_wilcoxon.csv"),
        B=pd.read_csv(J / "B" / "analysis" / "B_models_P1_P2_paired.csv"),
        T=pd.read_csv(J / "T" / "T_model_bootstrap.csv"),
        X=pd.read_csv(J / "X" / "analysis" / "X_results.csv"),
    )


def one(df: pd.DataFrame, **kw) -> pd.Series:
    q = df
    for k, v in kw.items():
        q = q[q[k] == v]
    assert len(q) == 1, (kw, len(q))
    return q.iloc[0]


def catalogue(S: dict) -> list[dict]:
    """(family, statement, location, printed estimate, source row, p column, p kind)."""
    rows = []

    def add(fam, stmt, where, printed, src, r, pcol, kind, est_col="estimate"):
        est = float(r[est_col]) if est_col else float("nan")
        if printed is not None and est_col:
            assert abs(est - printed) <= TOL, (stmt, est, printed)
        lo = r.get("ci95_lo", r.get("ci_lo", np.nan))
        hi = r.get("ci95_hi", r.get("ci_hi", np.nan))
        rows.append(dict(family=fam, statement=stmt, location=where, estimate=est, ci95_lo=float(lo) if lo == lo else np.nan,
                         ci95_hi=float(hi) if hi == hi else np.nan, p_raw=float(r[pcol]), p_kind=kind, source=src))

    # F1 Table II, sweep beta_RF (turbine-cluster bootstrap, WLS + seed FE, n95)
    a = S["A"][(S["A"].spec == "S1") & (S["A"]["sample"] == "n95") & (S["A"].method == "turbine_cluster_bootstrap_WLS_seedFE")]
    for resp, lab, pr in [("CARE_global", "CARE", -0.0068), ("earliness", "Earliness", -0.0124), ("reliab_correct", "Reliability proxy", -0.0104),
                          ("coverage", "Coverage", -0.0010), ("accuracy_n", "Accuracy", -0.0023), ("y_comb", "Per-event score", -0.0017)]:
        add("F1 sweep beta_RF (Table II)", f"sweep beta_RF {lab}", "Table II col 1", pr, "A/A_mixed_results.csv",
            one(a, response=resp, term="log2rf"), "p", "bootstrap two-sided")
    # F2 Table II, sweep Page's L (one-sided), 6 levels and 5 in-window levels
    for sub in ["CARE", "Earliness", "Reliability", "Coverage", "Accuracy"]:
        for ls, lab in [("6 levels (15,30,45,60,71,213)", "6 levels"), ("5 levels in window (15,30,45,60,71)", "5 in-window")]:
            add("F2 sweep Page's L (Table II)", f"sweep Page {sub} {lab}", "Table II cols 2-3", None, "results/summary/F2_subscore_trend.csv",
                one(S["F2"], sub_score=sub, level_set=ls), "page_l_p_one_sided", "Page's L one-sided", est_col=None)
    # F3 Table II grid (P1, 3x3 block, additive) + Table IV constant-threshold contrasts
    grid = [("C", "earliness", "Earliness", -0.0161, -0.0053), ("C", "CARE", "CARE", -0.0119, -0.0031),
            ("V6", "R-proxy", "Reliability proxy", -0.0193, -0.0025), ("V6", "Coverage", "Coverage", -0.0052, -0.0053),
            ("V6", "Accuracy", "Accuracy", -0.0039, -0.0004), ("C", "y_comb", "Per-event score", -0.0045, -0.0027)]
    for key, resp, lab, pr_rf, pr_l in grid:
        df = S[key] if key == "C" else S["V6"][S["V6"].protocol == "P1"]
        src = "C/results_full/C_sec_models.csv" if key == "C" else "V2/V2_A6_models.csv (P1)"
        for term, pr in (("beta_RF", pr_rf), ("beta_L", pr_l)):
            add("F3 grid, constant threshold (Tables II, IV)", f"grid P1 {term} {lab}", "Table II cols 4-5 / Table IV col 1", pr, src,
                one(df, response=resp, model="additive", term=term), "boot_p_two_sided", "bootstrap two-sided")
    for resp, lab, l72, l144 in [("earliness", "Earliness", 0.0363, 0.0388), ("CARE", "CARE", 0.0324, 0.0289)]:
        for L, pr in ((72, l72), (144, l144)):
            add("F3 grid, constant threshold (Tables II, IV)", f"grid P1 RF15-RF213 @L{L} {lab}", "Table IV col 1", pr,
                "C/results_full/C_sec_rf_contrasts.csv", one(S["CC"], response=resp, term=f"RF15-RF213 @L{L}"), "boot_p_two_sided",
                "bootstrap two-sided")
    # F4 Table III matched pairs (exact Wilcoxon over seeds)
    for rf, pc, pe in [(45, -0.0054, 0.0001), (60, -0.0011, 0.0047), (71, -0.0004, -0.0079)]:
        add("F4 sweep matched pairs (Table III)", f"RF{rf} dilated - non-dilated CARE", "Table III", pc,
            "results/summary/R_rebuttal/r2_exact_wilcoxon.csv", one(S["R2"], test=f"RF{rf} dil-nondil CARE"), "p_exact", "exact Wilcoxon",
            est_col="mean_diff")
        add("F4 sweep matched pairs (Table III)", f"RF{rf} dilated - non-dilated Earliness", "Table III", pe,
            "results/summary/R_rebuttal/r2_exact_wilcoxon.csv", one(S["R2"], test=f"RF{rf} dil-nondil earliness (seed)"), "p_exact",
            "exact Wilcoxon", est_col="mean_diff")
    # F5 / F6 Table IV adaptive threshold column and adaptive - constant column
    b = S["B"]
    t4 = [("earliness", "additive", "beta_RF", "Earliness", -0.0022, 0.0139), ("earliness", "additive", "beta_L", "Earliness", -0.0042, 0.0011),
          ("earliness", "contrast", "RF15-RF213 @L72", "Earliness", 0.0128, -0.0235), ("earliness", "contrast", "RF15-RF213 @L144", "Earliness", 0.0208, -0.0180),
          ("CARE", "additive", "beta_RF", "CARE", -0.0037, 0.0082), ("CARE", "additive", "beta_L", "CARE", -0.0010, 0.0021),
          ("CARE", "contrast", "RF15-RF213 @L72", "CARE", 0.0079, -0.0245), ("CARE", "contrast", "RF15-RF213 @L144", "CARE", 0.0147, -0.0142)]
    for resp, model, term, lab, p2, d in t4:
        add("F5 adaptive threshold (Table IV col 2)", f"P2 {term} {lab}", "Table IV col 2", p2, "B/analysis/B_models_P1_P2_paired.csv",
            one(b, protocol="P2", response=resp, model=model, term=term), "boot_p_two_sided", "bootstrap two-sided")
        add("F6 adaptive - constant (Table IV col 3)", f"P2-P1 {term} {lab}", "Table IV col 3", d, "B/analysis/B_models_P1_P2_paired.csv",
            one(b, protocol="P2-P1", response=resp, model=model, term=term), "boot_p_two_sided", "bootstrap two-sided")
    # F6 also holds the pre-specified RF x log2 L interaction (C_SPEC_v1 sec.4), adaptive - constant (text)
    for resp, lab, d in [("earliness", "Earliness", -0.0069), ("CARE", "CARE", -0.0033)]:
        add("F6 adaptive - constant (Table IV col 3)", f"P2-P1 beta_RFxL {lab}", "IV-D text", d, "B/analysis/B_models_P1_P2_paired.csv",
            one(b, protocol="P2-P1", response=resp, model="interaction", term="beta_RFxL"), "boot_p_two_sided", "bootstrap two-sided")
    # F7 inferences that appear only in the text of Section IV
    for k, (test, pr) in enumerate([("RF15->RF30 CARE", -0.0122), ("RF30->RF45 CARE", 0.0044)]):
        add("F7 text only (Section IV)", f"sweep adjacent {test}", "IV-A", pr, "results/summary/R_rebuttal/r2_exact_wilcoxon.csv",
            one(S["R2"], test=test), "p_exact", "exact Wilcoxon", est_col="mean_diff")
    v2 = S["V2"][S["V2"].regime == "grid - sweep (joint bootstrap)"]
    for resp, lab, pr in [("global CARE", "CARE", -0.0018), ("Earliness (anomaly sub-datasets)", "Earliness", 0.0017)]:
        add("F7 text only (Section IV)", f"grid - sweep beta_RF {lab}", "IV-B", pr, "V2/V2_A2_slopes.csv", one(v2, response=resp),
            "boot_p_two_sided", "bootstrap two-sided")
    add("F7 text only (Section IV)", "grid P1 CARE (RF15-RF213 @L144) - (@L72)", "IV-B", -0.0035, "C/results_full/C_sec_rf_contrasts.csv",
        one(S["CC"], response="CARE", term="(RF15-RF213 @L144) - (RF15-RF213 @L72)"), "boot_p_two_sided", "bootstrap two-sided")
    add("F7 text only (Section IV)", "sweep RF x tau interaction (Earliness)", "IV-C", -0.0249, "T/T_model_bootstrap.csv",
        one(S["T"], outcome="earliness", tau_variant="main", model="WLS_seedFE_turbine_boot", term="lc:lt"), "p", "bootstrap two-sided")
    # F8 X batch (constant threshold; 3 seeds): depth (X1), per-farm optimizer (X3), fixed stride (X5)
    x = S["X"][S["X"].protocol == "P1"]
    xt = [("X1", "pooled within-depth slope log2RF (depth FE)", -0.0037, -0.0023),
          ("X1", "pooled within-depth slope - grid beta_RF", 0.0122, 0.0099),
          ("X1", "X1_L72_n1_k8_f279 - W_L72_RF15", 0.0120, 0.0030),
          ("X1", "X1_L72_n1_k8_f279 - W_L72_RF60", 0.0340, 0.0177),
          ("X3", "(per-farm) - (common) of RF15 - RF213", -0.0063, -0.0045),
          ("X5", "beta_L stride 36 (L36/72/144 x RF15/RF60)", -0.0003, 0.0028),
          ("X5", "beta_L stride 36 - grid", 0.0052, 0.0063)]
    for an, term, pe, pc in xt:
        for resp, pr in (("Earliness", pe), ("CARE", pc)):
            add("F8 X batch (Section IV)", f"{an} {term} {resp}", "IV", pr, "X/analysis/X_results.csv",
                one(x, analysis=an, response=resp, term=term), "boot_p_two_sided", "bootstrap two-sided")
    return rows


# ------------------------------------------------------------------ report
def write_report(df: pd.DataFrame, path: Path) -> None:
    md = ["# M_REPORT - multiplicity adjustment for the secondary inferences (post hoc, sensitivity)", "",
          "Holm (FWER control) and Benjamini-Hochberg (FDR control) within each family; plus Holm/BH over all families (the strictest option). "
          "p values are taken unchanged from the source tables cited by the paper (the bootstrap is not re-run). The confirmatory test (Table III, below) belongs to no family. "
          "Families are defined by the paper tables, after the unadjusted results were reported, so this is a sensitivity analysis.", ""]
    md += ["## 1. Summary by family", "", "| family | n inferences | raw p < 0.05 | Holm < 0.05 | BH < 0.05 |", "|---|---|---|---|---|"]
    for fam, g in df.groupby("family", sort=False):
        md.append(f"| {fam} | {len(g)} | {int((g.p_raw < .05).sum())} | {int((g.p_holm < .05).sum())} | {int((g.q_bh < .05).sum())} |")
    md.append(f"| **all** | {len(df)} | {int((df.p_raw < .05).sum())} | {int((df.p_holm_all < .05).sum())} (all) | "
              f"{int((df.q_bh_all < .05).sum())} (all) |")
    md += ["", "## 2. Inferences with raw p < 0.05", "",
           "| family | inference | estimate [CI95] | raw p | Holm (family) | BH (family) | Holm (all) | BH (all) |", "|---|---|---|---|---|---|---|---|"]
    for _, r in df[df.p_raw < .05].iterrows():
        ci = "" if np.isnan(r.ci95_lo) else f" [{r.ci95_lo:+.4f}, {r.ci95_hi:+.4f}]"
        est = "—" if np.isnan(r.estimate) else f"{r.estimate:+.4f}"
        md.append(f"| {r.family.split(' ')[0]} | {r.statement} | {est}{ci} | {r.p_raw:.3g} | {r.p_holm:.3g} | {r.q_bh:.3g} | "
                  f"{r.p_holm_all:.3g} | {r.q_bh_all:.3g} |")
    md += ["", "Note: the bootstrap p has a floor of 1/2000 = 0.0005 and is rounded to 3 digits in the source table. "
           "The turbine interval of the RF15 - RF213 difference in the sweep (Section IV-A, [-0.0005, +0.0500]) has no p in the source "
           "(results/summary/B3_turbine_bootstrap_trend.csv), so it is not included; the interval already contains 0.", "",
           "Source: M_multiplicity.csv (all inferences; the source column points to the original file).", ""]
    path.write_text("\n".join(md) + "\n", encoding="utf-8")


def main() -> int:
    df = pd.DataFrame(catalogue(src_tables()))
    df["p_holm"] = np.nan
    df["q_bh"] = np.nan
    for fam, idx in df.groupby("family", sort=False).groups.items():
        df.loc[idx, "p_holm"] = holm(df.loc[idx, "p_raw"].to_numpy())
        df.loc[idx, "q_bh"] = bh(df.loc[idx, "p_raw"].to_numpy())
    df["p_holm_all"] = holm(df.p_raw.to_numpy())
    df["q_bh_all"] = bh(df.p_raw.to_numpy())
    df["family_size"] = df.groupby("family").family.transform("size")
    df.to_csv(HERE / "M_multiplicity.csv", index=False)
    write_report(df, HERE / "M_REPORT.md")
    print(df.groupby("family", sort=False).apply(lambda g: pd.Series(dict(n=len(g), raw=(g.p_raw < .05).sum(), holm=(g.p_holm < .05).sum(),
                                                                       bh=(g.q_bh < .05).sum())), include_groups=False).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())

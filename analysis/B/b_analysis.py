"""Block B analysis (ROADMAP_v1 s3 B): does the sign and size of the RF slope (and beta_L) of the W grid hold under P2?

P1 = FbetaSelector everywhere (as trained); P2 = Gueck protocol (adaptive at farms A/B, F-beta at C).
Input : B/results_full/{B_events_long,B_jobs_long,B_checks}.csv      Output: B/analysis/
Block-C code is REUSED, not re-implemented: the B event table is adapted to C's table schema and fed to
  c_common.Cube / Resp / design / batch_wls / summarize,  c_main.decide / mixed_block,
  c_secondary.cell_table  (and c_secondary.models_table / contrasts are called as independent cross-checks).
Only added here: (i) the gate P1(B) == C grid tables, (ii) bootstrap DRAWS of the models/contrasts for P1 and P2 with the SAME
resample weights (a_common.boot_weights, B=2000, seed 12345) so that P2 - P1 can be bootstrapped jointly, (iii) per-farm tables.

Stages: gate (STOP on failure, exit 1) -> main/secondary/paired -> per-farm -> mixed (descriptive, slow; --no-mixed skips)
        -> B_REPORT_tables.md (tables only, generated from the CSVs written here).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "C"))
import c_common as C            # noqa: E402
import c_main as CM             # noqa: E402
import c_secondary as CS        # noqa: E402

B_RES = HERE / "results_full"
C_RES = HERE.parent / "C" / "results_full"
OUT = HERE / "analysis"
PROTOS = ["P1", "P2"]
TOL = 1e-9
INT_COLS = ["tn", "fp", "fn", "tp", "max_criticality"]
FLOAT_COLS = ["weighted_score", "f_beta_score", "accuracy"]
STR_COLS = ["event_label", "farm"]
SUBS = ["care_score", "coverage", "accuracy", "earliness", "reliability"]
JOB_MAP = {"care_score": "global_care_score", "coverage": "global_coverage", "accuracy": "global_accuracy",
           "earliness": "global_earliness", "reliability": "global_reliability"}
SHORT = {"care_score": "CARE", "coverage": "C", "accuracy": "A", "earliness": "E", "reliability": "R"}
STAT_COLS = ("estimate", "ci90_lo", "ci90_hi", "ci95_lo", "ci95_hi", "boot_se")


# ------------------------------------------------------------------ gate
def same_float(a, b, tol):
    a, b = np.asarray(a, float), np.asarray(b, float)
    both_nan = np.isnan(a) & np.isnan(b)
    return both_nan | (np.abs(np.nan_to_num(a) - np.nan_to_num(b)) <= tol)


def gate(bev: pd.DataFrame, bjobs: pd.DataFrame) -> dict:
    """P1 rows of B_events_long vs C/results_full/grid_events.csv, and P1 job rows vs grid_jobs.csv."""
    ce = pd.read_csv(C_RES / "grid_events.csv")
    cj = pd.read_csv(C_RES / "grid_jobs.csv")
    p1 = bev[bev.protocol == "P1"].rename(columns={"cell": "config"})
    key = ["config", "seed", "event_id"]
    m = p1.merge(ce, on=key, how="outer", suffixes=("_B", "_C"), indicator=True)
    n_only_b, n_only_c = int((m["_merge"] == "left_only").sum()), int((m["_merge"] == "right_only").sum())
    mm = m[m["_merge"] == "both"]
    bad = pd.Series(False, index=mm.index)
    per_col = {}
    for c in INT_COLS:
        d = mm[f"{c}_B"].astype(np.int64) != mm[f"{c}_C"].astype(np.int64)
        per_col[c] = int(d.sum()); bad |= d
    for c in STR_COLS:
        d = mm[f"{c}_B"].astype(str) != mm[f"{c}_C"].astype(str)
        per_col[c] = int(d.sum()); bad |= d
    d = mm["anomaly_detected_B"].astype(bool) != mm["anomaly_detected_C"].astype(bool)
    per_col["anomaly_detected"] = int(d.sum()); bad |= d
    maxdiff = {}
    for c in FLOAT_COLS:
        a, b = mm[f"{c}_B"].values.astype(float), mm[f"{c}_C"].values.astype(float)
        ok = same_float(a, b, TOL)
        per_col[c] = int((~ok).sum()); bad |= pd.Series(~ok, index=mm.index)
        both = ~(np.isnan(a) | np.isnan(b))
        maxdiff[c] = float(np.abs(a[both] - b[both]).max()) if both.any() else 0.0
    mm = mm.assign(row_bad=bad.values)
    jsum = mm.groupby(["config", "seed"]).agg(n_events_matched=("event_id", "size"), n_event_rows_mismatch=("row_bad", "sum")).reset_index()
    pj = bjobs[bjobs.protocol == "P1"].rename(columns={"cell": "config"})
    jm = pj.merge(cj, on=["config", "seed"], how="outer", indicator=True, suffixes=("_B", "_C"))
    job_only_b, job_only_c = int((jm["_merge"] == "left_only").sum()), int((jm["_merge"] == "right_only").sum())
    jb = jm[jm["_merge"] == "both"]
    jdiff = {}
    for k, gk in JOB_MAP.items():
        jdiff[k] = np.abs(jb[k].values.astype(float) - jb[gk].values.astype(float))
    for f in ("A", "B", "C"):
        jdiff[f"{f}_care_score"] = np.abs(jb[f"{f}_care_score"].values.astype(float) - jb[f"care_{f}"].values.astype(float))
    for k in ("event_tp", "event_fp", "event_fn", "n_anomaly_events", "n_normal_events"):
        jdiff[k] = np.abs(jb[k].values.astype(float) - jb[f"global_{k}"].values.astype(float))
    jtab = jb[["config", "seed"]].copy()
    for k, v in jdiff.items():
        jtab[f"absdiff_{k}"] = v
    jtab = jtab.merge(jsum, on=["config", "seed"], how="outer")
    jtab.to_csv(OUT / "B_gate_vs_C_jobs.csv", index=False)
    job_max = {k: float(v.max()) for k, v in jdiff.items()}
    ints_exact = all(job_max[k] == 0 for k in ("event_tp", "event_fp", "event_fn", "n_anomaly_events", "n_normal_events"))
    floats_ok = all(job_max[k] <= TOL for k in list(JOB_MAP) + [f"{f}_care_score" for f in "ABC"])
    res = dict(n_events_B_P1=int(len(p1)), n_events_C=int(len(ce)), n_matched=int(len(mm)), only_in_B=n_only_b, only_in_C=n_only_c,
               n_event_rows_mismatch=int(bad.sum()), mismatches_per_column=per_col, max_abs_float_diff_events=maxdiff,
               n_jobs_B_P1=int(len(pj)), n_jobs_C=int(len(cj)), jobs_only_in_B=job_only_b, jobs_only_in_C=job_only_c,
               job_max_abs_diff=job_max, job_ints_exact=bool(ints_exact), job_floats_within_tol=bool(floats_ok), tol=TOL)
    res["pass"] = bool(n_only_b == 0 and n_only_c == 0 and bad.sum() == 0 and job_only_b == 0 and job_only_c == 0
                       and ints_exact and floats_ok and len(mm) == 10450)
    (OUT / "B_gate_summary.json").write_text(json.dumps(res, indent=2))
    return res


# ------------------------------------------------------------------ cubes / draws
def event_frame(bev: pd.DataFrame, proto: str) -> pd.DataFrame:
    """Adapter: B long table (one protocol) -> the schema C.make_cube expects (config, seed, event_id, ...)."""
    d = bev[bev.protocol == proto].rename(columns={"cell": "config"})
    return d[["config", "seed", "event_id", "event_label", "weighted_score", "max_criticality", "f_beta_score", "accuracy"]].copy()


class ProtoData:
    """cube11 + response matrices (point + bootstrap) per response, computed once; the 3x3 block = row subset."""

    def __init__(self, events: pd.DataFrame, seeds, W):
        self.cube11 = C.make_cube(events, seeds, C.ALL_CELLS)
        self.mask9 = np.isin(self.cube11.cell, C.BLOCK_CELLS)
        self.cube9 = self.cube11.subset(self.mask9)
        self.y = {}
        for kind in ["earliness", "y_comb", "CARE"]:
            resp = C.Resp(kind, self.cube11)
            y0, m0 = resp.ybar_m(np.ones(95))
            yb, mb = resp.ybar_m(W)
            self.y[kind] = (y0, m0, yb, mb)

    def fit(self, kind, terms):
        y0, m0, yb, mb = self.y[kind]
        k = self.mask9
        X, names = C.design(self.cube9, terms)
        return X, names, C.batch_wls(y0[:, k], m0[:, k], X)[0], C.batch_wls(yb[:, k], mb[:, k], X)

    def cell_mean(self, kind, cell):
        y0, _, yb, _ = self.y[kind]
        idx = np.where(self.cube11.cell == cell)[0]
        return y0[:, idx].mean(axis=1)[0], yb[:, idx].mean(axis=1)


def all_draws(pdt: ProtoData) -> dict:
    """{(response, model, term): (estimate, draws)}  --  same definitions as c_secondary.models_table / contrasts."""
    out = {}
    for kind in ["earliness", "y_comb", "CARE"]:
        for model, terms in [("additive", ("rf", "L")), ("interaction", ("rf", "L", "rfL"))]:
            X, names, e, d = pdt.fit(kind, terms)
            iR, iL = names.index("log2RF"), names.index("log2L")
            out[(kind, model, "beta_RF")] = (e[iR], d[:, iR])
            out[(kind, model, "beta_L")] = (e[iL], d[:, iL])
            if model == "additive":
                out[(kind, model, "beta_RF+beta_L")] = (e[iR] + e[iL], d[:, iR] + d[:, iL])
            else:
                j = names.index("log2RF:log2L")
                out[(kind, model, "beta_RFxL")] = (e[j], d[:, j])
        cs = {}
        for L in (72, 144):
            a, b = C.G.cell_name(L, "RF15"), C.G.cell_name(L, "RF213")
            (a0, ab), (b0, bb) = pdt.cell_mean(kind, a), pdt.cell_mean(kind, b)
            cs[L] = (a0 - b0, ab - bb)
            out[(kind, "contrast", f"RF15-RF213 @L{L}")] = cs[L]
        out[(kind, "contrast", "(RF15-RF213 @L144) - (RF15-RF213 @L72)")] = (cs[144][0] - cs[72][0], cs[144][1] - cs[72][1])
    return out


def draws_tables(D1: dict, D2: dict, n_seeds: int) -> pd.DataFrame:
    rows = []
    for key in D1:
        kind, model, term = key
        e1, d1 = D1[key]
        e2, d2 = D2[key]
        for proto, e, d in (("P1", e1, d1), ("P2", e2, d2), ("P2-P1", e2 - e1, d2 - d1)):   # same W -> joint bootstrap
            rows.append(dict(protocol=proto, response=kind, model=model, **C.summarize(term, e, d), n_seeds=n_seeds))
    return pd.DataFrame(rows)


def lookup(tab, proto, resp, model, term):
    q = tab[(tab.protocol == proto) & (tab.response == resp) & (tab.model == model) & (tab.term == term)]
    assert len(q) == 1, (proto, resp, model, term)
    return q.iloc[0]


def crosschecks(tab: pd.DataFrame, evs: dict, seeds, W) -> pd.DataFrame:
    """Independent cross-check: c_secondary.models_table / contrasts on each protocol's cube vs this script's draws,
    and P1 vs the numbers C wrote to C/results_full."""
    rows = []
    for proto, ev in evs.items():
        cube11 = C.make_cube(ev, seeds, C.ALL_CELLS)
        cube9 = cube11.subset(np.isin(cube11.cell, C.BLOCK_CELLS))
        for ref, nm in ((CS.models_table(cube9, W, proto), "c_secondary.models_table"), (CS.contrasts(cube11, W, proto), "c_secondary.contrasts")):
            for _, r in ref.iterrows():
                mod = r["model"] if nm.endswith("models_table") else "contrast"
                mine = lookup(tab, proto, r["response"], mod, r["term"])
                dif = max(abs(float(mine[k]) - float(r[k])) for k in STAT_COLS)
                rows.append(dict(check=f"this script vs {nm}", protocol=proto, response=r["response"], model=mod, term=r["term"], max_abs_diff=dif))
    for fn, nm in (("C_sec_models.csv", "models"), ("C_sec_rf_contrasts.csv", "contrasts")):
        for _, r in pd.read_csv(C_RES / fn).iterrows():
            mod = r["model"] if nm == "models" else "contrast"
            mine = lookup(tab, "P1", r["response"], mod, r["term"])
            dif = max(abs(float(mine[k]) - float(r[k])) for k in STAT_COLS)
            rows.append(dict(check=f"P1(B) vs C/results_full/{fn}", protocol="P1", response=r["response"], model=mod, term=r["term"], max_abs_diff=dif))
    for _, r in pd.read_csv(C_RES / "C_main_coefficients.csv").iterrows():
        mine = lookup(tab, "P1", "earliness", "additive", r["term"])
        dif = max(abs(float(mine[k]) - float(r[k])) for k in STAT_COLS)
        rows.append(dict(check="P1(B) vs C/results_full/C_main_coefficients.csv", protocol="P1", response="earliness", model="additive", term=r["term"], max_abs_diff=dif))
    return pd.DataFrame(rows)


def primary(pdata: dict, W) -> tuple[pd.DataFrame, dict, dict]:
    """C_SPEC s2-3 on each protocol's 3x3 block via c_main.decide (reuse); paired P2 - P1 with the same W."""
    rows, decs, drs = [], {}, {}
    for proto, pdt in pdata.items():
        X, names, est, draws = pdt.fit("earliness", ("rf", "L"))
        r, dec = CM.decide(draws, est, names, C.DELTA)
        for x in r:
            rows.append(dict(protocol=proto, **x, endpoint="earliness", n_boot=len(W), boot_seed=C.BOOT_SEED,
                             n_anomaly_subdatasets=int(np.nansum(~np.isnan(pdt.cube9.earliness[0]))), n_rows=len(pdt.cube9.rows)))
        decs[proto] = dec
        drs[proto] = (est, draws, names)
    names = drs["P1"][2]
    iR, iL = names.index("log2RF"), names.index("log2L")
    for nm, f in [("beta_RF", lambda a: a[..., iR]), ("beta_L", lambda a: a[..., iL]), ("beta_RF+beta_L", lambda a: a[..., iR] + a[..., iL])]:
        e1, d1 = f(drs["P1"][0]), f(drs["P1"][1])
        e2, d2 = f(drs["P2"][0]), f(drs["P2"][1])
        rows.append(dict(protocol="P2-P1", **C.summarize(nm, e2 - e1, d2 - d1), endpoint="earliness", n_boot=len(W), boot_seed=C.BOOT_SEED))
    return pd.DataFrame(rows), decs, drs


# ------------------------------------------------------------------ cells / farms
def cells_global(bjobs: pd.DataFrame):
    rows = []
    for proto in PROTOS:
        j = bjobs[bjobs.protocol == proto].rename(columns={"cell": "config"}).rename(columns=JOB_MAP)
        t = CS.cell_table(j, proto)
        t.insert(0, "protocol", proto)
        rows.append(t.drop(columns="label"))
    p1 = bjobs[bjobs.protocol == "P1"].set_index(["cell", "seed"]).sort_index()
    p2 = bjobs[bjobs.protocol == "P2"].set_index(["cell", "seed"]).sort_index()
    assert p1.index.equals(p2.index)
    drows = []
    for cell in C.ALL_CELLS:
        r = dict(cell=cell)
        for k in SUBS:
            dd = (p2[k] - p1[k]).xs(cell, level="cell")
            r[f"{k}_diff_mean"], r[f"{k}_diff_sd"] = float(dd.mean()), float(dd.std(ddof=1))
        drows.append(r)
    return pd.concat(rows, ignore_index=True), pd.DataFrame(drows)


def farm_table(bjobs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    p1 = bjobs[bjobs.protocol == "P1"].set_index(["cell", "seed"]).sort_index()
    p2 = bjobs[bjobs.protocol == "P2"].set_index(["cell", "seed"]).sort_index()
    assert p1.index.equals(p2.index)
    for cell in C.ALL_CELLS:
        for f in "ABC":
            for k in SUBS:
                col = f"{f}_{k}"
                a, b = p1[col].xs(cell, level="cell"), p2[col].xs(cell, level="cell")
                dd = b - a
                rows.append(dict(cell=cell, farm=f, metric=k, n_seeds=len(a), P1_mean=a.mean(), P1_sd=a.std(ddof=1), P2_mean=b.mean(), P2_sd=b.std(ddof=1),
                                 diff_mean=dd.mean(), diff_sd=dd.std(ddof=1), max_abs_job_diff=float(np.abs(dd).max())))
    return pd.DataFrame(rows)


def farmC_identity(bev: pd.DataFrame, farm_tab: pd.DataFrame) -> dict:
    e = bev[bev.farm == "C"]
    a = e[e.protocol == "P1"].set_index(["cell", "seed", "event_id"]).sort_index()
    b = e[e.protocol == "P2"].set_index(["cell", "seed", "event_id"]).sort_index()
    same_idx = bool(a.index.equals(b.index))
    cols_int = ["tn", "fp", "fn", "tp", "max_criticality", "n_pred_pos"]
    cols_f = ["weighted_score", "f_beta_score", "accuracy", "threshold"]
    ints_same = bool(all((a[c].values == b[c].values).all() for c in cols_int))
    nan_same = bool(all((np.isnan(a[c].values.astype(float)) == np.isnan(b[c].values.astype(float))).all() for c in cols_f))
    maxd = {c: float(np.nanmax(np.abs(a[c].values.astype(float) - b[c].values.astype(float)))) for c in cols_f}
    fc = farm_tab[farm_tab.farm == "C"]
    chk = pd.read_csv(B_RES / "B_checks.csv")
    return dict(n_farmC_event_rows_per_protocol=int(len(a)), index_identical=same_idx, count_columns_identical=ints_same,
                nan_pattern_identical=nan_same, max_abs_diff_float_columns=maxd,
                job_level_farmC_max_abs_diff_all_subscores=float(fc.max_abs_job_diff.max()),
                B_checks_n_jobs=int(len(chk)), B_checks_all_complete=bool(chk.complete.all()),
                B_checks_all_farmC_counts_identical=bool(chk.farmC_counts_identical.all()),
                B_checks_all_farmC_floats_identical=bool(chk.farmC_floats_identical.all()),
                identical=bool(same_idx and ints_same and nan_same and max(maxd.values()) == 0.0 and fc.max_abs_job_diff.max() == 0.0))


# ------------------------------------------------------------------ markdown (tables only; numbers read back from the CSVs)
def fmt(x, n=5):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:+.{n}f}"


def ci(lo, hi, n=5):
    return f"[{lo:+.{n}f}, {hi:+.{n}f}]"


def md_table(header, rows):
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + ["| " + " | ".join(map(str, r)) + " |" for r in rows]


def write_report():
    g = json.loads((OUT / "B_gate_summary.json").read_text())
    dec = json.loads((OUT / "B_main_decision.json").read_text())
    coef = pd.read_csv(OUT / "B_main_coefficients.csv")
    mod = pd.read_csv(OUT / "B_models_P1_P2_paired.csv")
    cells = pd.read_csv(OUT / "B_cells_global.csv")
    cdiff = pd.read_csv(OUT / "B_cells_global_paired_diff.csv")
    ft = pd.read_csv(OUT / "B_farm_scores.csv")
    fid = json.loads((OUT / "B_farmC_identity.json").read_text())
    xchk = pd.read_csv(OUT / "B_crosscheck_vs_C.csv")
    md = ["# B_REPORT_tables  (P1 = F-beta as trained, P2 = Gueck protocol: adaptive at farms A/B, F-beta at C)", "",
          f"Data: 11 cells x 10 seeds x 95 events (B/results_full). Bootstrap: turbine-cluster, B=2000, seed 12345, the same resample weights for P1 and P2 "
          f"(P2-P1 = joint bootstrap); Delta = {C.DELTA}. Slopes per doubling. Tables only; every number is read from the CSV/JSON named under its table.", ""]
    md += ["## T1. Gate: P1 rows of B_events_long vs C/results_full/grid_events.csv; P1 jobs vs grid_jobs.csv", ""]
    md += md_table(["item", "value"], [
        ["gate result", "PASS" if g["pass"] else "FAIL"],
        ["event rows B(P1) / C / matched", f"{g['n_events_B_P1']} / {g['n_events_C']} / {g['n_matched']}"],
        ["rows only in B / only in C", f"{g['only_in_B']} / {g['only_in_C']}"],
        ["event rows with any mismatch (ints exact, floats 1e-9)", g["n_event_rows_mismatch"]],
        ["mismatches per column", "; ".join(f"{k}={v}" for k, v in g["mismatches_per_column"].items())],
        ["max abs float diff (events)", "; ".join(f"{k}={v:.2e}" for k, v in g["max_abs_float_diff_events"].items())],
        ["jobs B(P1) / C", f"{g['n_jobs_B_P1']} / {g['n_jobs_C']}"],
        ["max abs job diff (global sub-scores, per-farm CARE)", "; ".join(f"{k}={v:.2e}" for k, v in g["job_max_abs_diff"].items() if k in SUBS or k.endswith("_care_score"))],
        ["job counts exact", g["job_ints_exact"]]])
    md += ["", "Source: B/analysis/B_gate_summary.json, B_gate_vs_C_jobs.csv.", ""]
    x = xchk.groupby("check").max_abs_diff.agg(["count", "max"]).reset_index()
    md += ["## T2. Cross-checks of this script (reused C functions; P1 vs C's result files; Resp(CARE) vs B_jobs_long)", ""]
    md += md_table(["check", "n compared", "max abs diff"], [[r["check"], int(r["count"]), f"{r['max']:.2e}"] for _, r in x.iterrows()])
    md += ["", "Source: B/analysis/B_crosscheck_vs_C.csv.", ""]

    md += ["## T3. Primary model (C_SPEC s2-3): Earliness, 3x3 block, WLS + seed FE, turbine bootstrap", ""]
    rows = []
    for term in ["beta_RF", "beta_L", "beta_RF+beta_L"]:
        r = [term]
        for p in ["P1", "P2", "P2-P1"]:
            q = coef[(coef.protocol == p) & (coef.term == term)].iloc[0]
            r += [fmt(q.estimate), ci(q.ci90_lo, q.ci90_hi), ci(q.ci95_lo, q.ci95_hi)]
        rows.append(r)
    md += md_table(["term"] + [f"{p} {k}" for p in ["P1", "P2", "P2-P1"] for k in ["est", "CI90", "CI95"]], rows)
    md += ["", "Source: B/analysis/B_main_coefficients.csv.", ""]
    md += ["## T4. Decision rule (C_SPEC s3) applied to each protocol", ""]
    rows = []
    for lab, f in [("beta_RF CI95 contains 0 (RF trend not reproduced)", lambda d: d["rf_trend_not_reproduced_ci95_contains_zero"]),
                   ("H-abs stands (CI90 beta_L within +-Delta)", lambda d: d["H_abs"]["stands"]),
                   ("H-ratio equivalence (CI90 sum within +-Delta)", lambda d: d["H_ratio"]["equivalence_ci90_within_margin"]),
                   ("H-ratio beta_RF CI95 < 0", lambda d: d["H_ratio"]["beta_RF_ci95_below_zero"]),
                   ("H-ratio stands", lambda d: d["H_ratio"]["stands"]),
                   ("rule output (mechanical)", lambda d: d["conclusion_code"]),
                   ("TOST p (boot) beta_L", lambda d: f"{d['H_abs']['tost_p']:.4f}"),
                   ("TOST p (boot) beta_RF+beta_L", lambda d: f"{d['H_ratio']['tost_p_sum']:.4f}"),
                   ("AIC(constrained log2(RF/L)) - AIC(full), MixedLM ML",
                    lambda d: f"{d['AIC_constrained_log2RF_over_L_minus_full']:+.2f}" if "AIC_constrained_log2RF_over_L_minus_full" in d else "not run")]:
        rows.append([lab, f(dec["P1"]), f(dec["P2"])])
    md += md_table(["check", "P1", "P2"], rows)
    md += ["", "Source: B/analysis/B_main_decision.json (P1 reproduces C/results_full/C_main_decision.json; see T2).", ""]
    if (OUT / "B_main_mixed.csv").exists():
        mx = pd.read_csv(OUT / "B_main_mixed.csv")
        md += ["## T5. MixedLM (REML) Wald CIs, descriptive (structure of C/c_main.py)", ""]
        md += md_table(["protocol", "term", "estimate", "CI95 (Wald)", "converged"],
                       [[r.protocol, r.term, fmt(r.estimate), ci(r.ci95_lo, r.ci95_hi), r.converged] for _, r in mx[mx.model == "MixedLM_REML_full"].iterrows()])
        md += ["", "Source: B/analysis/B_main_mixed.csv.", ""]

    def mtable(tag, title, resp_list, model, terms):
        rows = []
        for resp in resp_list:
            for term in terms:
                r = [resp, term]
                for p in ["P1", "P2", "P2-P1"]:
                    q = lookup(mod, p, resp, model, term)
                    r += [fmt(q.estimate), ci(q.ci95_lo, q.ci95_hi)]
                rows.append(r)
        return [f"## {tag}. {title}", ""] + md_table(["response", "term"] + [f"{p} {k}" for p in ["P1", "P2", "P2-P1"] for k in ["est", "CI95"]], rows) + [""]
    allr = ["earliness", "y_comb", "CARE"]
    md += mtable("T6", "Additive models (C_SPEC s4): Earliness (45 anomaly sub-datasets), combined score (95), global CARE", allr, "additive", ["beta_RF", "beta_L", "beta_RF+beta_L"])
    md += mtable("T7", "Interaction models log2(RF) x log2(L) (C_SPEC s4; descriptive)", allr, "interaction", ["beta_RF", "beta_L", "beta_RFxL"])
    md += mtable("T8", "RF15 - RF213 contrasts (C_SPEC s5a), mean over seeds", allr, "contrast",
                 ["RF15-RF213 @L72", "RF15-RF213 @L144", "(RF15-RF213 @L144) - (RF15-RF213 @L72)"])
    md += ["Source (T6-T8): B/analysis/B_models_P1_P2_paired.csv (CI90 and SE also there).", ""]

    md += ["## T9. Global score per cell: mean+-SD over 10 seeds P1 / P2 / mean paired per-seed diff (P2-P1)", ""]
    rows = []
    for cell in C.ALL_CELLS:
        r = [cell]
        for k in SUBS:
            c1 = cells[(cells.protocol == "P1") & (cells.cell == cell)].iloc[0]
            c2 = cells[(cells.protocol == "P2") & (cells.cell == cell)].iloc[0]
            d = cdiff[cdiff.cell == cell].iloc[0]
            km = SHORT[k]
            r.append(f"{c1[km+'_mean']:.4f}+-{c1[km+'_sd']:.4f} / {c2[km+'_mean']:.4f}+-{c2[km+'_sd']:.4f} / {d[k+'_diff_mean']:+.4f}")
        rows.append(r)
    md += md_table(["cell", "CARE", "Coverage", "Accuracy", "Earliness", "Reliability"], rows)
    md += ["", "Source: B/analysis/B_cells_global.csv, B_cells_global_paired_diff.csv.", ""]

    md += ["## T10. Per-farm sub-scores, mean over 10 seeds: P1 / P2 / (P2-P1)", ""]
    for f in "ABC":
        md += [f"Farm {f}", ""]
        rows = []
        for cell in C.ALL_CELLS:
            r = [cell]
            for k in SUBS:
                q = ft[(ft.cell == cell) & (ft.farm == f) & (ft.metric == k)].iloc[0]
                r.append(f"{q.P1_mean:.4f} / {q.P2_mean:.4f} / {q.diff_mean:+.4f}")
            rows.append(r)
        md += md_table(["cell", "CARE", "Coverage", "Accuracy", "Earliness", "Reliability"], rows) + [""]
    md += ["Source: B/analysis/B_farm_scores.csv (also SD over seeds and max abs per-job difference).", ""]
    md += ["## T11. Farm C identity P1 = P2", ""]
    md += md_table(["item", "value"], [[k, v] for k, v in fid.items()])
    md += ["", "Source: B/analysis/B_farmC_identity.json (from B_events_long.csv, B_jobs_long.csv, B_checks.csv).", ""]
    (OUT / "B_REPORT_tables.md").write_text("\n".join(md) + "\n")


# ------------------------------------------------------------------ main
def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-mixed", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    bev = pd.read_csv(B_RES / "B_events_long.csv")
    bjobs = pd.read_csv(B_RES / "B_jobs_long.csv")
    g = gate(bev, bjobs)
    print("GATE", "PASS" if g["pass"] else "FAIL", json.dumps({k: g[k] for k in ("n_matched", "n_event_rows_mismatch", "mismatches_per_column")}), flush=True)
    if not g["pass"]:
        print("GATE FAILED -> STOP (see B/analysis/B_gate_summary.json)")
        return 1
    seeds = sorted(bev.seed.unique().tolist())
    ei = C.build_event_info()
    W = C.boot_weights(ei, C.N_BOOT, C.BOOT_SEED)
    evs = {p: event_frame(bev, p) for p in PROTOS}
    pdata = {p: ProtoData(evs[p], seeds, W) for p in PROTOS}
    print(f"cubes + responses {time.time()-t0:.0f}s", flush=True)

    cons = []
    for p in PROTOS:   # Resp(CARE) point estimate vs B_jobs_long care_score per job
        y0 = pdata[p].y["CARE"][0][0]
        jj = bjobs[bjobs.protocol == p].set_index(["cell", "seed"])
        ref = np.array([jj.loc[r, "care_score"] for r in pdata[p].cube11.rows])
        cons.append(dict(check="Resp(CARE) point estimate vs B_jobs_long care_score", protocol=p, response="CARE", model="", term="global", max_abs_diff=float(np.abs(y0 - ref).max())))

    coef, decs, _ = primary(pdata, W)
    coef.to_csv(OUT / "B_main_coefficients.csv", index=False)
    D = {p: all_draws(pdata[p]) for p in PROTOS}
    tab = draws_tables(D["P1"], D["P2"], len(seeds))
    tab.to_csv(OUT / "B_models_P1_P2_paired.csv", index=False)
    print(f"draws {time.time()-t0:.0f}s", flush=True)
    x = pd.concat([crosschecks(tab, evs, seeds, W), pd.DataFrame(cons)], ignore_index=True)
    x.to_csv(OUT / "B_crosscheck_vs_C.csv", index=False)
    print("cross-check max abs diff:", x.groupby("check").max_abs_diff.max().to_dict(), flush=True)
    assert x.max_abs_diff.max() <= 1e-9, "cross-check failed"

    cells, cdiff = cells_global(bjobs)
    cells.to_csv(OUT / "B_cells_global.csv", index=False)
    cdiff.to_csv(OUT / "B_cells_global_paired_diff.csv", index=False)
    ft = farm_table(bjobs)
    ft.to_csv(OUT / "B_farm_scores.csv", index=False)
    fid = farmC_identity(bev, ft)
    dump(OUT / "B_farmC_identity.json", fid)
    print("farm C identical:", fid["identical"], flush=True)
    dump(OUT / "B_main_decision.json", decs)
    write_report()
    print(f"stage 1 done {time.time()-t0:.0f}s", flush=True)

    if not args.no_mixed:
        mx = []
        for p in PROTOS:
            print("mixed", p, flush=True)
            m = CM.mixed_block(pdata[p].cube9, ei, None, False, p).rename(columns={"label": "protocol"})
            mx.append(m)
            am = m[m.term == "AIC_constrained_minus_full"]
            if len(am):
                decs[p]["AIC_constrained_log2RF_over_L_minus_full"] = float(am.estimate.iloc[0])
        pd.concat(mx, ignore_index=True).to_csv(OUT / "B_main_mixed.csv", index=False)
        dump(OUT / "B_main_decision.json", decs)
        write_report()
    print(f"b_analysis done {time.time()-t0:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())

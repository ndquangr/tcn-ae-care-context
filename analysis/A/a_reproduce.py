"""Step 0 gate: reproduce per-config/seed CARE, B2 (OLS), F2 (sub-score trend), B3 (turbine bootstrap)
from evaluated_events_per-event.csv / metrics_per-event.json, compare with the reference CSVs.
Outputs: A_repro_check.csv (all comparisons), A_repro_config_seed.csv (per cfg/seed CARE), A_repro_B3_draws.npz
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import spearmanr, friedmanchisquare

sys.path.insert(0, str(Path(__file__).resolve().parent))
from a_common import (HERE, REPO_ROOT, CONFIGS, LEVEL_CONFIGS, LEVELS, RF_NUMERIC, SEEDS10, SUBSCORES,
                      N_BOOT, BOOT_SEED, E2_ROOT, build_event_info, load_long, cube, care_weighted,
                      page_l_test, json_global)

TOL = 1e-6
REF = REPO_ROOT / "results" / "summary"
checks = []  # (item, ours, ref, abs_diff, ok, source)


def add(item, ours, ref, source, tol=TOL):
    d = abs(float(ours) - float(ref))
    checks.append(dict(item=item, ours=float(ours), ref=float(ref), abs_diff=d, ok=bool(d <= tol), source=source))


def main():
    t0 = time.time()
    ei = build_event_info()
    long = load_long()
    cb, keys = cube(long)
    # ---- (1) per cfg/seed CARE from CSV vs real CAREScore and vs metrics json
    from _care_import import load_care_score
    cs_mod = load_care_score()
    care_fast, sub = care_weighted(cb, np.ones(95), return_sub=True)
    rows = []
    for i, (cid, s) in enumerate(keys):
        g = json_global(cid, s)
        csv = pd.read_csv(E2_ROOT / cid / f"seed{s}" / "evaluated_events_per-event.csv")
        cs = cs_mod.CAREScore(coverage_beta=0.5, reliability_beta=0.5, anomaly_detection_method="criticality")
        cs._evaluated_events = csv.to_dict(orient="records")
        real = cs.get_final_score()
        rows.append(dict(config=cid, seed=s, rf=CONFIGS[cid][0], depth=CONFIGS[cid][1],
                         care_json=g["care_score"], care_real_CAREScore=real, care_fast=care_fast[i],
                         **{f"{k}_json": g[k] for k in ["coverage", "earliness", "accuracy", "reliability"]},
                         **{f"{k}_fast": sub[k][i] for k in sub}))
    cs_df = pd.DataFrame(rows)
    cs_df.to_csv(HERE / "A_repro_config_seed.csv", index=False)
    add("max|CARE_json - CARE_real(CAREScore.get_final_score on CSV)| over 90 cfg-seed",
        (cs_df.care_json - cs_df.care_real_CAREScore).abs().max(), 0.0, "metrics_per-event.json vs evaluated_events CSV")
    add("max|CARE_real - CARE_fast(vectorised)| over 90 cfg-seed",
        (cs_df.care_real_CAREScore - cs_df.care_fast).abs().max(), 0.0, "a_common.care_weighted")
    for k in ["coverage", "earliness", "accuracy", "reliability"]:
        add(f"max|{k}_json - {k}_fast| over 90", (cs_df[f"{k}_json"] - cs_df[f"{k}_fast"]).abs().max(), 0.0,
            "metrics_per-event.json global vs CSV")
    print("per cfg-seed CARE done", time.time() - t0)

    # per-config mean CARE
    pc = cs_df.groupby("config").care_json.mean()
    pc.rename("mean_care_10seeds").to_csv(HERE / "A_repro_config_means.csv")
    print(pc)

    # ---- (2) B2: CARE ~ log RF + depth + seed FE (OLS) from json global care_score
    y = cs_df.care_json.values
    log_rf = np.log(cs_df.rf.values.astype(float))
    depth = cs_df.depth.values.astype(float)
    seeds = cs_df.seed.values
    sl = sorted(set(seeds.tolist()))
    sd = np.column_stack([(seeds == s).astype(float) for s in sl[1:]])
    X = np.column_stack([np.ones(len(y)), log_rf, depth, sd])
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    res = y - X @ beta
    dof = len(y) - X.shape[1]
    s2 = (res ** 2).sum() / dof
    se = np.sqrt(np.diag(s2 * np.linalg.pinv(X.T @ X)))
    t = beta / se
    p = 2 * (1 - stats.t.cdf(np.abs(t), dof))
    r2 = 1 - (res ** 2).sum() / ((y - y.mean()) ** 2).sum()
    b2 = pd.read_csv(REF / "B2_regression_rf_depth.csv").set_index("term")
    for j, name in enumerate(["intercept", "log(RF)", "depth"]):
        add(f"B2 {name} coef", beta[j], b2.loc[name, "coef"], "B2_regression_rf_depth.csv", 5e-7 + 1e-12)
        add(f"B2 {name} se", se[j], b2.loc[name, "se"], "B2_regression_rf_depth.csv", 5e-7 + 1e-12)
        add(f"B2 {name} t", t[j], b2.loc[name, "t"], "B2_regression_rf_depth.csv", 5e-5 + 1e-12)
        add(f"B2 {name} p", p[j], b2.loc[name, "p"], "B2_regression_rf_depth.csv", 5e-7 + 1e-12)
    add("B2 R2", r2, b2.loc["log(RF)", "r2"], "B2_regression_rf_depth.csv", 5e-5 + 1e-12)

    # ---- (3) F2 trend tests (per-seed GLOBAL sub-score, pair averaged)
    f2 = pd.read_csv(REF / "F2_subscore_trend.csv")
    lab = {"coverage": "Coverage", "earliness": "Earliness", "accuracy": "Accuracy",
           "reliability": "Reliability", "care_score": "CARE"}
    set_lab = {"6": ("6 levels (15,30,45,60,71,213)", LEVELS), "5": ("5 levels in window (15,30,45,60,71)", LEVELS[:5])}
    for key in SUBSCORES:
        col = f"{key}_json" if key != "care_score" else "care_json"
        piv = cs_df.pivot_table(index="seed", columns="config", values=col)
        lv = {l: piv[LEVEL_CONFIGS[l]].mean(axis=1).reindex(SEEDS10).values for l in LEVELS}
        for sk, (sl_, levels) in set_lab.items():
            mat = np.column_stack([lv[l] for l in levels])
            xs = [RF_NUMERIC[l] for l in levels] * len(SEEDS10)
            rho, p_sp = spearmanr(xs, mat.flatten())
            pl = page_l_test(mat)
            chi2, pf = friedmanchisquare(*[mat[:, j] for j in range(mat.shape[1])])
            r = f2[(f2.sub_score == lab[key]) & (f2.level_set == sl_)].iloc[0]
            for nm, ours, ref in [("rho", rho, r.spearman_rho), ("spearman_p", p_sp, r.spearman_p),
                                  ("pageL_z", pl["z"], r.page_l_z), ("pageL_p", pl["p_one_sided"], r.page_l_p_one_sided),
                                  ("friedman_chi2", chi2, r.friedman_chi2), ("friedman_p", pf, r.friedman_p)]:
                tol = 5e-6 + 1e-9 if nm not in ("spearman_p", "pageL_p", "friedman_p") else max(5e-7, abs(ref) * 1e-5)
                add(f"F2 {lab[key]} {sk}-level {nm}", ours, ref, "F2_subscore_trend.csv", tol)
    print("F2 done", time.time() - t0)

    # ---- (4) B3 bootstrap (B=2000, seed 12345) -- vectorised get_final_score, identical rng stream
    turbine_of = ei["turbine"].to_dict()
    turbines = sorted(set(turbine_of.values()))
    t_events = {t: [e for e, tt in turbine_of.items() if tt == t] for t in turbines}
    idx_of = {k: i for i, k in enumerate(keys)}
    lvl_rows = {l: [[idx_of[(c, s)] for s in SEEDS10] for c in LEVEL_CONFIGS[l]] for l in LEVELS}
    rng = np.random.default_rng(BOOT_SEED)
    draws = {l: np.empty(N_BOOT) for l in LEVELS}
    rho_d = np.empty(N_BOOT)
    W = np.zeros((N_BOOT, 95))
    for b in range(N_BOOT):
        st = rng.choice(turbines, size=len(turbines), replace=True)
        ids = [e for t_ in st for e in t_events[t_]]
        w = np.bincount(ids, minlength=95).astype(float)
        W[b] = w
        c = care_weighted(cb, w)
        lm = []
        for l in LEVELS:
            v = float(np.mean([np.mean(c[r]) for r in lvl_rows[l]]))
            draws[l][b] = v
            lm.append(v)
        rho_d[b] = spearmanr([RF_NUMERIC[l] for l in LEVELS], lm)[0]
    np.savez_compressed(HERE / "A_repro_B3_draws.npz", W=W, rho=rho_d, **{f"lvl{l}": draws[l] for l in LEVELS})
    # spot check weighted care vs literal-repeat real CAREScore on 3 draws
    for b in [0, 1, 1999]:
        rep = np.repeat(np.arange(95), W[b].astype(int))
        for key in [(list(CONFIGS)[0], 0), (list(CONFIGS)[8], 42)]:
            csv = pd.read_csv(E2_ROOT / key[0] / f"seed{key[1]}" / "evaluated_events_per-event.csv").set_index("event_id", drop=False)
            cs = cs_mod.CAREScore(coverage_beta=0.5, reliability_beta=0.5, anomaly_detection_method="criticality")
            cs._evaluated_events = [csv.loc[e].to_dict() for e in rep]
            add(f"B3 spot: weighted vs literal-repeat CAREScore draw{b} {key}",
                care_weighted(cb, W[b])[idx_of[key]], cs.get_final_score(), "cs_mod.CAREScore.get_final_score")
    b3 = pd.read_csv(REF / "B3_turbine_bootstrap_trend.csv").set_index("pair")
    for a, b_ in [("15", "213"), ("15", "71")]:
        diff = draws[a] - draws[b_]
        lo, hi = np.percentile(diff, [2.5, 97.5])
        nm = f"RF{a}-RF{b_}"
        add(f"B3 {nm} mean_diff_boot", diff.mean(), b3.loc[nm, "mean_diff_boot"], "B3_turbine_bootstrap_trend.csv")
        add(f"B3 {nm} ci_lower", lo, b3.loc[nm, "ci_lower"], "B3_turbine_bootstrap_trend.csv")
        add(f"B3 {nm} ci_upper", hi, b3.loc[nm, "ci_upper"], "B3_turbine_bootstrap_trend.csv")
    lo, hi = np.percentile(rho_d, [2.5, 97.5])
    nm = "trend_spearman_rho_6level"
    add("B3 rho mean", rho_d.mean(), b3.loc[nm, "mean_diff_boot"], "B3_turbine_bootstrap_trend.csv")
    add("B3 rho ci_lower", lo, b3.loc[nm, "ci_lower"], "B3_turbine_bootstrap_trend.csv")
    add("B3 rho ci_upper", hi, b3.loc[nm, "ci_upper"], "B3_turbine_bootstrap_trend.csv")

    out = pd.DataFrame(checks)
    out.to_csv(HERE / "A_repro_check.csv", index=False)
    print(out.to_string())
    print(f"\nTOTAL {len(out)} checks, failed: {(~out.ok).sum()}, elapsed {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()

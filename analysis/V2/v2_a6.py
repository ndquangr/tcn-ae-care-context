"""Grid slopes for Coverage, Accuracy and the R-proxy under both thresholds.

P1 = F-beta selector as trained    : C/results_full/grid_events.csv                    (11 cells x 10 seeds x 95 events)
P2 = Gueck protocol (adaptive A/B) : B/results_full/B_events_long.csv  (protocol == 'P2')

Model = c_secondary.models_table 'additive' on the 3x3 block (L in {36,72,144} x RF in {15,30,60}, 90 rows):
    response ~ 1 + centred log2 RF + centred log2 L + seed FE;  WLS on (cell,seed) rows, turbine-cluster bootstrap,
B = 2000, seed 12345, SAME resample weights for P1 and P2 (P2 - P1 = joint bootstrap).  Terms: beta_RF, beta_L, beta_RF+beta_L.
Reused (imported): c_common.{make_cube, Resp, design, boot_effects, summarize, Cube}, a_common.boot_weights,
b_analysis.event_frame (adapter B-long -> C schema), c_secondary.models_table (independent cross-check of Earliness/CARE/y).

Responses (per-sub-dataset definitions as in a_common.event_level_df / c_common.Cube; det = max_criticality >= 72):
  Earliness   = weighted_score on the 45 anomaly sub-datasets                     (c_common Resp 'earliness')
  Coverage    = f_beta_score on the 45 anomaly sub-datasets                       (a_common 'coverage')
  Accuracy    = accuracy on the 50 normal sub-datasets                            (a_common 'accuracy_n')
  R-proxy     = mean over all 95 sub-datasets of 1[det == is_anomaly]             (a_common 'reliab_correct')
  CARE        = global CAREScore, re-computed per bootstrap draw                  (Resp 'CARE' = a_common.care_weighted)
  y_comb      = per-sub-dataset combined score (f_beta anomaly / accuracy normal) (Resp 'y_comb')
  R_global    = event-wise F0.5 reliability of care_weighted (extra; the actual CARE component)
Outputs (V2/): V2_A6_models.csv V2_A6_checks.csv V2_A6_cell_means.csv
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
JE = HERE.parent
sys.path.insert(0, str(JE / "C"))
sys.path.insert(0, str(JE / "A"))
sys.path.insert(0, str(JE / "B"))
import c_common as C        # noqa: E402
import a_common as A        # noqa: E402
import c_secondary as CS    # noqa: E402
import b_analysis as BA     # noqa: E402

C_RES = JE / "C" / "results_full"
B_RES = JE / "B" / "results_full"
SEEDS = list(C.G.SEEDS)


class ArrResp(C.Resp):
    """Resp with an arbitrary (R,95) response array Y (NaN = sub-dataset not in the response's support); ybar_m inherited."""

    def __init__(self, cube, Y):
        self.kind, self.cube = "earliness", cube       # kind only selects the masked-mean branch of Resp.ybar_m
        self.M = (~np.isnan(Y)).astype(float)
        self.Y0 = np.nan_to_num(Y) * self.M


class GlobalSubResp(C.Resp):
    """Global sub-score of care_weighted(return_sub=True) recomputed under each draw (same multiplicities)."""

    def __init__(self, cube, key):
        self.kind, self.cube, self.key = "CARE", cube, key

    def ybar_m(self, W):
        W = np.atleast_2d(W).astype(float)
        y = np.vstack([A.care_weighted(self.cube.cb, w, return_sub=True)[1][self.key] for w in W])
        return y, np.ones_like(y)


def responses(cube):
    a = cube.is_anom == 1
    n = np.nan
    return {
        "Earliness": C.Resp("earliness", cube),
        "Coverage": ArrResp(cube, np.where(a, cube.f, n)),
        "Accuracy": ArrResp(cube, np.where(~a, cube.acc, n)),
        "R-proxy": ArrResp(cube, (cube.det == cube.is_anom).astype(float)),
        "CARE": C.Resp("CARE", cube),
        "y_comb (combined per-sub-dataset score)": C.Resp("y_comb", cube),
        "R_global (event-wise F0.5, extra)": GlobalSubResp(cube, "reliability"),
    }


def main():
    t0 = time.time()
    ei = C.build_event_info()
    ce = pd.read_csv(C_RES / "grid_events.csv")
    cj = pd.read_csv(C_RES / "grid_jobs.csv")
    bev = pd.read_csv(B_RES / "B_events_long.csv")
    bj = pd.read_csv(B_RES / "B_jobs_long.csv")
    print("B_events_long", bev.shape, bev.protocol.unique(), "cells", bev.cell.nunique())
    assert len(bev) == 2 * 11 * 10 * 95 and set(bev.protocol) == {"P1", "P2"}
    ev = {"P1": ce, "P2": BA.event_frame(bev, "P2")}
    # sanity: P1 from B_events_long == grid_events (the B gate, re-verified on the columns used here)
    p1b = BA.event_frame(bev, "P1").set_index(["config", "seed", "event_id"]).sort_index()
    p1c = ce.set_index(["config", "seed", "event_id"]).sort_index()[p1b.columns]
    same_P1 = bool(p1b.index.equals(p1c.index))
    dmax = float(np.nanmax(np.abs(p1b[["weighted_score", "f_beta_score", "accuracy", "max_criticality"]].values.astype(float)
                                  - p1c[["weighted_score", "f_beta_score", "accuracy", "max_criticality"]].values.astype(float))))
    W = A.boot_weights(ei, A.N_BOOT, A.BOOT_SEED)
    assert len(W) == 2000 and A.BOOT_SEED == 12345

    cubes11 = {p: C.make_cube(e, SEEDS, C.ALL_CELLS) for p, e in ev.items()}
    cubes9 = {p: c.subset(np.isin(c.cell, C.BLOCK_CELLS)) for p, c in cubes11.items()}
    chk = [dict(check="P1 rows of B_events_long == C/results_full/grid_events.csv (index identical)", value=same_P1),
           dict(check="max |diff| of weighted_score/f_beta/accuracy/max_criticality, B(P1) vs grid_events", value=dmax)]
    for p, c in cubes9.items():
        a = c.is_anom == 1
        chk.append(dict(check=f"{p}: f_beta_score has no NaN on anomaly sub-datasets (Coverage defined on all 45)",
                        value=bool(not np.isnan(c.f[a]).any() and not np.isnan(c.y_comb).any())))
        chk.append(dict(check=f"{p}: n anomaly / normal sub-datasets in cube", value=f"{int((c.is_anom[0]==1).sum())}/{int((c.is_anom[0]==0).sum())}"))

    # ---- draws for every (protocol, response)
    X9 = {p: C.design(c, ("rf", "L")) for p, c in cubes9.items()}
    draws = {}
    for p, c in cubes9.items():
        X, names = X9[p]
        for rname, resp in responses(c).items():
            est, dr = C.boot_effects(resp, X, W)
            iR, iL = names.index("log2RF"), names.index("log2L")
            draws[(p, rname)] = {"beta_RF": (est[iR], dr[:, iR]), "beta_L": (est[iL], dr[:, iL]),
                                 "beta_RF+beta_L": (est[iR] + est[iL], dr[:, iR] + dr[:, iL])}
        print(f"{p} draws {time.time()-t0:.0f}s", flush=True)

    rows = []
    for (p, rname), terms in draws.items():
        for term, (e, d) in terms.items():
            rows.append(dict(protocol=p, response=rname, model="additive", **C.summarize(term, e, d),
                             n_rows=len(cubes9[p].rows), n_seeds=len(SEEDS), n_boot=len(W), boot_seed=A.BOOT_SEED))
    for rname in {r for _, r in draws}:
        for term in ("beta_RF", "beta_L", "beta_RF+beta_L"):
            e1, d1 = draws[("P1", rname)][term]
            e2, d2 = draws[("P2", rname)][term]
            rows.append(dict(protocol="P2-P1", response=rname, model="additive", **C.summarize(term, e2 - e1, d2 - d1),
                             n_rows=90, n_seeds=len(SEEDS), n_boot=len(W), boot_seed=A.BOOT_SEED))
    tab = pd.DataFrame(rows)
    tab.to_csv(HERE / "V2_A6_models.csv", index=False)

    # ---- checks: Earliness / CARE / y_comb against stored C results (P1) and independent c_secondary.models_table (both)
    def get(p, resp, term):
        q = tab[(tab.protocol == p) & (tab.response == resp) & (tab.term == term)]
        assert len(q) == 1
        return q.iloc[0]
    stat = ("estimate", "ci90_lo", "ci90_hi", "ci95_lo", "ci95_hi", "boot_se", "boot_p_two_sided", "boot_mean")
    name_map = {"earliness": "Earliness", "CARE": "CARE", "y_comb": "y_comb (combined per-sub-dataset score)"}
    sec = pd.read_csv(C_RES / "C_sec_models.csv")
    sec = sec[sec.model == "additive"]
    worst = 0.0
    for _, r in sec.iterrows():
        m = get("P1", name_map[r["response"]], r["term"])
        worst = max(worst, max(abs(float(m[k]) - float(r[k])) for k in stat))
    chk.append(dict(check="P1 Earliness/CARE/y_comb additive (18 terms): max |diff| vs C/results_full/C_sec_models.csv (all stat columns) [required <= 1e-12]", value=worst))
    for p in ("P1", "P2"):
        ref = CS.models_table(cubes9[p], W, p)
        ref = ref[ref.model == "additive"]
        w = 0.0
        for _, r in ref.iterrows():
            m = get(p, name_map[r["response"]], r["term"])
            w = max(w, max(abs(float(m[k]) - float(r[k])) for k in stat))
        chk.append(dict(check=f"{p}: max |diff| vs c_secondary.models_table (independent call, same cube/W)", value=w))
    bm = pd.read_csv(JE / "B" / "analysis" / "B_models_P1_P2_paired.csv")
    bm = bm[(bm.model == "additive") & (bm.protocol.isin(["P1", "P2", "P2-P1"]))]
    w = 0.0
    for _, r in bm.iterrows():
        m = get(r["protocol"], name_map[r["response"]], r["term"])
        w = max(w, max(abs(float(m[k]) - float(r[k])) for k in ("estimate", "ci95_lo", "ci95_hi", "boot_se")))
    chk.append(dict(check="P1/P2/P2-P1 Earliness/CARE/y_comb additive: max |diff| vs B/analysis/B_models_P1_P2_paired.csv", value=w))

    # global reliability / coverage / accuracy / earliness point-level check against job tables (cell-seed means)
    jobmap = {"Earliness": "global_earliness", "Coverage": "global_coverage", "Accuracy": "global_accuracy",
              "R_global (event-wise F0.5, extra)": "global_reliability", "CARE": "global_care_score"}
    bjc = bj.rename(columns={"cell": "config", "care_score": "global_care_score", "coverage": "global_coverage",
                             "accuracy": "global_accuracy", "earliness": "global_earliness", "reliability": "global_reliability"})
    cm_rows = []
    for p in ("P1", "P2"):
        jobs = (cj if p == "P1" else bjc[bjc.protocol == "P2"]).set_index(["config", "seed"])
        c11 = cubes11[p]
        for rname, resp in responses(c11).items():
            y0, _ = resp.ybar_m(np.ones(95))
            y0 = y0[0]
            df = pd.DataFrame(dict(cell=c11.cell, seed=c11.seed, v=y0))
            if rname in jobmap:
                ref = jobs[jobmap[rname]].reindex(pd.MultiIndex.from_arrays([df.cell, df.seed]))
                chk.append(dict(check=f"{p}: 110 (cell,seed) point values of {rname} vs job table {jobmap[rname]}: max |diff|",
                                value=float(np.abs(df.v.values - ref.values).max())))
            g = df.groupby("cell").v.agg(["mean", "std"])
            for cell, r in g.iterrows():
                cm_rows.append(dict(protocol=p, response=rname, cell=cell, mean_over_seeds=r["mean"], sd_over_seeds=r["std"]))
    pd.DataFrame(cm_rows).to_csv(HERE / "V2_A6_cell_means.csv", index=False)
    pd.DataFrame(chk).to_csv(HERE / "V2_A6_checks.csv", index=False)
    pd.set_option("display.width", 250, "display.max_colwidth", 140)
    print(pd.DataFrame(chk).to_string())
    print(tab[tab.protocol.isin(["P1", "P2", "P2-P1"])][["protocol", "response", "term", "estimate", "ci95_lo", "ci95_hi"]].round(5).to_string())
    print(f"v2_a6 done {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()

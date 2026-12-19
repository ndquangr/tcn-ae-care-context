#!/usr/bin/env python
"""E4 analysis (E4_SPEC_v1 s2): the block-B analysis, repeated for every gamma multiplier m.  Descriptive only.

Nothing is re-implemented: b_analysis.py (-> c_common / c_main / c_secondary) supplies
  event_frame, ProtoData, all_draws, draws_tables, cells_global, farm_table
and the bootstrap weights are a_common.boot_weights via C.boot_weights (turbine cluster bootstrap, B = 2000, seed 12345).
All protocols (P1 and every G<m>) share the SAME resample weights, so P2_m - P1 is a joint bootstrap.

Inputs   --e4-tables  E4_events_long.csv, E4_jobs_long.csv, E4_checks.json   (e4_collect.py)
         --b-tables   B_events_long.csv, B_jobs_long.csv                     (P1 rows are used)
         --b-analysis optional: B_models_P1_P2_paired.csv, to cross-check m = 1.00 against block B's P2 (1e-9)
Outputs  E4_models_by_m.csv      the four spec-s2 quantities x m (+ P1 and paired P2_m - P1)
         E4_models_all_by_m.csv  every model / term of b_analysis.all_draws, same layout
         E4_cells_by_m.csv       global CARE and sub-scores per cell (mean/SD over seeds; paired diff vs P1)
         E4_farms_by_m.csv       per-farm sub-scores per cell
         E4_crosscheck.csv, E4_REPORT.md
Needs the repo (analysis/{A,B,C}, train) and the CARE event_info.csv (a_common.CARE_DIR):
run it on the analysis machine, not necessarily on the server.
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
sys.path.insert(0, str(HERE.parent / "B"))
sys.path.insert(0, str(HERE))
import b_analysis as BA            # noqa: E402  (also puts C/ on sys.path)
import c_common as C               # noqa: E402

SUBS, SHORT = BA.SUBS, BA.SHORT
STAT = ["estimate", "boot_se", "ci90_lo", "ci90_hi", "ci95_lo", "ci95_hi"]
KEY = [("Earliness beta_RF (3x3)", "earliness", "additive", "beta_RF"),
       ("Earliness beta_L (3x3)", "earliness", "additive", "beta_L"),
       ("CARE beta_RF (3x3)", "CARE", "additive", "beta_RF"),
       ("CARE RF15-RF213 @L72", "CARE", "contrast", "RF15-RF213 @L72")]


def gname(m: float) -> str:
    return f"G{m:.2f}"


# ------------------------------------------------------------------ tables
def models_tables(D: dict, mults, n_seeds: int) -> pd.DataFrame:
    parts = []
    first = True
    for m in mults:
        t = BA.draws_tables(D["P1"], D[gname(m)], n_seeds)
        if first:
            p1 = t[t.protocol == "P1"].copy()
            p1["kind"], p1["m"] = "P1", np.nan
            parts.append(p1)
            first = False
        for proto, kind in (("P2", "P2_m"), ("P2-P1", "P2_m-P1")):
            q = t[t.protocol == proto].copy()
            q["kind"], q["m"] = kind, float(m)
            parts.append(q)
    out = pd.concat(parts, ignore_index=True).drop(columns="protocol")
    lead = ["kind", "m", "response", "model", "term"]
    return out[lead + [c for c in out.columns if c not in lead]]


def key_table(allm: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name, resp, model, term in KEY:
        q = allm[(allm.response == resp) & (allm.model == model) & (allm.term == term)]
        order = {"P1": 0, "P2_m": 1, "P2_m-P1": 2}
        q = q.assign(_o=q.kind.map(order)).sort_values(["_o", "m"])
        for _, r in q.iterrows():
            rows.append(dict(quantity=name, kind=r.kind, m=r.m, estimate=r.estimate, ci_lo=r.ci95_lo, ci_hi=r.ci95_hi,
                             ci90_lo=r.ci90_lo, ci90_hi=r.ci90_hi, boot_se=r.boot_se, n_seeds=r.n_seeds))
    return pd.DataFrame(rows)


def cells_farms(bjobs: pd.DataFrame, e4jobs: pd.DataFrame, mults):
    cells, farms = [], []
    p1 = bjobs[bjobs.protocol == "P1"]
    for k, m in enumerate(mults):
        g = e4jobs[e4jobs.protocol == gname(m)].assign(protocol="P2")
        bj = pd.concat([p1, g], ignore_index=True)
        ct, cd = BA.cells_global(bj)
        if k == 0:
            a = ct[ct.protocol == "P1"].copy()
            a["kind"], a["m"] = "P1", np.nan
            cells.append(a)
        b = ct[ct.protocol == "P2"].merge(cd, on="cell", how="left")
        b["kind"], b["m"] = "P2_m", float(m)
        cells.append(b)
        ft = BA.farm_table(bj)
        ft.insert(0, "m", float(m))
        farms.append(ft)
    cells = pd.concat(cells, ignore_index=True).drop(columns="protocol")
    lead = ["kind", "m", "cell"]
    return cells[lead + [c for c in cells.columns if c not in lead]], pd.concat(farms, ignore_index=True)


def crosscheck(tab: pd.DataFrame, D, pdata, e4jobs, bjobs, b_models: Path | None) -> pd.DataFrame:
    rows = []
    for m_key in pdata:                       # Resp(CARE) point estimate vs the job table of the same protocol
        src = bjobs[bjobs.protocol == "P1"] if m_key == "P1" else e4jobs[e4jobs.protocol == m_key]
        jj = src.set_index(["cell", "seed"])
        y0 = pdata[m_key].y["CARE"][0][0]
        ref = np.array([jj.loc[r, "care_score"] for r in pdata[m_key].cube11.rows])
        rows.append(dict(check="Resp(CARE) point estimate vs job care_score", protocol=m_key, max_abs_diff=float(np.abs(y0 - ref).max())))
    if b_models is not None and b_models.exists():
        bm = pd.read_csv(b_models)
        mine = tab[tab.m.isna() | (tab.m == 1.0)]
        for _, r in bm.iterrows():
            kind = {"P1": "P1", "P2": "P2_m", "P2-P1": "P2_m-P1"}[r["protocol"]]
            q = mine[(mine.kind == kind) & (mine.response == r["response"]) & (mine.model == r["model"]) & (mine.term == r["term"])]
            assert len(q) == 1, (kind, r["response"], r["model"], r["term"])
            d = max(abs(float(q.iloc[0][k]) - float(r[k])) for k in STAT)
            rows.append(dict(check="E4 (m=1.00 / P1) vs B_models_P1_P2_paired.csv", protocol=r["protocol"], max_abs_diff=d))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ report (Vietnamese, descriptive)
def f4(x):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:+.4f}"


def ci4(lo, hi):
    return f"[{lo:+.4f}, {hi:+.4f}]"


def write_report(out: Path, key: pd.DataFrame, cells: pd.DataFrame, mults, gate: dict | None, checks: dict | None, xchk: pd.DataFrame,
                 n_seeds: int, gamma: dict):
    md = ["# E4_REPORT - sensitivity of the adaptive threshold (P2) to gamma", "",
          "Descriptive, not a decision. The best m is not selected. m != 1 is not a main result. "
          f"Data: 11 cells x {n_seeds} seeds x 95 events. Threshold' = stored_P2_threshold - gamma + m*gamma; no refit. "
          "Turbine-cluster bootstrap, B = 2000, seed 12345; P1 and every m use the same resampling weights, so the paired difference (P2_m - P1) is a joint bootstrap. "
          "Slopes are per doubling. CIs are 95 % percentile intervals.", ""]
    md += ["## 1. gamma by farm", "", "| farm | original gamma | " + " | ".join(f"m={m:g}" for m in mults) + " |",
           "|---|---|" + "---|" * len(mults)]
    for f in "AB":
        md.append(f"| {f} | {gamma[f]:.6g} | " + " | ".join(f"{m * gamma[f]:.6g}" for m in mults) + " |")
    md += ["| C | no gamma (F_beta) | " + " | ".join("P2 unchanged" for _ in mults) + " |", "",
           "Source: B/b_common.py (P2_PARAMS); adaptive_threshold.py:207.", ""]
    md += ["## 2. Gate and checks", ""]
    if gate is not None:
        md += ["| item | value |", "|---|---|",
               "| gate m = 1.00 | " + ("PASS" if gate.get("pass") else "FAIL") + " |",
               f"| jobs / events A,B / events C | {gate.get('n_jobs')} / {gate.get('n_events_AB')} / {gate.get('n_events_C')} |",
               f"| A,B events whose prediction differs from the stored pred_packed | {gate.get('n_prediction_mismatch')} |",
               f"| max job-metric difference vs B_jobs_long (tolerance {gate.get('tol')}) | {gate.get('max_abs_job_metric_diff'):.2e} |",
               f"| TensorFlow imported | {gate.get('tensorflow_imported')} |", ""]
    else:
        md += ["E4_gate_summary.json not found.", ""]
    if checks is not None:
        md += [f"Table-collection checks (E4_checks.json): 95 events per job and per m = {checks.get('complete')}; "
               f"farm C identical across m = {checks.get('farmC_identical_across_m')}; "
               f"m = 1.00 matches B (events and jobs) = {checks.get('m1_vs_B_pass')}.", ""]
    if len(xchk):
        g = xchk.groupby("check").max_abs_diff.agg(["count", "max"]).reset_index()
        md += ["| cross-check | n comparisons | max difference |", "|---|---|---|"]
        md += [f"| {r['check']} | {int(r['count'])} | {r['max']:.2e} |" for _, r in g.iterrows()]
        md += ["", "Source: E4_crosscheck.csv.", ""]

    def row_for(q, kind, m=None):
        s = key[(key.quantity == q) & (key.kind == kind)]
        if m is not None:
            s = s[np.isclose(s.m, m)]
        return s.iloc[0]

    md += ["## 3. Four quantities by m (P2_m; P1 for comparison)", "",
           "| quantity | P1 | " + " | ".join(f"m={m:g}" for m in mults) + " |", "|---|---|" + "---|" * len(mults)]
    for name, *_ in KEY:
        p1 = row_for(name, "P1")
        md.append(f"| {name} | {f4(p1.estimate)} {ci4(p1.ci_lo, p1.ci_hi)} | " +
                  " | ".join(f"{f4(r.estimate)} {ci4(r.ci_lo, r.ci_hi)}" for r in (row_for(name, 'P2_m', m) for m in mults)) + " |")
    md += ["", "## 4. Paired difference P2_m - P1", "",
           "| quantity | " + " | ".join(f"m={m:g}" for m in mults) + " |", "|---|" + "---|" * len(mults)]
    for name, *_ in KEY:
        md.append(f"| {name} | " + " | ".join(f"{f4(r.estimate)} {ci4(r.ci_lo, r.ci_hi)}" for r in (row_for(name, 'P2_m-P1', m) for m in mults)) + " |")
    md += ["", "## 5. Stability across m (descriptive)", "",
           "| quantity | kind | estimate min...max | n m with estimate > 0 | n m with CI95 containing 0 |", "|---|---|---|---|---|"]
    for name, *_ in KEY:
        for kind, lab in (("P2_m", "P2_m"), ("P2_m-P1", "P2_m − P1")):
            s = key[(key.quantity == name) & (key.kind == kind)]
            md.append(f"| {name} | {lab} | {f4(s.estimate.min())} … {f4(s.estimate.max())} | {int((s.estimate > 0).sum())}/{len(s)} | "
                      f"{int(((s.ci_lo <= 0) & (s.ci_hi >= 0)).sum())}/{len(s)} |")
    md += ["", "Source (sections 3-5): E4_models_by_m.csv (CI90 and SE are also there; all models are in E4_models_all_by_m.csv).", ""]
    md += ["## 6. Global CARE by cell: mean over seeds (P1 | each m)", "",
           "| cell | P1 | " + " | ".join(f"m={m:g}" for m in mults) + " |", "|---|---|" + "---|" * len(mults)]
    for cell in C.ALL_CELLS:
        p1 = cells[(cells.kind == "P1") & (cells.cell == cell)].iloc[0]
        vals = [cells[(cells.kind == "P2_m") & np.isclose(cells.m, m) & (cells.cell == cell)].iloc[0] for m in mults]
        md.append(f"| {cell} | {p1.CARE_mean:.4f} | " + " | ".join(f"{v.CARE_mean:.4f}" for v in vals) + " |")
    md += ["", "Source: E4_cells_by_m.csv (all five scores: CARE, Coverage, Accuracy, Earliness, Reliability; SD over seeds; per-seed paired differences) "
               "and E4_farms_by_m.csv (sub-scores by farm).", ""]
    out.write_text("\n".join(md) + "\n", encoding="utf-8")


# ------------------------------------------------------------------ main
def dump(path: Path, obj):
    path.write_text(json.dumps(obj, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)), encoding="utf-8")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--e4-tables", default=str(HERE / "results_full" / "tables"))
    ap.add_argument("--b-tables", default=str(HERE.parent / "B" / "results_full"))
    ap.add_argument("--b-analysis", default=str(HERE.parent / "B" / "analysis" / "B_models_P1_P2_paired.csv"))
    ap.add_argument("--gate-json", default="", help="E4_gate_summary.json (default results_full/gate/E4_gate_summary.json)")
    ap.add_argument("--out-dir", default=str(HERE / "analysis"))
    a = ap.parse_args(argv)
    t0 = time.time()
    et, bt, out = Path(a.e4_tables), Path(a.b_tables), Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    checks = json.loads((et / "E4_checks.json").read_text()) if (et / "E4_checks.json").exists() else None
    if checks is not None and not checks.get("pass"):
        print("E4_checks.json says FAIL -> STOP")
        return 1
    gp = Path(a.gate_json) if a.gate_json else et.parent / "gate" / "E4_gate_summary.json"
    gate = json.loads(gp.read_text()) if gp.exists() else None
    if gate is not None and not gate.get("pass"):
        print("gate summary says FAIL -> STOP")
        return 1

    bev = pd.read_csv(bt / "B_events_long.csv")
    bjobs = pd.read_csv(bt / "B_jobs_long.csv")
    e4ev = pd.read_csv(et / "E4_events_long.csv" if (et / "E4_events_long.csv").exists() else et / "E4_events_long.csv.gz")
    e4jobs = pd.read_csv(et / "E4_jobs_long.csv")
    mults = sorted(float(x) for x in e4ev.m.unique())
    seeds = sorted(e4ev.seed.unique().tolist())
    assert sorted(bev[bev.protocol == "P1"].seed.unique().tolist()) == seeds, "seed sets of B(P1) and E4 differ"
    print(f"mults={mults} seeds={seeds}", flush=True)

    ei = C.build_event_info()
    W = C.boot_weights(ei, C.N_BOOT, C.BOOT_SEED)
    evs = {"P1": BA.event_frame(bev, "P1")}
    for m in mults:
        evs[gname(m)] = BA.event_frame(e4ev, gname(m))
    pdata = {k: BA.ProtoData(v, seeds, W) for k, v in evs.items()}
    print(f"cubes + responses {time.time() - t0:.0f}s", flush=True)
    D = {k: BA.all_draws(v) for k, v in pdata.items()}
    print(f"draws {time.time() - t0:.0f}s", flush=True)

    allm = models_tables(D, mults, len(seeds))
    allm.to_csv(out / "E4_models_all_by_m.csv", index=False)
    key = key_table(allm)
    key.to_csv(out / "E4_models_by_m.csv", index=False)
    cells, farms = cells_farms(bjobs, e4jobs, mults)
    cells.to_csv(out / "E4_cells_by_m.csv", index=False)
    farms.to_csv(out / "E4_farms_by_m.csv", index=False)
    bm = Path(a.b_analysis) if a.b_analysis else None
    xchk = crosscheck(allm, D, pdata, e4jobs, bjobs, bm)
    xchk.to_csv(out / "E4_crosscheck.csv", index=False)
    print("cross-check max abs diff:", xchk.groupby("check").max_abs_diff.max().to_dict(), flush=True)
    write_report(out / "E4_REPORT.md", key, cells, mults, gate, checks, xchk, len(seeds), dict(BA_gamma()))
    bad = xchk.max_abs_diff.max() > 1e-9
    print(f"e4_analysis done {time.time() - t0:.0f}s", "CROSS-CHECK FAILED" if bad else "")
    return 1 if bad else 0


def BA_gamma():
    import b_common as bc
    return {f: bc.P2_PARAMS[f]["gamma"] for f in "AB"}


if __name__ == "__main__":
    sys.exit(main())
